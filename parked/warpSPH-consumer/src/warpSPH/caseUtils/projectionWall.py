"""Square-lattice initialization for straight analytic walls."""

import math
from functools import lru_cache

import torch
import warp as wp

from ..modules.analyticBoundary.fluxbridgeDevice import _radial_kernel, _stream, wall_kernel_name


@lru_cache(None)
def _kernels(precision, kernel, samples_per_support):
    real = getattr(wp, precision)
    vec = wp.vec3 if real == wp.float32 else wp.vec3d
    radial = _radial_kernel(precision, kernel)
    extent = math.ceil(samples_per_support)

    @wp.kernel(module='unique', enable_backward=False)
    def prepare(edges: wp.array3d(dtype=real), target: wp.array(dtype=real),
                bracket: wp.array(dtype=real), point: wp.array2d(dtype=real),
                query: wp.array(dtype=vec)):
        edge = wp.tid()
        for end in range(2):
            vertex = (edge + end) % 4
            edges[edge, end, 0] = wp.where(vertex == 1 or vertex == 2, real(2), real(-2))
            edges[edge, end, 1] = wp.where(vertex >= 2, real(0), real(-2))
        if edge == 0:
            # The regular lattice contributions from rows beyond the first fluid row.
            n_h = real(samples_per_support)
            cell_scale = real(1) / (n_h * n_h)
            missing = real(0)
            for i in range(1 - extent, extent):
                for j in range(1 - extent, 0):
                    missing += cell_scale * radial(wp.sqrt(real(i*i + j*j)) / n_h)
            target[0] = missing
            bracket[0] = real(0)
            bracket[1] = real(1)
            point[0, 0] = real(0)
            point[0, 1] = real(.5)
            query[0] = vec(real(0), real(.5), real(0))

    @wp.kernel(module='unique', enable_backward=False)
    def bisect(values: wp.array(dtype=real), target: wp.array(dtype=real),
               bracket: wp.array(dtype=real), point: wp.array2d(dtype=real),
               query: wp.array(dtype=vec)):
        value = values[0]
        if not wp.isfinite(value):
            bracket[0] = real(wp.nan)
        elif value > target[0]:
            bracket[0] = point[0, 1]
        else:
            bracket[1] = point[0, 1]
        distance = (bracket[0] + bracket[1]) / real(2)
        point[0, 1] = distance
        query[0] = vec(real(0), distance, real(0))

    @wp.kernel(module='unique', enable_backward=False)
    def effective_bounds(positions: wp.array2d(dtype=real), supports: wp.array(dtype=real),
                         periodic: wp.array(dtype=wp.bool), lower: wp.array(dtype=real),
                         upper: wp.array(dtype=real), point: wp.array2d(dtype=real),
                         out_lo: wp.array(dtype=real), out_hi: wp.array(dtype=real)):
        axis = wp.tid()
        out_lo[axis] = lower[axis]
        out_hi[axis] = upper[axis]
        if not periodic[axis]:
            first, last = real(wp.inf), real(-wp.inf)
            for i in range(positions.shape[0]):
                first = wp.min(first, positions[i, axis])
                last = wp.max(last, positions[i, axis])
            distance = supports[0] * point[0, 1]
            row_spacing = supports[0] / real(samples_per_support)
            # Apply only to boundaries with a sampled first row; leave empty walls alone.
            if first - lower[axis] < real(1.5) * row_spacing:
                out_lo[axis] = first - distance
            if upper[axis] - last < real(1.5) * row_spacing:
                out_hi[axis] = last + distance

    @wp.kernel(module='unique', enable_backward=False)
    def write_tile(lower: wp.array(dtype=real), upper: wp.array(dtype=real),
                   origin: wp.array(dtype=real), out: wp.array3d(dtype=real)):
        edge, end = wp.tid()
        vertex = (edge + end) % 4
        out[edge, end, 0] = wp.where(vertex == 1 or vertex == 2, upper[0], lower[0]) - origin[0]
        out[edge, end, 1] = wp.where(vertex >= 2, upper[1], lower[1]) - origin[1]

    return prepare, bisect, effective_bounds, write_tile


def calibrateProjectionWall(ctx, state, lower, upper, body):
    """Match the analytic straight-wall occupancy to the missing square lattice.

    The authored bounds determine sampling and the simulation domain. This
    updates only the effective analytic integration domain: the declared
    rectangular wall body (a container or a periodic plate tile, the same CCW
    four-edge cycle about the body centre) receives the effective rectangle.
    """
    from warpSPHBoundaries import Body, BodySet, Evaluator
    from warpSPHBoundaries.fluxbridge import Geometry
    from warpSPHCore.dataTypes import DomainDescription
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots

    precision = 'float32' if state.positions.dtype == torch.float32 else 'float64'
    real = getattr(wp, precision)
    vec = wp.vec3 if real == wp.float32 else wp.vec3d
    device = str(state.positions.device)
    kernel = wall_kernel_name(ctx.config.kernel)
    prepare, bisect, effective_bounds, write_tile = _kernels(precision, kernel, ctx.config.n_h)
    iterations = 24 if real == wp.float32 else 53
    out_lo, out_hi = torch.empty_like(lower), torch.empty_like(upper)
    lo, hi = wp.from_torch(lower), wp.from_torch(upper)
    effective_lo, effective_hi = wp.from_torch(out_lo), wp.from_torch(out_hi)
    with _stream(state):
        point = wp.empty((1, 2), dtype=real, device=device)
        query = wp.empty(1, dtype=vec, device=device)
        target = wp.empty(1, dtype=real, device=device)
        bracket = wp.empty(2, dtype=real, device=device)
        edges = wp.empty((4, 2, 2), dtype=real, device=device)
        wp.launch(prepare, 4, [edges, target, bracket, point, query], device=device)

        # The unit support only meets the top edge at every trial distance.
        # This closed polygon therefore gives the exact half-plane integral.
        support = wp.full(1, real(1), dtype=real, device=device)
        query_min = wp.full(2, real(-.5), dtype=real, device=device)
        query_max = wp.full(2, real(1.5), dtype=real, device=device)
        periodic = wp.zeros(2, dtype=wp.bool, device=device)
        slots = makeHashMapSlots(1, DomainDescription(query_min, query_max, periodic, 2), support, device=device)
        grid = slots.update_device(point, support)
        cap = BodySet((Body(Geometry.polygon(edges)),), domain_min=grid.qMin, domain_max=grid.qMax)
        evaluator = Evaluator(cap, ('occupancy',), kernel=kernel, particle_grid=grid,
                              cell_width=slots.hCell, support_bound=slots.radius)
        for iteration in range(iterations):
            if iteration:
                slots.update_device(point, support)
            evaluator.update_device(point, support).launch()
            wp.launch(bisect, 1, [evaluator['occupancy'], target, bracket, point, query], device=device)
        evaluator.check()

        wp.launch(effective_bounds, 2, [wp.from_torch(state.positions), wp.from_torch(state.supports),
                  wp.from_torch(ctx.config.domain.periodic), lo, hi, point, effective_lo, effective_hi],
                  device=device)
        origin = wp.from_torch(torch.tensor(body.centre, dtype=state.positions.dtype, device=state.positions.device))
        wp.launch(write_tile, (4, 2), [effective_lo, effective_hi, origin, edges], device=device)
        body.geometry.update_device(edges)
    ctx.scratch['initialWallCalibration'] = dict(
        method='FluxBridge occupancy rest-row condition', kernel=kernel, iterations=iterations,
        authoredBounds=(lower, upper), effectiveBounds=(out_lo, out_hi))
