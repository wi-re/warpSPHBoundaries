"""Notebook-only closed-contour diagnostics, imported after Core precision is selected."""
import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.edges.angular_moments import (
    hessian_component_flux, occupied_tensor_component, viscosity_flux,
)
from warpSPHBoundaries.fluxbridge.edges.affine_trace import affine_gradient_flux
from warpSPHBoundaries.fluxbridge.edges.spatial_moments import first_mass_flux
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval, segment_kernel_flux
from warpSPHBoundaries.fluxbridge.edges.laplacian import (
    laplacian_flux, laplacian_moment, quadratic_laplacian_component_flux, quadratic_laplacian_trace_flux,
)
from warpSPHBoundaries.fluxbridge.edges.occupancy import (
    LocalContour, directed_edge_chart, observe_local_edge, occupancy_interval, occupied_angle,
)
from warpSPHBoundaries.fluxbridge.edges.surface_moments import cutoff_tangent
from warpSPHBoundaries.fluxbridge.polygons.search import overlaps_edge
from warpSPHBoundaries.fluxbridge.triangles.search import point_in_triangle
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def contour(edges: wp.array2d(dtype=vec2), xs: wp.array(dtype=scalar_t), ys: wp.array(dtype=scalar_t),
            kernel: int, term: int, component: int, contained_without_edges: bool, filled_triangle: bool,
            out: wp.array2d(dtype=scalar_t)):
    j, i = wp.tid()
    q = vec2(xs[i], ys[j])
    one = scalar_t(1)
    total = scalar_t(0)
    deficit = scalar_t(0)
    local = LocalContour()
    # Symmetric tensor component order xx, xy, yy.
    row = component // 2
    col = (component + 1) // 2
    occupancy_weight = int(0)
    if term == 0 or (term == 7 and row == col):
        occupancy_weight = 1
    elif term == 8 and row == col:
        occupancy_weight = 2
    elif term == 5:
        occupancy_weight = 4
    needs_angle = occupancy_weight != 0 or term == 3 or term == 10 or term == 11
    for edge in range(edges.shape[0]):
        if not overlaps_edge(q, one, edges, edge):
            continue
        a = edges[edge, 0]
        b = edges[edge, 1]
        d, lo, hi, tangent = directed_edge_chart(q, a, b, one)
        if needs_angle:
            local = observe_local_edge(local, a-q, b-q, d, lo, hi, tangent)
        if occupancy_weight != 0:
            deficit += occupancy_interval(d, lo, hi, kernel)
        if term == 5:
            total += quadratic_laplacian_trace_flux(d, lo, hi, kernel)
        elif term == 1:
            total -= segment_kernel_flux(q, a, b, one, kernel)[component]
        elif term == 2:
            total += laplacian_flux(d, lo, hi, kernel)
        elif term != 0:
            normal = vec2(tangent[1], -tangent[0])
            if term == 3:
                mt = laplacian_moment(d, lo, hi, kernel, 1, 0)
                mn = laplacian_moment(d, lo, hi, kernel, 0, 1)
                total += tangent[component]*mt + normal[component]*mn
            elif term == 4:
                mt = -d * cutoff_tangent(d, lo, hi, kernel)
                mn = d * laplacian_flux(d, lo, hi, kernel) - kernel_interval(d*d, lo, hi, kernel)
                total += tangent[component]*mt + normal[component]*mn
            elif term == 6:
                total += normal[component]*first_mass_flux(d, lo, hi, kernel)
            elif term == 7:
                total += affine_gradient_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 8:
                total += quadratic_laplacian_component_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 9:
                total += hessian_component_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 10 or term == 11:
                total += viscosity_flux(d, lo, hi, kernel, term == 10, tangent, normal, row, col)
    if term == 3 and local.on_contour:
        # The integral of the radial unit vector is the endpoint difference.
        rays = local.incoming - local.outgoing
        first = vec2(rays[1], -rays[0])
        total += first[component] * kernel_interval(scalar_t(0), scalar_t(0), one, kernel)
    angle = scalar_t(0)
    if occupancy_weight != 0 or term == 10 or term == 11:
        contained = contained_without_edges
        if not local.found and filled_triangle:
            contained = point_in_triangle(q, edges[0, 0], edges[0, 1], edges[1, 1])
        angle = occupied_angle(local, contained)
    if term == 10:
        total -= eval_k(scalar_t(0), 2, kernel) * occupied_tensor_component(local, angle, row, col)
    elif term == 11:
        total += eval_k(scalar_t(0), 2, kernel) * angle
    total *= eval_C_d(2, kernel)
    if occupancy_weight != 0:
        fraction = angle / (scalar_t(2)*wp.atan2(scalar_t(0), scalar_t(-1)))
        total += scalar_t(occupancy_weight)*(fraction - deficit)
    out[j, i] = total


def evaluate(vertices, xs, ys, kernel, term, component, device):
    edges = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1)
    return _evaluate_edges(edges, xs, ys, kernel, term, component, device, False, len(vertices) == 3)


def evaluate_edges(edges, xs, ys, kernel, term, component, device, contained_without_edges=False):
    """Evaluate directed support candidates for a single solid with solid to the left."""
    return _evaluate_edges(edges, xs, ys, kernel, term, component, device, contained_without_edges, False)


def _evaluate_edges(edges, xs, ys, kernel, term, component, device, contained_without_edges, filled_triangle):
    dtype = np.float32 if scalar_t is wp.float32 else np.float64
    with wp.ScopedDevice(device):
        args = [wp.array(edges.astype(dtype), dtype=vec2),
                wp.array(xs.astype(dtype), dtype=scalar_t), wp.array(ys.astype(dtype), dtype=scalar_t),
                KernelFunctions[kernel].value, term, component, contained_without_edges, filled_triangle]
        out = wp.empty((len(ys), len(xs)), dtype=scalar_t)
        wp.launch(contour, out.shape, inputs=args, outputs=[out])
        return out.numpy()
