"""Throughput of delta+-SPH element-wall operations per discretization.

Builds a periodic channel like `openFlow`: fluid particles at spacing dx
fill [-2, 2] x [-1, 1] and supports are 4 dx. For `--geometry triangles`
each wall is a strip of triangle pairs with edge length 2 dx; `polygons`
uses the same walls as directed edges (solid on the left). `discs` instead
places a row of discs of radius 4 supports (the registered obstacle size)
along the channel's centre line, without fluid particles inside them.
`--geometry cavity` uses the Taylor–Couette outer radius and samples the
fluid band that overlaps that circular wall.
For each resolution it times the
warpSPH operation kernel (`elementWall._continuityWall`) over the Core CSR
and reports millions of query-element interactions per second, counting
live CSR candidates and the active (overlapping) subset. `--term laplacian`
times the kernel Laplacian `fb.kernel_laplacian` contracted with the
particle velocity. `--term viscosity` measures the full artificial
mirror-viscosity caller and reaction force reduction; `--term morris` uses
physical Morris viscosity for the same measurement. `--term pressure`
times the warpSPH pressure caller and load reduction, including
the per-body closest-point scan, `G` and the atomic element reactions, on
a hydrostatic pressure field with its exact gradient. `--renormalized`
applies a fixed symmetric matrix L_i per row and leaves the reaction
unmeasured. `--term shift` times the read-only contact-normal projection,
including placement and eager validity checks of the prepared adjacency.
`--term impulse` times the read-only local signed contact and velocity
correction, with the same placement and validity checks.
`--term affine-viscosity` and `--term projected-viscosity` time the affine
acceleration and reaction with a prepared velocity Jacobian.
`first-mass`, `first-laplacian`, `occupancy`, `affine-trace` and `tensile` time the shared evaluator and
its row reduction over the prepared adjacency.
`surface-support` times the first Barecasco wall pass, including the
direction, area and covariance contributions to the particle rows.
For `tensile`, `--tensile-dispatch` pairs the shared action with the selected
geometry's evaluator alone on the same CSR. Triangles and polygons also
compare the dispatch with only the straight-sided branches.
`--tensile-packed-rows` groups the same channel queries near the walls,
changing lane activity and CSR access order together.
Run once per precision, e.g.

    warpSPHCore_PRECISION=float32 python scripts/bench_continuity_wall.py --device cuda

Results go to the checkout’s `results/continuity-wall/`,
`results/wall-laplacian/`, `results/mirror-wall-viscosity/`,
`results/pressure-wall/`, `results/normal-wall-shift/`, or
`results/wall-impulse/`.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.wp_type_config import scalar_t
from warpSPHCore.enumTypes import KernelFunctions

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.discs.terms import disc_tensile_gradient
from warpSPHBoundaries.fluxbridge.polygons.terms import edge_tensile_gradient
from warpSPHBoundaries.fluxbridge.triangles.terms import triangle_tensile_gradient
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2
from warpSPHBoundaries.fluxbridge.types.interactions import ElementInteraction


@wp.kernel(enable_backward=False)
def _active(rows: fb.InteractionRows, count: wp.array(dtype=wp.int32)):
    particle = wp.tid()
    for candidate in range(fb.interaction_count(rows, particle)):
        if fb.element_interaction(rows, particle, candidate).active:
            wp.atomic_add(count, 0, 1)


@wp.kernel(enable_backward=False)
def _laplacianViscosity(rows: fb.InteractionRows, velocities: wp.array(dtype=vec2),
                        kernel: wp.int32, acceleration: wp.array(dtype=vec2)):
    # Stand-in for the mirror wall viscosity: L_0 times the relative velocity.
    particle = wp.tid()
    total = scalar_t(0)
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            total += fb.kernel_laplacian(rows, particle, hit, kernel)
    acceleration[particle] = -total * velocities[particle]


@wp.func
def _sumFirstMoment(rows: fb.InteractionRows, particle: int, kernel: int, laplacian: bool) -> vec2:
    total = vec2(scalar_t(0))
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            if laplacian:
                total += fb.laplacian_first_moment(rows, particle, hit, kernel)
            else:
                total += fb.kernel_first_moment(rows, particle, hit, kernel)
    return total


@wp.kernel(enable_backward=False)
def _firstMass(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
    particle = wp.tid()
    out[particle] = _sumFirstMoment(rows, particle, kernel, False)


@wp.kernel(enable_backward=False)
def _firstLaplacian(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
    particle = wp.tid()
    out[particle] = _sumFirstMoment(rows, particle, kernel, True)


@wp.kernel(enable_backward=False)
def _occupancy(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=scalar_t)):
    particle = wp.tid()
    total = scalar_t(0)
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            total += fb.kernel_occupancy(rows, particle, hit, kernel)
    out[particle] = total


@wp.kernel(enable_backward=False)
def _tensile(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
    particle = wp.tid()
    total = vec2(scalar_t(0))
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            total += fb.kernel_tensile_gradient(rows, particle, hit, kernel)
    out[particle] = total


@wp.func
def _straight_tensile(rows: fb.InteractionRows, particle: int, hit: ElementInteraction,
                      kernel: int) -> vec2:
    if rows.points.shape[1] == 3:
        return triangle_tensile_gradient(hit.query, rows.supports[particle], rows.points, int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_tensile_gradient(hit.query, rows.supports[particle], rows.points, int(hit.element), kernel)
    return vec2(scalar_t(wp.nan))


@wp.func
def _disc_tensile(rows: fb.InteractionRows, particle: int, hit: ElementInteraction,
                  kernel: int) -> vec2:
    element = int(hit.element)
    return disc_tensile_gradient(hit.query, rows.supports[particle], rows.points[element, 0],
                                 rows.radii[element], kernel)


def _tensile_control(evaluate, direct):
    # Keep the row action unchanged and compile away only the unmeasured term branches.
    @wp.kernel(enable_backward=False, module="unique")
    def control(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
        particle = wp.tid()
        total = vec2(scalar_t(0))
        for candidate in range(fb.interaction_count(rows, particle)):
            hit = fb.element_interaction(rows, particle, candidate)
            if hit.active:
                if wp.static(direct):
                    total += wp.static(evaluate)(hit.query, rows.supports[particle], rows.points,
                                                 int(hit.element), kernel)
                else:
                    total += wp.static(evaluate)(rows, particle, hit, kernel)
        out[particle] = total

    return control


_tensile_straight = _tensile_control(_straight_tensile, direct=False)
_tensile_triangle = _tensile_control(triangle_tensile_gradient, direct=True)
_tensile_edge = _tensile_control(edge_tensile_gradient, direct=True)
_tensile_disc = _tensile_control(_disc_tensile, direct=False)


def _tensile_operations(geometry):
    if geometry == "discs":
        return {"shared": _tensile, "direct": _tensile_disc}
    return {"shared": _tensile, "straight": _tensile_straight,
            "direct": {"triangles": _tensile_triangle, "polygons": _tensile_edge}[geometry]}


def _measure_tensile_dispatch(launch, out, geometry, repeats, candidates, active):
    core_benchmarks = Path(__file__).resolve().parents[2] / "warpSPHCore/scripts/benchmarks"
    sys.path.insert(0, str(core_benchmarks))
    try:
        from _single_device import measure as measure_cuda
    finally:
        sys.path.pop(0)

    operations = _tensile_operations(geometry)
    launch(operations["shared"])
    shared = out.clone()
    peak = float(shared.abs().max())
    if not 0 < peak < float("inf"):
        raise RuntimeError(f"Expected a finite, nonzero channel tensile gradient, got {peak}")
    differences = dict.fromkeys(operations, 0.0)
    samples = {name: [] for name in operations}

    def validate(_):
        torch.testing.assert_close(out, shared, rtol=0, atol=0)
        difference = float((out - shared).abs().max())
        differences[name] = max(difference, differences[name])

    with torch.cuda.device(out.device):
        for order in (tuple(operations), tuple(reversed(operations))):
            for name in order:
                operation = operations[name]
                timing = measure_cuda(lambda: launch(operation), out.device, warmup=0,
                                      repeats=1, calls=repeats, validate=validate)
                samples[name].extend(timing["samples"])
    results = {}
    for name in operations:
        seconds = statistics.median(sample["wall_ms"] for sample in samples[name]) / 1e3
        results[name] = dict(seconds=seconds, active_rate_M=active / seconds / 1e6,
                             candidate_rate_M=candidates / seconds / 1e6, samples=samples[name],
                             max_abs_difference_inv_m=differences[name])
    return {key: results["shared"][key] for key in ("seconds", "active_rate_M", "candidate_rate_M")} | dict(
        dispatch=results, max_abs_gradient_inv_m=peak)


@wp.kernel(enable_backward=False)
def _cover(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
    i = wp.tid()
    cover = vec2(scalar_t(0))
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            cover += fb.cover_vector(rows, i, hit)
    out[i] = cover


@wp.kernel(enable_backward=False)
def _sector(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    area = scalar_t(0)
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            area += fb.sector_area(rows, i, hit, vec2(scalar_t(0), scalar_t(-1)),
                                   scalar_t(0.6), scalar_t(0.8))
    out[i] = area


@wp.kernel(enable_backward=False)
def _affineTrace(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=mat22)):
    i = wp.tid()
    total = mat22()
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            total += fb.kernel_affine_trace(rows, i, hit, kernel)
    out[i] = total


_MOMENT_OPERATORS = {
    "cover-vector": (fb.Term.cover_vector, _cover),
    "sector-area": (fb.Term.sector_area, _sector),
    "tensile": (fb.Term.kernel_tensile_gradient, _tensile),
    "first-mass": (fb.Term.kernel_first_moment, _firstMass),
    "first-laplacian": (fb.Term.laplacian_first_moment, _firstLaplacian),
    "occupancy": (fb.Term.kernel_occupancy, _occupancy),
    "affine-trace": (fb.Term.affine_gradient_trace, _affineTrace),
}


def _channel(dx, dtype, device, geometry, *, impulse=False, packed_rows=False):
    if geometry == "cavity":
        radius = 0.5
        axis = (torch.arange(round(2 * radius / dx), dtype=dtype, device=device) + 0.5) * dx - radius
        positions = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
        gap = radius - positions.norm(dim=1)
        positions = positions[(gap > 0) & (gap < 4 * dx)]
        body = SimpleNamespace(discretization=fb.Discretization(
            "discs", positions.new_zeros((1, 1, 2)), positions.new_tensor([-radius])))
        domain = DomainDescription(positions.new_tensor([-1., -1.]), positions.new_tensor([1., 1.]),
                                   torch.zeros(2, dtype=torch.bool, device=device), 2)
        return positions, [body], domain
    columns = int(round(4 / dx))
    rows = int(round(2 / dx))
    x = (torch.arange(columns, dtype=dtype, device=device) + 0.5) * dx - 2
    y = (torch.arange(rows, dtype=dtype, device=device) + 0.5) * dx - 1
    if packed_rows and geometry != "discs":
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        positions = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
    else:
        positions = torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1).reshape(-1, 2)
    if impulse and geometry != "discs":
        near = positions[:, 1].abs() > 1 - dx
        positions[near, 1] = positions[near, 1].sign() * (1 - dx / 8)
    segment = 2 * dx
    edges = torch.arange(int(round(4 / segment)) + 1, dtype=dtype, device=device) * segment - 2
    bodies = []
    if geometry == "discs":
        radius = 16 * dx
        count = int(4 / (3 * radius))
        centres = torch.stack(((torch.arange(count, dtype=dtype, device=device) + 0.5)
                               * (4 / count) - 2, torch.zeros(count, dtype=dtype, device=device)),
                              dim=1)
        distance = torch.cdist(positions, centres).amin(dim=1)
        outside = distance >= radius
        positions = positions[outside].contiguous()
        if packed_rows:
            # Group near queries before the usual search. Keep the original
            # order within each group, including all empty rows.
            order = (distance[outside] >= radius + 4 * dx).to(torch.int32).argsort(stable=True)
            positions = positions[order].contiguous()
        radii = torch.full((count,), radius, dtype=dtype, device=device)
        if impulse:
            # Each disc's entire circle is an exposed surface of its body.
            for row in range(count):
                bodies.append(SimpleNamespace(discretization=fb.Discretization(
                    "discs", centres[row:row + 1, None, :], radii[row:row + 1])))
        else:
            bodies.append(SimpleNamespace(discretization=fb.Discretization(
                "discs", centres[:, None, :].contiguous(), radii)))
    for wall, outside in ((-1.0, -1.0 - 4 * dx), (1.0, 1.0 + 4 * dx)):
        if geometry == "discs":
            break
        inner = torch.stack((edges, torch.full_like(edges, wall)), dim=1)
        if geometry == "polygons":
            points = torch.stack((inner[:-1], inner[1:]), dim=1)
            # Directed edges keep the solid on their left.
            if wall < 0:
                points = points.flip(1)
            bodies.append(SimpleNamespace(discretization=fb.Discretization(
                "polygons", points.contiguous())))
            continue
        outer = torch.stack((edges, torch.full_like(edges, outside)), dim=1)
        first = torch.stack((inner[:-1], inner[1:], outer[:-1]), dim=1)
        second = torch.stack((inner[1:], outer[1:], outer[:-1]), dim=1)
        exposed = torch.tensor([1] * len(first) + [2] * len(second), dtype=torch.uint8,
                               device=device) if impulse else None
        bodies.append(SimpleNamespace(discretization=fb.Discretization(
            "triangles", torch.cat((first, second)).contiguous(), exposed_edges=exposed)))
    lo = torch.tensor([-2.0, -1.0 - 8 * dx], dtype=dtype, device=device)
    hi = torch.tensor([2.0, 1.0 + 8 * dx], dtype=dtype, device=device)
    domain = DomainDescription(lo, hi, torch.tensor([True, False], device=device), 2)
    return positions, bodies, domain


def _check_tensile_mode(device, geometry, term, tensile_dispatch, packed_rows):
    if packed_rows and not tensile_dispatch:
        raise ValueError("--tensile-packed-rows needs --tensile-dispatch")
    if tensile_dispatch and (term != "tensile" or geometry not in ("triangles", "polygons", "discs")
                             or not wp.get_device(device).is_cuda):
        raise ValueError("--tensile-dispatch needs a channel tensile benchmark on CUDA")


def measure(dx, device, repeats, kernel, geometry, term="continuity", renormalized=False, *,
            tensile_dispatch=False, packed_rows=False):
    _check_tensile_mode(device, geometry, term, tensile_dispatch, packed_rows)
    from warpSPH.configurations.region import BCType
    from warpSPH.configurations.simulationConfig import SimulationConfig
    from warpSPH.enumTypes import PressureForceScheme, ViscosityTerm
    from warpSPH.modules.deltaSPH.elementWall import viscosityWallAcceleration
    from warpSPH.modules.mdbc.elementWall import elementWallImpulse
    from warpSPH.modules.momentum.elementWall import _continuityWall
    from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
    from warpSPH.modules.shifting.elementWall import elementWallShift
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.rigidBody.loads import newStageLoads, reduceStageLoads

    dtype = {wp.float32: torch.float32, wp.float64: torch.float64}[scalar_t]
    affine = term in ("affine-viscosity", "projected-viscosity")
    projected = term == "projected-viscosity"
    positions, bodies, domain = _channel(dx, dtype, device, geometry, impulse=term == "impulse" or affine,
                                         packed_rows=packed_rows)
    cavity = geometry == "cavity"
    if cavity:
        geometry = "discs"
    supports = torch.full((len(positions),), 4 * dx, dtype=dtype, device=device)
    config = SimulationConfig(domain=domain, device=positions.device, dtype=dtype, kernel=kernel, dx=dx)
    verlet_scale = config.verletScale if term in ("shift", "impulse") else 1.0
    terms = (fb.Term.kernel_laplacian if term in ("laplacian", "viscosity")
             else fb.Term.kernel_gradient,)
    if term in ("shift", "impulse") or affine:
        terms = ()
    if term == "morris":
        terms = (fb.Term.morris_weight,)
    if term in _MOMENT_OPERATORS:
        terms = (_MOMENT_OPERATORS[term][0],)
    if term == "surface-support":
        from warpSPH.modules.surfaceDetection.elementWall import _completeSupport
        terms = (fb.Term.cover_vector, fb.Term.sector_area, fb.Term.kernel_occupancy,
                 fb.Term.affine_gradient_trace)
    if term == "impulse":
        fb.require_surface_contact(bodies)
    fb.require_terms(bodies, terms, kernel, domain)
    poses = torch.eye(3, dtype=dtype, device=device).expand(len(bodies), 3, 3).contiguous()
    groups = fb.ElementGroups(bodies, device=device)
    groups.update(poses)
    adjacency = fb.build_adjacency(groups[geometry], positions, supports, domain, verlet_scale=verlet_scale)
    adjacencies = {geometry: adjacency}
    status = torch.zeros(1, dtype=torch.int32, device=device)
    boundary = fb.BoundaryAdjacency(tuple(bodies), groups, adjacencies, status)
    densities = torch.ones(len(positions), dtype=dtype, device=device)
    velocities = torch.zeros_like(positions)
    velocities[:, 0] = 1
    if term == "impulse":
        toward = -1 if geometry == "discs" and not cavity else 1
        velocities[:, 1] = toward * positions[:, 1].sign()
    shift = None
    if term == "shift":
        shift = velocities.clone()
        shift[:, 1] = 0.5
        shift *= 0.1 * dx
    body_velocities = torch.zeros((len(bodies), 3), dtype=dtype, device=device)
    rate = torch.zeros(len(positions), dtype=dtype, device=device)
    inputs = (wp.from_torch(densities), wp.from_torch(velocities, dtype=vec2),
              wp.from_torch(body_velocities), int(kernel.value), 1.0)

    acceleration = torch.zeros_like(positions)
    if term in ("affine-trace", "surface-support"):
        trace = positions.new_zeros((len(positions), 2, 2))
    kinds = torch.zeros(len(positions), dtype=torch.int32, device=device)
    masses = torch.full((len(positions),), dx * dx, dtype=dtype, device=device)
    pressures = 1 - positions[:, 1]
    gradients = torch.zeros_like(positions)
    gradients[:, 1] = -1
    state = SimpleNamespace(positions=positions, supports=supports, velocities=velocities, kinds=kinds,
                            masses=masses, densities=densities, pressures=pressures, surfaceIndicators=kinds,
                            bodyPoses=body_velocities, bodyVelocities=body_velocities, rigidBodies=bodies,
                            sampledWallRows=SimpleNamespace(lengths=kinds.new_zeros(len(bodies))))
    scheme = SimpleNamespace(elementMirrorPressure=False, pressureForceRenormalized=renormalized, pressureForceTerm=PressureForceScheme.Antuono,
                             fluid=SimpleNamespace(restDensity=1.0, fixedSoundSpeed=10.0),
                             diffusionParams=SimpleNamespace(inviscid=term != "morris", inviscidAlpha=0.01,
                                                             viscidNu=0.005, viscousTerm=ViscosityTerm.morris1997,
                                                             approachOnly=False))
    if affine:
        from warpSPH.modules.deltaSPH.elementWall import affineViscosityWallAcceleration, requireAffineViscosityWall

        for body in bodies:
            body.kind = BCType.noSlip
        slip = requireAffineViscosityWall(state, config, scheme, projected=projected)
        velocity_jacobian = positions.new_zeros((len(positions), 2, 2))
        velocity_jacobian[:, 0, 1] = 1
    renorm = None
    if renormalized:
        matrices = torch.tensor([[1.1, 0.05], [0.05, 0.9]], dtype=dtype, device=device).expand(
            len(positions), 2, 2).contiguous()
        renorm = SimpleNamespace(renormalizationMatrices=matrices)

    def launch(operation=None):
        if term == "surface-support":
            boundary.evaluate({geometry: _completeSupport}, positions, supports, domain,
                              inputs=(kernel.value, 1 / dx**2),
                              outputs=(wp.from_torch(acceleration, dtype=vec2),
                                       wp.from_torch(trace, dtype=mat22), wp.from_torch(rate)))
            return
        if term in _MOMENT_OPERATORS:
            if term in ("occupancy", "sector-area"):
                result = wp.from_torch(rate)
            elif term == "affine-trace":
                result = wp.from_torch(trace, dtype=mat22)
            else:
                result = wp.from_torch(acceleration, dtype=vec2)
            boundary.evaluate({geometry: operation or _MOMENT_OPERATORS[term][1]}, positions, supports, domain,
                              inputs=(kernel.value,), outputs=(result,))
            return
        if term in ("shift", "impulse"):
            live = buildBoundaryAdjacency(state, domain, boundary, verletScale=config.verletScale)
            if term == "impulse":
                return elementWallImpulse(live, state, config)
            elementWallShift(live, state, domain, shift)
            return
        if term == "pressure":
            loads = newStageLoads(state)
            pressureWallAcceleration(boundary, state, config, scheme, gradients, loads, renorm)
            reduceStageLoads(loads, state, boundary)
            return
        if term in ("viscosity", "morris") or affine:
            loads = newStageLoads(state)
            if affine:
                affineViscosityWallAcceleration(boundary, state, config, scheme, velocity_jacobian,
                                                slip, loads, projected=projected)
            else:
                viscosityWallAcceleration(boundary, state, config, scheme, loads)
            reduceStageLoads(loads, state, boundary)
            return
        if term == "laplacian":
            fb.evaluate(adjacencies, positions, supports, domain,
                        operation={geometry: _laplacianViscosity}, status=status,
                        inputs=(wp.from_torch(velocities, dtype=vec2), int(kernel.value)),
                        outputs=(wp.from_torch(acceleration, dtype=vec2),))
            return
        fb.evaluate(adjacencies, positions, supports, domain,
                    operation={geometry: _continuityWall}, status=status,
                    inputs=inputs, outputs=(wp.from_torch(rate),))

    counts = torch.zeros(1, dtype=torch.int32, device=device)
    fb.evaluate(adjacencies, positions, supports, domain, operation={geometry: _active},
                status=status, outputs=(wp.from_torch(counts),))
    active = int(counts.item())
    candidates = int(adjacency.csr.numNeighbors.sum())
    result = dict(dx=dx, particles=len(positions), elements=len(groups[geometry]), verlet_scale=verlet_scale,
                  candidates=candidates, active=active)
    if tensile_dispatch:
        timing = _measure_tensile_dispatch(launch, acceleration, geometry, repeats, candidates, active)
        return result | {"packed_rows": packed_rows} | timing

    warm = launch()
    corrections = (int((warm != 0).any(dim=1).sum()) if term == "impulse" else None)
    wp.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(repeats):
        launch()
    wp.synchronize_device(device)
    seconds = (time.perf_counter() - start) / repeats
    result.update(seconds=seconds, candidate_rate_M=candidates / seconds / 1e6,
                  active_rate_M=active / seconds / 1e6)
    if corrections is not None:
        result["corrected_rows"] = corrections
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--geometry", default="triangles", choices=["triangles", "polygons", "discs", "cavity"])
    parser.add_argument("--kernel", default="Wendland4", choices=[
        "Wendland2", "Wendland4", "Wendland6", "CubicSpline", "QuarticSpline", "QuinticSpline", "B7"])
    parser.add_argument("--levels", type=int, nargs="+", default=[6, 7, 8, 9, 10])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--term", default="continuity",
                        choices=["continuity", "laplacian", "viscosity", "affine-viscosity", "projected-viscosity",
                                 "morris", "pressure", "shift", "impulse",
                                 "surface-support", *_MOMENT_OPERATORS])
    parser.add_argument("--renormalized", action="store_true",
                        help="With --term pressure: renormalized acceleration with no measured reaction")
    parser.add_argument("--allocation", action="store_true",
                        help="Record compiled CUDA resources for viscosity, impulse or a moment operator")
    parser.add_argument("--tensile-dispatch", action="store_true",
                        help="Pair the shared tensile action with geometry dispatch controls on CUDA")
    parser.add_argument("--tensile-packed-rows", action="store_true",
                        help="Group the same channel queries near the wall for the tensile dispatch comparison")
    arguments = parser.parse_args()
    if arguments.allocation and (arguments.term not in ("viscosity", "affine-viscosity", "projected-viscosity",
                                                        "morris", "impulse", "surface-support", *_MOMENT_OPERATORS)
                                 or not wp.get_device(arguments.device).is_cuda):
        parser.error("--allocation needs CUDA and a viscosity, impulse or moment operator")
    try:
        _check_tensile_mode(arguments.device, arguments.geometry, arguments.term, arguments.tensile_dispatch,
                            arguments.tensile_packed_rows)
    except ValueError as error:
        parser.error(str(error))
    kernel = KernelFunctions[arguments.kernel]
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    results = []
    for level in arguments.levels:
        result = measure(2.0 ** -level, arguments.device, arguments.repeats, kernel,
                         arguments.geometry, arguments.term, arguments.renormalized,
                         tensile_dispatch=arguments.tensile_dispatch, packed_rows=arguments.tensile_packed_rows)
        results.append(result)
        print(f"{precision} {arguments.device} dx=2^-{level} N={result['particles']} "
              f"active={result['active']} {result['seconds'] * 1e3:.3f} ms "
              f"{result['active_rate_M']:.1f} M active/s "
              f"({result['candidate_rate_M']:.1f} M candidates/s)", flush=True)
        for name, timing in result.get("dispatch", {}).items():
            print(f"  {name}: {timing['seconds'] * 1e3:.3f} ms, "
                  f"{timing['active_rate_M']:.3f} M active/s", flush=True)
    root = Path(__file__).resolve().parents[1]
    out = root / "results" / {"laplacian": "wall-laplacian", "viscosity": "mirror-wall-viscosity", "affine-viscosity": "affine-wall-viscosity",
                              "projected-viscosity": "projected-wall-viscosity",
                              "pressure": "pressure-wall", "morris": "cylinder-morris/throughput",
                              "shift": "normal-wall-shift", "impulse": "wall-impulse", "surface-support": "wall-surface-support",
                              **{term: f"wall-{term}" for term in _MOMENT_OPERATORS}}.get(
        arguments.term, "continuity-wall")
    out.mkdir(parents=True, exist_ok=True)
    name = (f"{arguments.geometry}{'-renormalized' if arguments.renormalized else ''}-{precision}-"
            f"{arguments.device.replace(':', '')}-"
            f"{'dispatch-packed-' if arguments.tensile_packed_rows else 'dispatch-' if arguments.tensile_dispatch else ''}"
            f"{arguments.kernel}-{'_'.join(map(str, arguments.levels))}.json")
    (out / name).write_text(json.dumps(dict(precision=precision, device=arguments.device,
                                            kernel=arguments.kernel, results=results), indent=1))
    if arguments.allocation:
        from kernel_resources import capture

        if arguments.term in _MOMENT_OPERATORS:
            operation = _MOMENT_OPERATORS[arguments.term][1]
        elif arguments.term == "surface-support":
            from warpSPH.modules.surfaceDetection.elementWall import _completeSupport as operation
        elif arguments.term == "impulse":
            from warpSPH.modules.mdbc.elementWall import _elementWallImpulse as operation
        elif arguments.term in ("affine-viscosity", "projected-viscosity"):
            from warpSPH.modules.deltaSPH.elementWall import _affineViscosityWall as operation
        else:
            from warpSPH.modules.deltaSPH.elementWall import _viscosityWall as operation

        kernels = _tensile_operations(arguments.geometry) if arguments.tensile_dispatch else {None: operation}
        for variant, operation in kernels.items():
            folder = out / Path(name).stem
            if variant is not None:
                folder /= variant
            folder.mkdir(parents=True, exist_ok=True)
            capture(operation, wp.get_device(arguments.device), 256, folder)
    print(out / name)


if __name__ == "__main__":
    main()
