"""Read-only shifting on finalized steps of registered cases."""

from dataclasses import replace
from math import ceil
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_registered_geometry import _attach_probes, _fluid_snapshot, _maple_literal, _obstacle_body, _snapshot, maple

pytestmark = pytest.mark.registered_case


def _same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _reference_shift(maple, geometry, shift):
    args = geometry[0]
    groups = [[group.elements, group.radii, group.owners] for group in geometry]
    source = ",".join(map(_maple_literal, (args.queries, args.supports, shift.tolist(),
                                           groups, args.extent, args.periodic)))
    path = Path(__file__).resolve().parents[1] / "maple" / "65_element_wall_shift.mpl"
    result = subprocess.run([maple, "-q"], input=f'read "{path}":\nreportWallShifts({source}):\nquit:\n',
                            text=True, capture_output=True, check=True, cwd=path.parents[1], timeout=90)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    rows = {}
    for line in result.stdout.splitlines():
        if line.startswith("SHIFT "):
            _, i, x, y, gap, live = line.split()
            rows[int(i)] = (float(x), float(y), float(gap), int(live))
    assert set(rows) == set(range(len(shift)))
    return torch.tensor([rows[i] for i in range(len(shift))], dtype=torch.float64)


def _run(case, tensor, *, steps, probes=None, params=None, graph=False, observe=None):
    from warpSPH.modules.shifting.transport import shiftTransport
    from warpSPH.runner import run

    shifts = []
    inputs = None
    like = tensor(0)

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        if probes is not None:
            system.state, _ = _attach_probes(system.state, probes(ctx, system.state), ctx.schemeConfig.regions)

    def trace(frame, event, result):
        nonlocal inputs
        if (event == "return" and frame.f_code is shiftTransport.__code__
                and len(shifts) == steps - 1 and result is not None):
            state = frame.f_locals["self"].state
            frozen = replace(state, positions=state.positions.clone(), densities=state.densities.clone(),
                             velocities=state.velocities.clone())
            inputs = frozen, frame.f_locals["dt"], result[0].cpu().clone()

    def post_step(ctx, system, step):
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        shift = system.elementWallShift
        shifts.append(None if shift is None else shift.cpu().clone())
        if observe is not None and len(shifts) == steps:
            observe(ctx, system, inputs, shifts[-1])

    previous = sys.getprofile()
    if observe is not None:
        sys.setprofile(trace)
    try:
        result = run(replace(case, initialConditions=initial_conditions, postStep=post_step),
                     device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                     nSteps=steps, cudaGraph=graph, params=params or {}, plot=False,
                     video=False, store=False, show=False, progress=False, quiet=True)
    finally:
        if observe is not None:
            sys.setprofile(previous)
    assert result.nSteps == len(shifts) == steps and not result.diverged
    return result, shifts


@pytest.mark.parametrize(("variant", "upper_kind"), [
    ("default", "discs"), ("circleBox", "polygons"), ("circleBox", "triangles"),
])
def test_obstacle_pair_project_shift_on_live_wall_contacts(tensor, maple, variant, upper_kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.modules.shifting.elementWall import elementWallShift
    from warpSPH.modules.shifting.wrapper import solveShifting
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    # Use enough of the unmodified startup transient to resolve shifts in FP32.
    steps = 40
    baseline, baseline_shifts = _run(case, tensor, params=params, steps=steps)
    assert all(shift is None for shift in baseline_shifts)
    snapshots = []

    def probes(ctx, state):
        return [_obstacle_body(state, row, kind, *shapeArgs(shape, size), centre)
                for row, (kind, (shape, size, centre)) in enumerate(zip(
                    ("discs", upper_kind), obstacleGeometry(ctx), strict=True))]

    def observe(ctx, system, inputs, observed):
        state, dt, original = inputs
        resolved_rows = (original != 0).any(dim=1).nonzero().flatten()
        extra = resolved_rows[::max(1, ceil(len(resolved_rows) / 96))]
        data, _ = _snapshot(system.boundaryAdjacency, state, ctx.config.domain, extra)

        # Re-evaluate the same shifting law on the frozen accepted fluid,
        # with a fresh particle list containing only the fluid references.
        frozen = _fluid_snapshot(state)
        proposed = solveShifting(frozen, ctx.config, ctx.schemeConfig, adjacency=None, dt=dt)
        boundary = buildBoundaryAdjacency(frozen, ctx.config.domain, verletScale=ctx.config.verletScale)
        projected = elementWallShift(boundary, frozen, ctx.config.domain, proposed)
        fluid = state.kinds.cpu() == 0
        fluid_proposed, fluid_projected = torch.zeros_like(original), torch.zeros_like(observed)
        fluid_proposed[fluid] = proposed.cpu()
        fluid_projected[fluid] = projected.cpu()
        snapshots.append((state, data, original, observed, fluid_proposed, fluid_projected))

    result, _ = _run(case, tensor, probes=probes, params=params, steps=steps, observe=observe)
    for name in ("positions", "velocities", "densities"):
        assert _same_bits(getattr(result.state.state, name), getattr(baseline.state.state, name)), name

    (state, data, original, observed, fluid_proposed, fluid_projected), = snapshots
    _, _, selected = next(iter(data.values()))
    geometry = []
    for inputs, _, rows in data.values():
        assert torch.equal(rows, selected)
        geometry.append(inputs)
    kinds = state.kinds.cpu()
    fluid = kinds[selected] == 0
    restricted = _check_projected_shift(maple, geometry, selected, fluid, kinds, original, observed)
    _check_projected_shift(maple, geometry, selected, fluid, kinds, fluid_proposed, fluid_projected)
    near = selected[restricted]
    dx = result.ctx.config.dx
    change = (fluid_proposed[near].double() - original[near].double()).norm(dim=1).max() / dx
    residual = (fluid_projected[near].double() - observed[near].double()).norm(dim=1).max() / dx
    print(f"{variant} {upper_kind}: {len(near)} contact rows, max stencil shift change/dx "
          f"{float(change):.3e}, after projection/dx {float(residual):.3e}")


def _check_projected_shift(maple, geometry, selected, fluid, kinds, original, observed):
    unshifted = original[selected]
    reference = _reference_shift(maple, geometry, unshifted)
    gap, counts = reference[:, 2:].T
    restricted = (counts > 0) & fluid
    assert (gap[restricted] > 0).all(), "The registered probe exercises the exterior projection"
    expected = torch.where(restricted[:, None], reference[:, :2], unshifted.double())

    # Position roundoff changes the unit normal by O(eps*length/gap).
    # Apply that bound to the shift scale for each body's projection.
    speed = unshifted.double().norm(dim=1)
    eps = torch.finfo(unshifted.dtype).eps
    extent = max(geometry[0].extent)
    tolerance = torch.zeros_like(speed)
    tolerance[restricted] = 16 * eps * speed[restricted] * counts[restricted] * (1 + extent/gap[restricted])
    resolved = unshifted.abs().amax(1) > 0
    removed = (unshifted.double() - expected).norm(dim=1)
    assert (restricted & (removed > 8*tolerance)).any(), "The case exercises inward shift removal"
    assert (restricted & (expected.norm(dim=1) > 8*tolerance)).any(), "The case retains resolved shift at contact"
    assert (~restricted & fluid & resolved).any(), "The case must also shift fluid away from contact"
    err = (observed[selected].double() - expected).norm(dim=1)
    assert (err <= tolerance).all(), (err.max(), (err-tolerance).max())
    assert torch.equal(observed[kinds != 0], original[kinds != 0])
    return restricted


def test_driven_square_replays_projected_shift(tensor):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs

    if not tensor(0).is_cuda:
        pytest.skip("CUDA replay")
    case = importCase("drivenSquare")

    def probes(ctx, state):
        size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"), ctx.param("obstacleAspect"))
        body, pose, source = _obstacle_body(state, 0, "polygons", size, ctx.param("obstacleOffset"))
        return [(replace(body, prescribedAcceleration=state.rigidBodies[source].prescribedAcceleration), pose, source)]

    accepted_replays = 0
    replayed_nonzero_shift = False

    def post_step(ctx, system, step):
        nonlocal accepted_replays, replayed_nonzero_shift
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        graph = ctx.scratch["stepGraph"]
        accepted = graph.replays - graph.fallbacks
        if graph.disabled is None and accepted > accepted_replays and system.elementWallShift.any():
            replayed_nonzero_shift = True
        accepted_replays = accepted

    eager, expected = _run(case, tensor, probes=probes, steps=50)
    replayed, observed = _run(replace(case, postStep=post_step), tensor, probes=probes, steps=50, graph=True)
    graph = replayed.ctx.scratch["stepGraph"]
    assert graph.disabled is None, graph.disabled
    assert replayed_nonzero_shift
    assert torch.equal(eager.state.state.bodyPoses[0], eager.state.state.bodyPoses[1])
    for a, b in zip(expected, observed, strict=True):
        assert _same_bits(a, b)
    for name in ("positions", "velocities", "densities", "bodyPoses"):
        assert _same_bits(getattr(eager.state.state, name), getattr(replayed.state.state, name)), name
