"""Read-only shifting on finalized steps of registered cases."""

from dataclasses import replace
from math import ceil
import sys

import pytest
import torch

from test_registered_geometry import _attach_probes, _compare, _obstacle_body, _snapshot, maple

pytestmark = pytest.mark.registered_case


def _same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _run(case, tensor, *, steps, probes=None, params=None, graph=False, observe=None):
    from warpSPH.modules.shifting.transport import shiftTransport
    from warpSPH.runner import run

    shifts = []
    inputs = None
    like = tensor(0)

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        if probes is not None:
            system.state, _ = _attach_probes(system.state, probes(ctx, system.state))

    def trace(frame, event, result):
        nonlocal inputs
        if (event == "return" and frame.f_code is shiftTransport.__code__
                and len(shifts) == steps - 1 and result is not None):
            state = frame.f_locals["self"].state
            inputs = state.positions.clone(), result[0].cpu().clone()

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
def test_obstacle_pair_zero_shift_on_live_wall_contacts(tensor, maple, variant, upper_kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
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
        positions, original = inputs
        state = replace(system.state, positions=positions)
        resolved_rows = (original != 0).any(dim=1).nonzero().flatten()
        extra = resolved_rows[::max(1, ceil(len(resolved_rows) / 96))]
        data, _ = _snapshot(system.boundaryAdjacency, state, ctx.config.domain, extra)
        snapshots.append((state, original, observed, data))

    result, _ = _run(case, tensor, probes=probes, params=params, steps=steps, observe=observe)
    for name in ("positions", "velocities", "densities"):
        assert _same_bits(getattr(result.state.state, name), getattr(baseline.state.state, name)), name

    (state, original, observed, data), = snapshots
    _, _, selected = next(iter(data.values()))
    live = torch.zeros(len(selected), dtype=torch.bool)
    for (counts, _), (_, _, rows) in zip(_compare(maple, list(data.values()))[2], data.values(), strict=True):
        assert torch.equal(rows, selected)
        live |= counts > 0
    kinds = state.kinds.cpu()
    fluid = kinds[selected] == 0
    restricted = live & fluid
    unshifted = original[selected]
    resolved = unshifted.abs().amax(1) > 0
    assert (restricted & resolved).any(), "Fluid in contact must have a nonzero original shift"
    assert (~restricted & fluid & resolved).any(), "The case must also shift fluid away from contact"
    expected = torch.where(restricted[:, None], torch.zeros_like(unshifted), unshifted)
    torch.testing.assert_close(observed[selected], expected, atol=0, rtol=0)
    assert torch.equal(observed[kinds != 0], original[kinds != 0])


def test_driven_square_replays_zero_shift(tensor):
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
