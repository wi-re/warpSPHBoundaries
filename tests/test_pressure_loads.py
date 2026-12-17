"""Measured pressure loads on sampled rigid bodies in registered delta-SPH cases.

The cases run through warpSPH's runner as registered. At the last step's
evaluations the test takes the stage state and loads the delta-SPH step
returns and checks Newton's third law against the force the fluid receives:
the existing pressure operator, evaluated at the fluid particles with one
body's wall rows as their only boundary neighbours (other walls relabelled as
ghosts, which the operator skips), gives the acceleration the fluid takes from
that body. The body's measured force must be minus the sum of `m_f a_f`. Pair
forces are central, so its torque about the body centre is the same sum of
`(x_f - c) x (-m_f a_f)`.

A pressure force whose reaction has no wall-row evaluation (`symmetric`) runs
with sampled bodies and leaves the pressure load unmeasured. (A renormalized
pressure force has none either, but `movingObstacle`'s surface detection
provides no renormalization state, so it does not run there with or without
bodies.)
"""

from dataclasses import replace
from importlib import import_module

import pytest
import torch

from test_registered_geometry import run_observed_delta

pytestmark = pytest.mark.registered_case

STEPS = 30
PRESSURE = 0


def _fluidReaction(state, adjacency, config, schemeConfig):
    """Per sampled body: (force, torque, force scale, torque scale) from the fluid side, float64."""
    from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
    from warpSPHCore import OperationDirection, OperationProperties, SupportScheme

    fluid = state.kinds == 0
    lengths = (config.domain.max - config.domain.min).to(torch.float64)
    periodic = config.domain.periodic.to(torch.bool)
    results = {}
    for row, body in enumerate(state.rigidBodies):
        if body.discretization is not None:
            continue
        kinds = state.kinds.clone()
        others = kinds == 1
        others[body.particleIndices] = False
        kinds[others] = 2
        acceleration = computePressureSurfaceAwareWarp(
            replace(state, kinds=kinds),
            operationProperties=OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                                    operationMode=OperationDirection.BoundaryToFluid),
            domain=config.domain, adjacency=adjacency, queryPressures=state.pressures,
            pressureTerm=schemeConfig.pressureForceTerm, querySurfaceMask=state.surfaceIndicators)
        force = -(state.masses[:, None] * acceleration)[fluid].double()
        lever = state.positions[fluid].double() - state.bodyPoses[row, :2].double()
        lever = torch.where(periodic, lever - lengths * torch.round(lever / lengths), lever)
        torque = lever[:, 0] * force[:, 1] - lever[:, 1] * force[:, 0]
        results[row] = (force.sum(0).cpu(), torque.sum().cpu(), force.abs().sum(0).cpu(),
                        (lever.norm(dim=1) * force.norm(dim=1)).sum().cpu())
    return results


def _run(case_name, tensor, monkeypatch, configure=None, steps=STEPS):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration, run

    like = tensor(0)
    case = importCase(case_name)
    params = {}
    if case_name == "obstaclePair":
        params = dict(RunConfiguration(case=case.name, variant="circleBox").resolve(case).params)
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta._deltaSPH_rhs
    calls, stages = [0], []

    def rhs(system, dt, config, schemeConfig, *args, **kwargs):
        result = original(system, dt, config, schemeConfig, *args, **kwargs)
        calls[0] += 1
        if calls[0] > 2 * (steps - 1):
            adjacency, state, loads = result[1], result[2], result[-1]
            stage = dict(bodies=loads.bodies.detach().cpu().double(), measured=loads.measured.detach().cpu(),
                         walls={channel: forces.detach().cpu().double() for channel, forces in loads.walls.items()})
            if configure is None:
                assert schemeConfig.pressureForceTerm.name == "Antuono"
                stage.update(fluid=_fluidReaction(state, adjacency, config, schemeConfig),
                             scale=float(state.positions.abs().max() / state.supports.min()))
            stages.append(stage)
        return result

    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    if configure is not None:
        registered = case.initialConditions

        def initialConditions(ctx, system):
            registered(ctx, system)
            configure(ctx.schemeConfig)
        case = replace(case, initialConditions=initialConditions)
    result = run(case, device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                 nSteps=steps, cudaGraph=False, plot=False, video=False, store=False,
                 show=False, progress=True, quiet=True, params=params)
    assert not result.diverged and len(stages) == 2
    return stages


@pytest.mark.parametrize("case_name", ["movingObstacle", "obstaclePair"])
def test_pressure_loads_balance_the_force_the_fluid_receives(tensor, monkeypatch, case_name):
    stages = _run(case_name, tensor, monkeypatch)
    eps = torch.finfo(tensor(0).dtype).eps
    for stage in stages:
        assert stage["fluid"], "The case has no sampled body"
        assert stage["measured"][:, PRESSURE].all() and not stage["measured"][:, PRESSURE + 1:].any()
        assert set(stage["walls"]) == {PRESSURE}, "Only pressure is measured"
        loads = stage["bodies"]
        assert (loads[:, 1:] == 0).all(), "Viscous and gravity channels carry no load here"
        # Both sides sum the same pair terms in another order; displacements
        # lose eps |x| to absolute coordinates, about |x|/h relative to a pair.
        factor = 64 * eps * (1 + stage["scale"])
        for row, (force, torque, forceScale, torqueScale) in stage["fluid"].items():
            measured = loads[row, PRESSURE]
            assert ((measured[:2] - force).abs() <= factor * forceScale).all(), (row, measured, force, forceScale)
            assert abs(measured[2] - torque) <= factor * torqueScale, (row, measured, torque, torqueScale)
            # The load is resolved well above that rounding.
            assert force.abs().max() > 100 * factor * forceScale.max(), (row, force, forceScale)


def test_pressure_form_without_a_wall_reaction_leaves_the_load_unmeasured(tensor, monkeypatch):
    from warpSPH.enumTypes import PressureForceScheme

    def configure(schemeConfig):
        schemeConfig.pressureForceTerm = PressureForceScheme.symmetric

    stages = _run("movingObstacle", tensor, monkeypatch, configure, steps=2)
    for stage in stages:
        assert not stage["measured"].any() and not stage["walls"], "An unmeasured channel must not look measured"
        assert (stage["bodies"] == 0).all()


def test_driven_square_cuda_replay_preserves_every_stage_load(tensor):
    from warpSPH.cases import importCase
    from warpSPH.rigidBody.loads import StageLoads

    like = tensor(0)
    if not like.is_cuda:
        pytest.skip("CUDA replay")

    case = importCase("drivenSquare")

    def snapshot(update):
        return {name: value.clone() if isinstance(value, torch.Tensor) else value
                for name, value in vars(update).items()}

    def run_case(use_graph):
        stages, times = [], []

        def observe_stage(result, inputs):
            load = result[-1]
            assert isinstance(load, StageLoads)
            stages.append((snapshot(result[0]), load.clone(), inputs.get("replayed", False)))

        def observe_time(ctx, system, step):
            if case.postStep is not None:
                case.postStep(ctx, system, step)
            assert system.t.ndim == 0 and system.t.device == like.device and system.t.dtype == like.dtype
            times.append(system.t.clone())

        result = run_observed_delta(replace(case, postStep=observe_time), tensor, observe_stage,
                                    probes=None, steps=8, params={}, graph=use_graph)
        return result, stages, times

    eager, eager_stages, eager_times = run_case(False)
    graph, graph_stages, graph_times = run_case(True)
    step_graph = graph.ctx.scratch["stepGraph"]
    assert step_graph.disabled is None, step_graph.disabled
    assert len(eager_stages) == len(graph_stages) == 2 * len(eager_times) == 2 * len(graph_times) == 16
    assert torch.equal(torch.stack(eager_times), torch.stack(graph_times))
    for field in ('bodyPoses', 'positions', 'velocities', 'densities'):
        a, b = (getattr(result.state.state, field) for result in (eager, graph))
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), field
    replayed_pressure = False
    for (eager_update, eager_load, _), (graph_update, graph_load, replayed) in zip(
            eager_stages, graph_stages, strict=True):
        assert eager_update.keys() == graph_update.keys()
        for name, a in eager_update.items():
            b = graph_update[name]
            if isinstance(a, torch.Tensor):
                assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name
            else:
                assert a == b, name
        assert torch.equal(graph_load.bodies, eager_load.bodies)
        assert torch.equal(graph_load.measured, eager_load.measured)
        assert graph_load.walls.keys() == eager_load.walls.keys()
        for channel in eager_load.walls:
            assert torch.equal(graph_load.walls[channel], eager_load.walls[channel])
        replayed_pressure |= replayed and bool(graph_load.walls[PRESSURE].any())
    assert replayed_pressure
