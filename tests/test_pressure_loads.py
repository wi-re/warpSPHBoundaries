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
"""

from dataclasses import replace
from importlib import import_module

import pytest
import torch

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


def _run(case_name, tensor, monkeypatch):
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
        if calls[0] > 2 * (STEPS - 1):
            adjacency, state, loads = result[1], result[2], result[5]
            assert schemeConfig.pressureForceTerm.name == "Antuono"
            stages.append(dict(
                fluid=_fluidReaction(state, adjacency, config, schemeConfig),
                bodies=loads.bodies.detach().cpu().double(),
                wallForces=loads.wallForces.detach().cpu().double(),
                scale=float(state.positions.abs().max() / state.supports.min())))
        return result

    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    result = run(case, device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                 nSteps=STEPS, cudaGraph=False, plot=False, video=False, store=False,
                 show=False, progress=True, quiet=True, params=params)
    assert not result.diverged and len(stages) == 2
    return stages


@pytest.mark.parametrize("case_name", ["movingObstacle", "obstaclePair"])
def test_pressure_loads_balance_the_force_the_fluid_receives(tensor, monkeypatch, case_name):
    stages = _run(case_name, tensor, monkeypatch)
    eps = torch.finfo(tensor(0).dtype).eps
    for stage in stages:
        assert stage["fluid"], "The case has no sampled body"
        assert (stage["wallForces"][:, 1:] == 0).all(), "Only the pressure channel is measured"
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
