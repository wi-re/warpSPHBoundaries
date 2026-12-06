"""Exercise active element walls through the registered delta-SPH case."""

from dataclasses import replace
import sys

import pytest
import torch

pytestmark = pytest.mark.registered_case


@pytest.mark.parametrize(('sampled', 'element', 'integrator'), [
    ('default', 'elementDiscs', 'rungeKutta2'),
    ('circleBox', 'elementCircleBox', 'symplecticEuler'),
])
def test_obstacle_pair_advances_with_element_walls(tensor, sampled, element, integrator):
    from warpSPH.cases import importCase
    from warpSPH.modules.deltaSPH.stages import diffusionRates
    from warpSPH.modules.momentum import computeMomentum
    from warpSPH.modules.momentum.elementWall import continuityWallRate
    from warpSPH.modules.pressure import computePressureForceSurfaceAware
    from warpSPH.modules.shifting.transport import shiftTransport
    from warpSPH.runner import RunConfiguration, run
    from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs
    from warpSPH.systems.weaklyCompressible import WeaklyCompressibleSystem

    case = importCase('obstaclePair')
    like = tensor(0)
    options = dict(device=str(like.device), precision=str(like.dtype).split('.')[-1],
                   integrationScheme=integrator, cudaGraph=False, plot=False, video=False,
                   store=False, show=False, progress=False, quiet=True)
    initial = []
    assembly, drift = [], []
    before_shift = None

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        state = system.state
        rows = state.kinds == 0
        initial.append(tuple(getattr(state, key)[rows].clone() for key in (
            'UIDs', 'positions', 'velocities', 'densities', 'masses', 'supports')))

    def observe(frame, event, result):
        nonlocal before_shift
        if event != 'return' or result is None:
            return
        if frame.f_code is _deltaSPH_rhs.__code__ and len(assembly) < 4:
            update, adjacency, state, _, wall_rate, wall_pressure, wall_viscosity, _ = result
            inputs = frame.f_locals
            config, scheme = inputs['config'], inputs['schemeConfig']
            continuity = computeMomentum(state, config, scheme, adjacency)
            pressure = computePressureForceSurfaceAware(state, config, scheme, adjacency)
            diffusion, dissipation = diffusionRates(state, config, scheme, adjacency, None, None)
            expected = (pressure + wall_pressure + inputs['dvdt_forcing'] + inputs['dvdt_gravity']
                        + dissipation + wall_viscosity)
            eps = torch.finfo(like.dtype).eps
            torch.testing.assert_close(update.dvdt, expected, atol=32 * eps, rtol=32 * eps)
            torch.testing.assert_close(update.drhodt, continuity + wall_rate + diffusion, atol=32 * eps, rtol=32 * eps)
            assembly.append(tuple(bool(value.any()) for value in (wall_rate, wall_pressure, wall_viscosity)))
        elif frame.f_code is WeaklyCompressibleSystem.drift_rates.__code__:
            inputs = frame.f_locals
            state, boundary = inputs['state'], inputs['boundary']
            config, scheme = inputs['config'], inputs['schemeConfig']
            fluid_rate = computeMomentum(state, config, scheme, inputs['adjacency'])
            wall_rate = continuityWallRate(boundary, state, config.domain, config.kernel)
            torch.testing.assert_close(result.drhodt_kin, fluid_rate + wall_rate, atol=0, rtol=0)
            drift.append(bool(wall_rate.any()))
        elif frame.f_code is shiftTransport.__code__:
            before_shift = frame.f_locals['self'].state.positions.clone()

    def post_step(ctx, system, step):
        state = system.state
        assert not (state.kinds != 0).any()
        assert system.elementWallImpulse is None
        assert system.elementWallShift is not None
        torch.testing.assert_close(state.positions, before_shift + system.elementWallShift, atol=0, rtol=0)

    baseline = RunConfiguration(case=case.name, variant=sampled,
                                solver={'mdbcNoPenShiftMode': 'off'}).resolve(case)
    active = RunConfiguration(case=case.name, variant=element).resolve(case)
    run(replace(case, initialConditions=initial_conditions), baseline, nSteps=1, **options)
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        result = run(replace(case, initialConditions=initial_conditions, postStep=post_step),
                     active, nSteps=4, **options)
    finally:
        sys.setprofile(previous)
    assert result.nSteps == 4 and not result.diverged
    for baseline, active in zip(*initial, strict=True):
        torch.testing.assert_close(active, baseline, atol=0, rtol=0)
    assert len(assembly) == 4 and all(any(values) for values in zip(*assembly, strict=True))
    if integrator == 'symplecticEuler':
        assert any(drift)


def test_element_contact_impulse_changes_accepted_velocity(tensor):
    from warpSPH.cases import importCase
    from warpSPH.modules.mdbc.elementWall import elementWallImpulse
    from warpSPH.runner import RunConfiguration, run

    case = importCase('obstaclePair')
    spec = RunConfiguration(case=case.name, variant='elementDiscs',
                            solver={'mdbcNoPenShiftMode': 'impulse'}).resolve(case)
    previous_velocity = None
    corrected = []

    def observe(frame, event, result):
        nonlocal previous_velocity
        if event == 'return' and frame.f_code is elementWallImpulse.__code__ and result is not None:
            previous_velocity = frame.f_locals['state'].velocities.clone()

    def post_step(ctx, system, step):
        impulse = system.elementWallImpulse
        torch.testing.assert_close(system.state.velocities, previous_velocity + impulse, atol=0, rtol=0)
        corrected.append(bool((system.state.velocities != previous_velocity).any()))

    like = tensor(0)
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        result = run(replace(case, postStep=post_step), spec, nSteps=4, device=str(like.device),
                     precision=str(like.dtype).split('.')[-1], cudaGraph=False, plot=False, video=False,
                     store=False, show=False, progress=False, quiet=True)
    finally:
        sys.setprofile(previous)
    assert result.nSteps == 4 and not result.diverged and any(corrected)
