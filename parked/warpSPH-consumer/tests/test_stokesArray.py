"""Canonical stokesArray registered-case coverage."""
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import warp as wp

pytest.importorskip('warpSPHBoundaries')

from warpSPH.cases.boundaries.stokesArray import stokesArrayCase
from warpSPH.runner import run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPH.runner.runner import prepareContext


def spec(*, device='cpu', nSteps=8, **params):
    case = stokesArrayCase
    declared = dict(case.params, shiftScheme='deltaSPH')
    declared.update(params)
    return CaseSpec(caseName=case.name, scheme=case.scheme, params=declared).merged(**case.defaults).merged(
        device=device, nx=32, nSteps=nSteps, execution='eager', cudaGraph=False,
        plot=False, store=False, progress=False, video=False, show=False, quiet=True)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('shape', ['disk', 'square'])
@pytest.mark.parametrize('law', ['alpha', 'morris'])
def test_periodic_body_and_drag_use_the_registered_wall(device, shape, law):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    r = run(stokesArrayCase, spec(device=device, shape=shape, fluidViscosity=law))
    assert r.nSteps == 8 and not r.diverged
    state = r.state.state
    cfg = r.ctx.schemeConfig
    wall = cfg._fluxbridgeWall
    wall.check()
    assert cfg.boundaryProvider is None
    assert wall.periodic_wall and all(wall.bodies.periodic)
    assert wall.bodies.bodies[0].geometry.periodic_seams is None
    assert wall.morris == (law == 'morris')
    assert bool((state.kinds == 0).all())

    local = state.positions - .5
    if shape == 'disk':
        assert wall.bodies.bodies[0].kind == 'discs'
        radius, cut = .2, 0.
        assert wall.n == pytest.approx(32 * 32 * (1. - np.pi * (radius + cut) ** 2), rel=.02)
        distance = local.norm(dim=1) - radius
        assert float(distance.min()) > cut
    else:
        assert wall.bodies.bodies[0].kind == 'edges' and wall.bodies.bodies[0].geometry.element_count == 4
        displacement = local.abs() - 1. / 6.
        distance = displacement.clamp_min(0.).norm(dim=1) + displacement.max(dim=1).values.clamp_max(0.)
        assert float(distance.min()) > 0.
    assert cfg._fluxbridgeObstacleLoad.partials.size <= 128
    assert cfg._fluxbridgeObstacleLoad.output.size == 6

    # The retained arrays are the last RHS, while arrival positions belong to
    # the returned step. React with the same masses, but independent arithmetic.
    load = cfg._fluxbridgeObstacleLoad.values
    p, v = (-(state.masses[:, None] * wall.output_views[name]).sum(dim=0)
            for name in ('pressure', 'viscosity'))
    expected_force = torch.stack((p, v, p+v), dim=1)
    budget = 1e-5 if state.positions.dtype == torch.float32 else 1e-10
    torch.testing.assert_close(load, expected_force, rtol=budget, atol=budget)
    assert float(load[0, 0]) > 0. and float(load[0, 1]) > 0.
    assert abs(float(load[1, 2])) < budget

    diagnostic = r.trajectory[-1]
    assert diagnostic['bodyLoad'] == float(load[0, 2])
    assert diagnostic['bodyPressureLoad'] == float(load[0, 0])
    assert diagnostic['bodyViscousLoad'] == float(load[0, 1])
    assert diagnostic['superficialVelocity'] > 0.
    scale = cfg.fluid.restDensity * r.ctx.scratch['nuNominal'] * diagnostic['superficialVelocity']
    assert diagnostic['dragCoefficient'] == pytest.approx(diagnostic['bodyLoad'] / scale)

    stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(state.positions.device)))
              if state.positions.is_cuda else nullcontext())
    with stream:
        wall.update(state)
        first = wall.evaluator.values.numpy().copy()
        np.testing.assert_allclose(wall.distance.numpy(), distance.detach().cpu().numpy(), rtol=budget, atol=budget)
        state.positions = state.positions + state.positions.new_tensor([1., -1.])
        wall.update(state)
        wall.check()
        np.testing.assert_allclose(wall.distance.numpy(), distance.detach().cpu().numpy(), rtol=budget, atol=budget)
        np.testing.assert_allclose(wall.evaluator.values.numpy() * .125 ** 2, first * .125 ** 2,
                                   rtol=budget, atol=4 * budget)


@pytest.mark.parametrize('changes,pattern', [
    ({'shape': 'ellipse'}, 'shape=disk or shape=square'),
    ({'wallRepresentation': 'analytic'}, 'requires wallRepresentation=fluxbridge'),
    ({'wallPressureViscous': True}, 'viscous-pressure'),
    ({'wallViscosityClosure': 'noslipMoment'}, 'delta mirror viscosity'),
])
def test_stokes_array_rejects_other_wall_models(changes, pattern):
    with pytest.raises((NotImplementedError, ValueError), match=pattern):
        prepareContext(stokesArrayCase, spec(**changes))


@pytest.mark.parametrize('scheme', ['dfsph', 'iisph'])
def test_stokes_array_does_not_select_an_unconnected_projection_wall(scheme):
    with pytest.raises(NotImplementedError, match='require 2D deltaSPH'):
        prepareContext(stokesArrayCase, spec().merged(scheme=scheme))


@pytest.mark.parametrize('mode', [{'cudaGraph': True}, {'execution': 'graph'}])
def test_compact_wall_load_reports_explicit_graph_request(mode):
    with pytest.raises(NotImplementedError, match='requires eager execution'):
        prepareContext(stokesArrayCase, spec().merged(**mode))


def test_michel_support_can_reach_two_images():
    result = run(stokesArrayCase, spec(R=.4, shiftScheme='michel2022', nSteps=4))
    assert result.nSteps == 4 and not result.diverged
    wall = result.ctx.schemeConfig._fluxbridgeWall
    wall.check()
    offsets = wp.to_torch(wall.evaluator.groups[0].batch.offsets)
    assert int((offsets[1:]-offsets[:-1]).max()) > 1


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('shape', ['disk', 'square'])
@pytest.mark.parametrize('freeze', [False, True])
def test_fixed_load_reacts_to_applied_wall_acceleration(device, shape, freeze):
    from warpSPH.enumTypes import DensityDiffusionScheme
    from warpSPH.modules.analyticBoundary.stages import bookWallLoads
    from warpSPH.modules.deltaSPH.stages import diffusionRates
    from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
    from warpSPH.modules.pressure import computePressureForceSurfaceAware

    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    result = run(stokesArrayCase, spec(device=device, shape=shape, f=.25, nSteps=2))
    ctx = result.ctx
    scheme, state = ctx.schemeConfig, result.state.state
    wall = scheme._fluxbridgeWall
    adjacency = result.state.adjacency
    scheme.freezeDiffusionAcrossStages = freeze
    scheme.diffusionParams.densityDiffusionTerm = DensityDiffusionScheme.densityOnly
    budget = 1e-5 if state.positions.dtype == torch.float32 else 1e-10
    wall.update(state)
    state.velocities = torch.stack((state.positions[:,1], -.25*state.positions[:,0]), dim=1)
    state.surfaceIndicators.zero_()
    state.surfaceIndicators[::3] = 1
    state.pressures = state.positions[:,0] - .3*state.positions[:,1]
    force_from = lambda acc: -(state.masses[:,None]*acc).sum(dim=0)

    fluid_only = None
    saved_viscosity = None
    for stage in (0, 1):
        total_pressure = computePressureForceSurfaceAware(state, ctx.config, scheme, adjacency, wall=wall)
        fluid_pressure = computePressureForceSurfaceAware(state, ctx.config, scheme, adjacency, wall=False)
        if not freeze or stage == 0:
            fluid_only = computeVelocityDiffusion(state, ctx.config, scheme, adjacency, wall=False,
                                                   boundaryRepresentation='analytic')
        _, total_diffusion, wall_viscosity = diffusionRates(
            state, ctx.config, scheme, adjacency, None, wall, stage, returnWallParts=True)
        bookWallLoads(wall, state, scheme, wall_viscosity)
        expected_pressure = force_from(total_pressure-fluid_pressure)
        expected_viscosity = force_from(total_diffusion-fluid_only)
        load = scheme._fluxbridgeObstacleLoad.values
        torch.testing.assert_close(load[:,0], expected_pressure, atol=budget, rtol=budget)
        torch.testing.assert_close(load[:,1], expected_viscosity, atol=budget, rtol=budget)
        assert float(expected_pressure.norm()) > budget
        assert float(expected_viscosity.norm()) > budget
        if stage == 0:
            saved_viscosity = load[:,1].clone()
            state.velocities = 2*state.velocities
            state.pressures = .5-state.pressures
        else:
            torch.testing.assert_close(load[:,1], saved_viscosity if freeze else 2*saved_viscosity,
                                       atol=budget, rtol=budget)
