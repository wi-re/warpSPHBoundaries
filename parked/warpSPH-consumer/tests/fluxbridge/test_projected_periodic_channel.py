"""The registered native pressure solve with fixed authored periodic plates."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from warpSPH.cases.boundaries.periodicChannel import periodicChannelCase
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.modules.deltaSPH import computeVelocityDiffusion
from warpSPH.modules.dfsph import composition
from warpSPH.modules.iisph.wp_densityRate import computeIISPHDensityRate
from warpSPH.runner import run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHCore.type_config import get_torch_precision


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_dfsph_shift_projects_compression_at_fixed_periodic_plates(device, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    records = []
    original = composition.solve

    def measure_solve(state, cfg, sc, dt, geometry, mode, velocity, history, **kwargs):
        result = original(state, cfg, sc, dt, geometry, mode, velocity, history, **kwargs)
        if mode == 'divergence':
            volumes, _, wall_gradient = geometry.args[:3]
            def rate(v):
                return computeIISPHDensityRate(state, cfg, geometry.adjacency, v, volumes, wall_gradient)
            before = float(rate(velocity).clamp_min(0).mean())
            after = float(rate(velocity+dt*result.acceleration).clamp_min(0).mean())
            records.append((mode, result.iterations, result.termination, float(result.pressure.max()), before, after))
        else:
            records.append((mode, result.iterations, result.termination, float(result.pressure.max()), 0., 0.))
        return result

    monkeypatch.setattr(composition, 'solve', measure_solve)

    def initialize(ctx, system):
        periodicChannelCase.initialConditions(ctx, system)
        y = system.state.positions[:, 1]
        system.state.velocities[:, 1] = .005*torch.sin(4*torch.pi*y)

    case = replace(periodicChannelCase, initialConditions=initialize)
    spec = CaseSpec(scheme='dfsphShift', params={
        **case.params, 'wallViscosityClosure': 'noslipMoment',
        'shifting': False, 'measurePlateLoad': False,
    }).merged(**case.defaults).merged(
        scheme='dfsphShift', device=device, precision=precision, nx=32, nSteps=3, dt=.001,
        tLimit=None, integrationScheme='semiImplicitEuler', cudaGraph=False, execution='eager',
        adaptiveDt=False, plot=False, store=False, show=False, progress=False, quiet=True,
    )
    completed = run(case, spec)
    assert not completed.diverged and completed.nSteps == 3
    assert [row[0] for row in records] == ['divergence', 'density'] * 3
    _, iterations, termination, pressure, before, after = records[0]
    assert iterations > 0 and termination == 'converged'
    assert pressure > 0. and 0. <= after < before
    print(precision, device, 'first compression', before, after, 'pressure', pressure)
    assert records[1][3] > 0.
    state = completed.state.state
    assert state.positions.dtype == dtype
    assert bool(torch.isfinite(state.pressures).all())
    assert bool(torch.isfinite(state.divergencePressures).all())
    assert bool((state.positions[:, 1] > 0).all() and (state.positions[:, 1] < .5).all())

    assert completed.ctx.scratch['initialMassCalibration']['method'] == 'device lattice sum'
    wall = completed.ctx.schemeConfig._fluxbridgeWall
    wall.check()
    edges = wall.bodies.bodies[0].geometry.elements.numpy()
    np.testing.assert_array_equal(edges[:, :, 0], [[-.5,.5],[.5,.5],[.5,-.5],[-.5,-.5]])
    calibration = completed.ctx.scratch['initialWallCalibration']
    lo, hi = calibration['authoredBounds']
    torch.testing.assert_close(lo, lo.new_tensor([0., 0.]), atol=0, rtol=0)
    torch.testing.assert_close(hi, hi.new_tensor([1., .5]), atol=0, rtol=0)
    # Independent radial-cap integral matched to the C2 square lattice at h/dx=4.
    dx = completed.ctx.config.dx
    clearance = 0.12995996675532467 * (4. * dx)
    lower, upper = .5*dx - clearance, .5 - .5*dx + clearance
    np.testing.assert_allclose(edges[:, :, 1], [[lower, lower], [lower, upper],
                                             [upper, upper], [upper, lower]],
                               atol=budget*dx, rtol=0)
    assert 'plateLoad' not in completed.trajectory[-1]

    # Translate only one subset by one period to exercise neighbours
    # whose stored x coordinates are a whole image apart.
    ctx, system = completed.ctx, completed.state
    cfg, sc = ctx.config, ctx.schemeConfig
    geometry = composition.geometry(system, cfg, sc)
    wall = resolveFluxBridgeWall(state, cfg, sc)
    first = computeVelocityDiffusion(state, cfg, sc, geometry.adjacency, wall=wall).clone()
    state.positions = state.positions.clone()
    state.positions[::2, 0] += 1.
    shifted = composition.geometry(system, cfg, sc)
    wall = resolveFluxBridgeWall(state, cfg, sc)
    second = computeVelocityDiffusion(state, cfg, sc, shifted.adjacency, wall=wall)
    assert float(torch.linalg.vector_norm(first)) > 0.
    torch.testing.assert_close(second, first, atol=budget, rtol=budget)


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('scheme', ['dfsph', 'dfsphPredictor', 'iisph'])
def test_periodic_projection_starts_from_relaxed_density(device, scheme):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    case = periodicChannelCase
    overrides = {'iisph': {'relaxationFactor': .3}} if scheme == 'iisph' else {}
    spec = CaseSpec(scheme=scheme, schemeOverrides=overrides, params={
        **case.params, 'fluidViscosity': 'morris', 'wallViscosityClosure': 'noslipMoment',
        'shifting': False, 'measurePlateLoad': False,
    }).merged(**case.defaults).merged(
        scheme=scheme, device=device, precision=precision, nx=16, nSteps=5, dt=.0001,
        tLimit=None, integrationScheme='semiImplicitEuler', cudaGraph=False, execution='eager',
        adaptiveDt=False, plot=False, store=False, show=False, progress=False, quiet=True,
    )
    completed = run(case, spec)
    assert not completed.diverged and completed.nSteps == 5
    assert completed.trajectory[0]['t'] == 0.
    assert completed.trajectory[0]['maxVelocity'] == 0.
    assert completed.trajectory[0]['maxDensity'] < 1.00002
    # The same unrelaxed rest lattice produced a 12.84 normal kick.
    assert max(row['maxVelocity'] for row in completed.trajectory[1:]) < .001
    assert completed.trajectory[-1]['t'] == pytest.approx(.0005)

    state = completed.state.state
    assert state.positions.dtype == state.velocities.dtype == state.pressures.dtype == dtype
    assert bool(torch.isfinite(state.pressures).all())
    assert bool((state.positions[:, 1] > 0).all() and (state.positions[:, 1] < .5).all())
    wall = completed.ctx.schemeConfig._fluxbridgeWall
    wall.check()


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('scheme', ['dfsph', 'dfsphPredictor', 'dfsphShift', 'iisph'])
def test_projected_periodic_plate_load_closes_momentum(device, scheme, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    dt = .001

    before_resampling = None
    momentum = lambda state: float((state.masses * state.velocities[:, 0]).sum())
    if scheme == 'dfsphShift':
        geometry = composition.geometry

        def capture_momentum(system, config, sc, *, dt=None):
            nonlocal before_resampling
            if dt is None:
                before_resampling = momentum(system.state)
            return geometry(system, config, sc, dt=dt)

        monkeypatch.setattr(composition, 'geometry', capture_momentum)

    def diagnostics(ctx, system):
        row = periodicChannelCase.diagnostics(ctx, system)
        state = system.state
        row['streamwiseMomentum'] = momentum(state)
        row['transportImpulse'] = 0. if before_resampling is None else momentum(state) - before_resampling
        row['bodyForce'] = float(state.masses.sum()) * ctx.param('f')
        return row

    case = replace(periodicChannelCase, diagnostics=diagnostics)
    overrides = {'iisph': {'relaxationFactor': .3}} if scheme == 'iisph' else {}
    spec = CaseSpec(scheme=scheme, schemeOverrides=overrides, params={
        **case.params, 'wallViscosityClosure': 'noslipMoment', 'shifting': False,
    }).merged(**case.defaults).merged(
        scheme=scheme, device=device, precision=precision, nx=32, nSteps=30, dt=dt,
        tLimit=None, integrationScheme='semiImplicitEuler', cudaGraph=False, execution='eager',
        adaptiveDt=False, plot=False, store=False, show=False, progress=False, quiet=True,
    )
    completed = run(case, spec)
    assert not completed.diverged and completed.nSteps == spec.nSteps
    start, *rows = completed.trajectory
    assert 'plateLoad' not in start
    assert max(abs(row['platePressureLoad']) for row in rows) > 1.e-4
    assert max(abs(row['plateViscousLoad']) for row in rows) > 1.e-4
    impulse = 0.
    for row in rows:
        assert row['plateLoad'] == pytest.approx(
            row['platePressureLoad'] + row['plateViscousLoad'], abs=budget)
        impulse += dt * (row['bodyForce'] - row['plateLoad']) + row['transportImpulse']
        assert row['streamwiseMomentum'] - start['streamwiseMomentum'] == pytest.approx(
            impulse, abs=budget)
    print(scheme, precision, device, 'final impulse error',
          rows[-1]['streamwiseMomentum'] - start['streamwiseMomentum'] - impulse,
          'last reaction', rows[-1]['platePressureLoad'], rows[-1]['plateViscousLoad'])
    plate = completed.ctx.schemeConfig._fluxbridgePlateLoad
    assert plate.partials.size <= 64 and plate.output.size == 3


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_projected_plate_reduction_uses_only_physical_pressure_stages(device):
    from types import SimpleNamespace

    import warp as wp
    from warpSPH.modules.analyticBoundary._plate_load import PlateLoad

    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10

    def physical(values):
        return torch.tensor(values, dtype=dtype, device=device)

    state = SimpleNamespace(masses=physical([.22, .25, .19, .31]),
                            densities=physical([1., 1.1, 1.2, 1.3]),
                            kinds=torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=device),
                            positions=physical([[.2, 0.], [.3, .1], [.25, .45], [.4, .5]]))
    gradient = physical([[-.6, .1], [.1, .5], [-.2, -.1], [-.15, .4]])
    known = physical([[.3, -.18], [.4, -.3], [.15, .07], [-.4, -.3]])
    viscous = physical([[.2, .1], [-.4, -.2], [.3, -.1], [.15, .5]])
    checked = []
    wall = SimpleNamespace(evaluator=SimpleNamespace(check_output_device=checked.append),
                           device=wp.get_device(device), dtype=dtype, torch_device=state.positions.device,
                           n=4, k=SimpleNamespace(real=getattr(wp, precision)),
                           outputs=dict(gradient=wp.from_torch(gradient), pressure_gravity=wp.from_torch(known),
                                        viscosity=wp.from_torch(viscous)))
    primary = physical([.3, .4, .22, .15])
    secondary = physical([.12, .13, .8, .15])
    rho0 = 1.2
    active = state.kinds == 0
    load = PlateLoad(wall, dimensions=2, projected=True)
    load.update_projected(state, primary, secondary, rho0)
    for second in (secondary, None):
        load.update_projected(state, primary, second, rho0)
        pressure = primary if second is None else primary + second
        acceleration = known - gradient * (rho0 * pressure / state.densities.square())[:, None]
        assert checked[-1] is load.output
        pressure_force = -(state.masses[active, None] * acceleration[active]).sum(0)
        viscous_force = -(state.masses[active, None] * viscous[active]).sum(0)
        load.update_projected(state, primary, second, rho0)
        torch.testing.assert_close(load.values, torch.stack((pressure_force, viscous_force,
            pressure_force + viscous_force), dim=1), rtol=budget, atol=budget)


@pytest.mark.parametrize('kernel_name', ['w2', 'w4', 'w6', 'cubic'])
@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_projection_mass_normalization_uses_selected_kernel(device, kernel_name):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    import math
    import warp as wp
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels
    from warpSPHBoundaries.kernels import KERNELS, peval

    dtype = get_torch_precision()
    precision = str(dtype).removeprefix('torch.')
    budget = 1e-5 if dtype == torch.float32 else 1e-10
    dx, support = .03125, .125
    def view(value):
        return wp.from_torch(torch.tensor(value, dtype=dtype, device=device))
    k = _kernels(precision, True, kernel_name=kernel_name, lattice_support=support/dx)

    # Independent square-lattice sum in unit support.
    def weight(x, y):
        radius = math.hypot(x*dx, y*dx)/support
        for lo, hi, coefficients in KERNELS[kernel_name].pieces:
            if lo <= radius < hi:
                return float(peval(coefficients, radius))*dx**2/(math.pi*support**2)
        return 0.
    factor = 1. / sum(weight(x, y) for x in range(-3, 4) for y in range(-3, 4))
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))) if device.startswith('cuda') else wp.ScopedDevice('cpu'):
        mass = view([1.])
        wp.launch(k.lattice_value, 1, [mass], device=device)
        torch.testing.assert_close(wp.to_torch(mass), torch.full((1,), factor, dtype=dtype, device=device),
                                   atol=budget, rtol=budget)



def test_periodic_channel_keeps_the_iisph_relaxation_setting():
    from warpSPH.configurations.moduleConfigurations.iisph import IISPHConfig
    from warpSPH.runner.runner import prepareContext

    case = periodicChannelCase
    spec = CaseSpec(params=case.params | {'shifting': False, 'wallViscosityClosure': 'noslipMoment'})
    spec = spec.merged(**case.defaults).merged(scheme='iisph', nx=16, device='cpu')
    assert prepareContext(case, spec).schemeConfig.iisph.relaxationFactor == IISPHConfig().relaxationFactor
    custom = spec.merged(schemeOverrides={'iisph': {'relaxationFactor': .41}})
    assert prepareContext(case, custom).schemeConfig.iisph.relaxationFactor == .41
