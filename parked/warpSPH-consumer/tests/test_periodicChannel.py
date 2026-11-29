"""Registered periodicChannel walls, forcing and physical plate reaction."""
import numpy as np
import pytest
import torch

pytest.importorskip('warpSPHBoundaries')

from warpSPH.cases import importAll  # noqa: E402
from warpSPH.runner import getCase, run  # noqa: E402
from warpSPH.runner.caseSpec import CaseSpec  # noqa: E402

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')


def channel(params=None, nSteps=3, nx=32, **options):
    importAll()
    case = getCase('periodicChannel')
    spec = CaseSpec(caseName='ch', scheme='deltaSPH', params={**case.params, **(params or {})}).merged(**case.defaults).merged(
        nx=nx, nSteps=nSteps, plot=False, store=False, progress=False, video=False, show=False, quiet=True, **options)
    return run(case, spec)


@requires_cuda
def test_the_plates_span_the_periodic_box_at_every_image():
    """The two physical plate rows are invariant under a one-period translation."""
    from warpSPH.modules.analyticBoundary import updateWall
    r = channel()
    st, ctx = r.state.state, r.ctx
    sc, cfg, adj = ctx.schemeConfig, ctx.config, r.state.adjacency
    wall = updateWall(st, cfg, sc)
    assert wall.bodies.bodies[0] is sc.fluxbridgeBodies[0]
    assert wall.bodies.bodies[0].geometry.periodic_seams is not None
    lam0 = wall.density(1.).clone()
    grad0 = wall.gradient(1.).clone()
    assert float(lam0.max()) > 0.3
    st.positions = st.positions + st.positions.new_tensor([ctx.spec.L, 0.])
    wall = updateWall(st, cfg, sc)
    wall.check()
    assert float((wall.density(1.) - lam0).abs().max()) < 1e-5 * float(lam0.abs().max())
    assert float((wall.gradient(1.) - grad0).abs().max()) < 1e-4 * float(grad0.abs().max())


def test_channel_rejects_retired_wall_selector():
    with pytest.raises(ValueError, match='wallRepresentation=fluxbridge'):
        channel({'wallRepresentation': 'analytic'}, nSteps=1, device='cpu')


def test_fixed_channel_rejects_unknown_viscosity():
    with pytest.raises(ValueError, match='alpha and Morris'):
        channel({'fluidViscosity': 'unknown'}, nSteps=1, device='cpu')


@requires_cuda
def test_a_body_force_accelerates_a_periodic_fluid_uniformly():
    f = 0.2
    r = channel({'shearWave': True, 'fShear': f, 'u0': 0.0}, nSteps=200, nx=24)
    st = r.state.state
    fl = st.kinds == 0
    t = float(r.state.t)
    assert float(st.velocities[fl, 0].mean()) == pytest.approx(f * t, rel=0.02)
    assert float(st.velocities[fl, 1].abs().max()) < 0.05 * f * t


@requires_cuda
def test_the_body_force_enters_the_wall_pressure_condition_only_when_asked():
    """`bodyForceAtWall`: the hydrostatic offset A of the wall carries `rho0 (g + f)`; off, the wall sees gravity only (zero here). Linear in f."""
    from warpSPH.modules.analyticBoundary import resolveWall
    out = {}
    for key, params in (('none', {'f': 0.0}), ('at wall', {'f': 0.05}), ('at wall x2', {'f': 0.10}), ('not at wall', {'f': 0.05, 'bodyForceAtWall': False})):
        r = channel(params)
        sc = r.ctx.schemeConfig
        state = r.state.state
        wall = resolveWall(state, r.ctx.config, sc, r.state.adjacency)
        pressure = torch.zeros_like(state.densities)
        out[key] = wall.pressure(pressure, torch.ones_like(pressure), state.densities).clone()
    assert float(out['none'].abs().max()) == 0.0
    assert float(out['not at wall'].abs().max()) == 0.0
    a1, a2 = out['at wall'], out['at wall x2']
    assert float(a1.abs().max()) > 0.0
    assert float((a2 - 2.0 * a1).abs().max()) < 1e-4 * float(a2.abs().max())


def test_the_channel_obeys_the_momentum_balance():
    """the body force on the fluid equals the load on the plates plus the rate of change of the fluid momentum (momentum-conserving wall terms, position-only shift): `F_plates / M + d(mean u) / dt = f`."""
    f = 0.05
    r = channel({'f': f, 'wallRepresentation': 'fluxbridge', 'shiftScheme': 'deltaSPH'},
                nSteps=2500, nx=32, execution='eager', cudaGraph=False)
    assert not r.diverged and r.nSteps == 2500
    rows = [row for row in r.trajectory if 'plateLoad' in row]
    assert len(rows) == r.nSteps
    t, u, F, M = (np.asarray([row[key] for row in rows])
                  for key in ('t', 'meanVelocity', 'plateLoad', 'fluidMass'))
    lo, hi = len(t) // 2, len(t) - 1
    dudt = (u[hi] - u[lo]) / (t[hi] - t[lo])
    assert (F[lo:hi] / M[lo:hi]).mean() + dudt == pytest.approx(f, rel=0.05)
    assert u[hi] > 0.0


@pytest.mark.parametrize('frozen', [False, True])
def test_plate_load_measures_the_last_rhs(monkeypatch, frozen):
    import importlib
    from warpSPH.cases.boundaries.periodicChannel import periodicChannelCase
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPH.schemes.weaklyCompressible.graphRoute import rhsIsGraphable

    rhs = importlib.import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    book = rhs.bookWallLoads
    viscosity = FluxBridgeWall.viscosity
    configure = periodicChannelCase.configureScheme
    calls, snapshots, reused = [], [], []

    def configure_diffusion(ctx):
        configure(ctx)
        ctx.schemeConfig.freezeDiffusionAcrossStages = frozen

    def observe_viscosity(wall, state, *args, **kwargs):
        calls.append(state.velocities.clone())
        return viscosity(wall, state, *args, **kwargs)

    def observe_book(wall, accVP, state, config, scheme, adjacency, provider, *, wallViscosityParts):
        before = len(calls)
        book(wall, accVP, state, config, scheme, adjacency, provider, wallViscosityParts=wallViscosityParts)
        reused.append(len(calls) == before)
        torch.testing.assert_close(calls[-1], state.velocities, atol=0., rtol=0.)
        values = scheme._fluxbridgePlateLoad.values
        pressure, viscous = (-(state.masses * wall.output_views[name][:, 0]).sum()
                             for name in ('pressure', 'viscosity'))
        expected = torch.stack((pressure, viscous, pressure + viscous))
        torch.testing.assert_close(values, expected, atol=1e-10, rtol=1e-5)
        snapshots.append(values.tolist())

    monkeypatch.setattr(FluxBridgeWall, 'viscosity', observe_viscosity)
    monkeypatch.setattr(rhs, 'bookWallLoads', observe_book)
    monkeypatch.setattr(periodicChannelCase, 'configureScheme', configure_diffusion)
    r = channel({'wallRepresentation': 'fluxbridge', 'shiftScheme': 'deltaSPH', 'shifting': False},
                nx=16, nSteps=1, execution='eager', cudaGraph=False)
    assert not r.diverged and r.nSteps == 1
    assert reused == [True, not frozen]
    assert len(calls) == 2
    assert snapshots[0][1] == 0. and snapshots[1][1] > 0.
    assert not rhsIsGraphable(r.ctx.schemeConfig, None)
    assert [r.trajectory[-1][key] for key in ('platePressureLoad', 'plateViscousLoad', 'plateLoad')] == snapshots[-1]


def test_plate_load_canonical_measurement_is_optional():
    r = channel({'wallRepresentation': 'fluxbridge', 'shiftScheme': 'deltaSPH',
                 'measurePlateLoad': False}, nx=16, nSteps=1, execution='eager', cudaGraph=False)
    assert not r.diverged and r.nSteps == 1
    assert 'plateLoad' not in r.trajectory[-1]
    assert not hasattr(r.ctx.schemeConfig, '_fluxbridgePlateLoad')


def test_plate_load_reduction_has_bounded_warmed_storage():
    from types import SimpleNamespace
    import warp as wp
    from warpSPH.modules.analyticBoundary._plate_load import PlateLoad

    wp.init()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    for dtype, real, budget in ((torch.float32, wp.float32, 1e-5), (torch.float64, wp.float64, 1e-10)):
        i = torch.arange(8193, device=device)
        masses = (1. + (i % 8).to(dtype) / 8.) / 8192
        kind = (i % 5 == 0).to(torch.int32)
        pressure = torch.empty((i.numel(), 2), dtype=dtype, device=device)
        viscous = torch.empty_like(pressure)
        pressure[:, 0], pressure[:, 1] = -.25 + (i % 7).to(dtype) / 64., 12.
        viscous[:, 0], viscous[:, 1] = -.5 - (i % 11).to(dtype) / 64., -34.
        pressure[kind != 0] = torch.nan
        viscous[kind != 0] = torch.nan
        wall = SimpleNamespace(n=i.numel(), dtype=dtype, device=wp.get_device(str(device)),
                               torch_device=device, k=SimpleNamespace(real=real),
                               outputs={'pressure': wp.from_torch(pressure), 'viscosity': wp.from_torch(viscous)})
        state = SimpleNamespace(positions=pressure, kinds=kind, masses=masses)
        plate = PlateLoad(wall)
        assert plate.partials.size <= 64 and plate.output.size == 3
        plate.update(state)
        mask = kind == 0
        for factor in (1., .75):
            state.masses.mul_(factor)
            plate.update(state)
            p = -(state.masses[mask] * pressure[mask, 0]).sum()
            v = -(state.masses[mask] * viscous[mask, 0]).sum()
            torch.testing.assert_close(plate.values, torch.stack((p, v, p + v)), atol=budget, rtol=budget)


@pytest.mark.parametrize('scheme', ['dfsph', 'dfsphPredictor', 'dfsphShift', 'iisph'])
def test_fixed_channel_projection_rejects_extra_shifting(scheme):
    params = {'wallViscosityClosure': 'noslipMoment', 'shifting': True}
    with pytest.raises(NotImplementedError, match='--no-shifting'):
        channel(params, scheme=scheme, nSteps=2, nx=16, device='cpu')
