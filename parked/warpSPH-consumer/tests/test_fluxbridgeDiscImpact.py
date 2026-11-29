"""Registered fixed-disc impact runs through the normal case configuration."""
import json

import pytest
import torch

from warpSPH.cases.freeSurface.impact import impactCase
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.runner import caseMain
from warpSPH.runner.caseSpec import CaseSpec
from warpSPH.runner.runner import prepareContext


def input_config(device='cpu'):
    return dict(device=device, scheme='deltaSPH', kernel='Wendland2', nx=128, L=2.,
                periodic=False, execution='eager', nSteps=8, adaptiveDt=False,
                plot=False, store=False, progress=False, show=False, quiet=True,
                params=dict(fixedDiscRadius=.25, soundSpeed=10., targetDt=.0005,
                            bodies=[dict(shape='circle', size=.125, offset=[-.390625, 0.],
                                         velocity=[1., 0.])]))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('kernel', ['Wendland2', 'Wendland4', 'Wendland6', 'CubicSpline'])
@pytest.mark.parametrize('morris', [False, True], ids=['mirror', 'morris'])
def test_registered_fixed_disc_impact(device, kernel, morris, tmp_path):
    if device == 'cuda:0' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    config = input_config(device)
    config['kernel'] = kernel
    if morris:
        config['params'].update(inviscid=False, nu=.001)
        config['schemeOverrides'] = {'diffusionParams': {'viscousTerm': 'morris1997'}}
    path = tmp_path / 'impact.json'
    path.write_text(json.dumps(config))
    result = caseMain(impactCase, ['--config', str(path)])
    assert result.nSteps == 8 and not result.diverged

    scheme = result.ctx.schemeConfig
    wall = scheme._fluxbridgeWall
    state = result.state.state
    wall.check()
    assert wall.config.kernel.name == kernel
    assert wall.bodies.bodies[0] is scheme.fluxbridgeBodies[0] and wall.bodies.bodies[0].kind == 'discs'
    assert wall.n == 193
    assert wall.free_slip and wall.closure == 'mirror' and wall.morris == morris
    assert bool((state.kinds == 0).all())
    assert bool((torch.linalg.vector_norm(state.positions, dim=1) > .25).all())
    if morris:
        assert scheme.diffusionParams.viscousTerm == ViscosityTerm.morris1997
        assert scheme.diffusionParams.viscidNu == .001
    else:
        assert scheme.diffusionParams.inviscid
    wall.update(state)
    acceleration = wall.viscosity(state, False)
    assert bool(torch.isfinite(acceleration).all())
    assert float(acceleration.abs().max()) > 0.


@pytest.mark.parametrize('change,message', [
    ({'periodic': True}, 'nonperiodic'),
    ({'execution': 'graph'}, 'eager stepping'),
    ({'scheme': 'iisph'}, 'requires deltaSPH'),
    ({'params': {'fixedDiscRadius': .001}}, 'radius/support'),
    ({'params': {'inviscid': False, 'nu': 0.}}, 'positive finite nu'),
])
def test_registered_fixed_disc_rejects_unsupported_configuration(change, message):
    raw = input_config()
    raw['params'] = dict(impactCase.params, **raw['params'])
    spec = CaseSpec.fromDict(raw).merged(**change)
    with pytest.raises((ValueError, NotImplementedError), match=message):
        prepareContext(impactCase, spec)


def test_fixed_disc_preserves_the_default_physical_viscosity():
    raw = input_config()
    raw['params'] = dict(impactCase.params, fixedDiscRadius=.25, inviscid=False, nu=.001)
    ctx = prepareContext(impactCase, CaseSpec.fromDict(raw))
    assert ctx.schemeConfig.diffusionParams.viscousTerm == ViscosityTerm.monaghanGingold


def test_impact_without_disc_keeps_ordinary_configuration():
    raw = input_config()
    raw['params'] = dict(impactCase.params)
    raw['kernel'] = 'Wendland4'
    raw['periodic'] = True
    ctx = prepareContext(impactCase, CaseSpec.fromDict(raw))
    assert not hasattr(ctx.schemeConfig, 'fluxbridgeBodies')
