"""Rolling hydrostatic wall action and the registered sloshing sensor."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPH.cases.freeSurface.sloshingTank import (
    _applyRollGravity, _DEFAULT_ROLL_FILE, loadRollHistory, sloshingTankCase,
)
from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.runner import getCase, run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHCore import KernelFunctions
from warpSPHCore.type_config import get_torch_precision


def test_registered_fluxbridge_sloshing_roll_and_sensor():
    case = getCase('sloshingTank')
    assert case is sloshingTankCase
    dtype = get_torch_precision()
    spec = CaseSpec(scheme=case.scheme, params={**case.params, 'wallRepresentation': 'fluxbridge',
                                               'rollStartTime': .4}).merged(**case.defaults).merged(
        nx=96, nSteps=16, kernel='Wendland2', cudaGraph=False, execution='eager', device='cpu',
        precision=str(dtype).removeprefix('torch.'), plot=False, store=False, show=False, video=False, progress=False, quiet=True)
    result = run(case, spec)
    assert not result.diverged and len(result.trajectory) == 17
    state = result.state.state
    assert state.positions.dtype == dtype
    assert (state.kinds == 0).all()
    sensor = torch.tensor(case.params['sensorPos'], dtype=state.positions.dtype)
    r = torch.linalg.vector_norm(state.positions-sensor, dim=1)
    radius = case.params['probeRadius']
    w = torch.exp(-4*r[r < radius]**2/radius**2)
    assert len(w) >= 3
    physical_p = case.params['rho0Physical']*case.params['soundSpeed']**2/7 * (state.densities[r < radius]**7-1)
    expected = float((physical_p*w).sum()/w.sum())
    assert abs(expected) > .01
    final = result.trajectory[-1]
    assert final['sensorPressure'] == pytest.approx(expected, rel=1e-10 if dtype == torch.float64 else 1e-5)
    assert final['sensorPressureProbe'] == final['sensorPressure']
    assert final['rollAngleDeg'] > result.trajectory[0]['rollAngleDeg'] > 3.
