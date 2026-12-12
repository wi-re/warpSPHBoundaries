"""Advance stock dam-break force stages through the registered warpSPH time integrator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.schemes.builder import buildScheme
from warpSPHCore import KernelFunctions, get_torch_precision
from warpSPHIntegrators.schemes import get_scheme


def replay(directory, device):
    wp.init()
    with (directory/'dual.log').open() as stream:
        records = np.loadtxt((line.removeprefix('STEP_STATE,') for line in stream
                              if line.startswith('STEP_STATE,')), delimiter=',')
    stages = [rows[np.argsort(rows[:, 0])] for rows in (records[records[:, 1] == i] for i in range(3))]
    initial, middle, end = stages
    params = dict(line.strip().split('=', 1) for line in (directory/'run/Run.out').read_text().splitlines()
                  if '=' in line)
    count = int(params['CaseNfluid'].replace(',', ''))
    assert len(initial) == count and len(np.unique(initial[:, 0])) == count
    assert params['StepAlgorithm'] == '"Symplectic"' and params['Shifting'] == '"None"'
    assert np.isfinite(records).all()
    for rows in stages:
        np.testing.assert_array_equal(rows[:, 0], initial[:, 0])
        np.testing.assert_array_equal(rows[:, 2:4], np.broadcast_to(initial[0, 2:4], (count, 2)))
    dtype = get_torch_precision()

    def field(values):
        return torch.as_tensor(values, device=device, dtype=dtype)

    bundle = buildScheme('DualSPHysics')
    cfg = SimulationConfig(dim=2, device=torch.device(device), dtype=dtype, kernel=KernelFunctions.Wendland2,
                           integrationScheme=bundle.integrationMethod)
    sc = bundle.SimulationConfig()
    sc.mdbcNoPenShiftMode = 'off'
    sc.shiftProperties.active = False
    sc.fluid.restDensity = float(params['RhopZero'])
    sc.validate(cfg)
    kinds = torch.zeros(count, device=device, dtype=torch.int32)
    state = bundle.SimulationState(positions=field(initial[:, 4:6]), velocities=field(initial[:, 6:8]),
                                   densities=field(initial[:, 8]), kinds=kinds, materials=kinds,
                                   UIDs=torch.as_tensor(initial[:, 0], device=device, dtype=torch.int32),
                                   UIDcounter=int(initial[-1, 0])+1,
                                   supports=field(np.full(count, 2*float(params['KernelH'].split()[0]))),
                                   masses=field(np.full(count, float(params['MassFluid']))))
    system = bundle.SimulationSystem(state, t=field(initial[0, 2]))
    dt = field(initial[0, 3])
    snapshots = []
    forces = iter((initial, middle))

    def measured_force(stage, stage_dt, **kwargs):
        source = next(forces)
        current = stage.state
        snapshots.append(current)
        update = bundle.SimulationUpdate(dxdt=current.velocities, dvdt=field(source[:, 9:11]),
                                         drhodt=field(source[:, 11]))
        return update, None, current

    integrated = get_scheme(bundle.integrationMethod).function(
        system, dt, measured_force, config=cfg, schemeConfig=sc)
    snapshots.append(integrated.state.state)
    assert len(snapshots) == 3
    result = dict(particles=count, time_s=initial[0, 2], dt_s=initial[0, 3],
                  density_change_rms_kg_m3=float(np.sqrt(np.mean((end[:, 8]-initial[:, 8])**2))))
    for name, actual, ref in zip(('midpoint', 'accepted'), snapshots[1:], (middle, end), strict=True):
        errors = {}
        for key, tensor, columns in [('position_m', actual.positions, slice(4, 6)),
                                     ('velocity_m_s', actual.velocities, slice(6, 8)),
                                     ('density_kg_m3', actual.densities, 8)]:
            target = ref[:, columns]
            change = target - initial[:, columns]
            difference = tensor.cpu().numpy().astype(float) - target
            rms_change = float(np.sqrt(np.mean(change**2)))
            rms_error = float(np.sqrt(np.mean(difference**2)))
            assert rms_error < 0.005*rms_change, (name, key, rms_change, rms_error)
            errors[key] = dict(reference_change_rms=rms_change, rms=rms_error, maximum=float(np.max(abs(difference))))
        result[name] = errors
    explicit = initial[:, 8] + initial[0, 3]*middle[:, 11]
    delta = explicit-end[:, 8]
    idx = np.argmax(abs(delta))
    result['largest_explicit_discrepancy'] = dict(
        id=int(initial[idx, 0]), start_kg_m3=initial[idx, 8], midpoint_kg_m3=middle[idx, 8],
        midpoint_rate_kg_m3_s=middle[idx, 11], dual_kg_m3=end[idx, 8], explicit_kg_m3=explicit[idx],
        warp_kg_m3=float(integrated.state.state.densities[idx]))
    assert result['accepted']['density_kg_m3']['maximum'] < abs(delta[idx]) / 2
    (directory/f'integration-{device.replace(":", "-")}.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--device', default='cpu')
    opts = parser.parse_args()
    replay(opts.directory, opts.device)
