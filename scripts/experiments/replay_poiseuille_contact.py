"""Replay a naturally occurring channel contact from two one-step DualSPHysics runs."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from compare_dualsphysics_poiseuille import dual_options, dual_particles


def _frames(directory):
    with (directory / 'RunPARTs.csv').open() as stream:
        parts = [(int(row['Part']), float(row['TimeStep [s]']), int(row['Steps']))
                 for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]
    if len(parts) != 2 or parts[1][2] != 1 or parts[1][1] <= parts[0][1]:
        raise ValueError(f'Expected a restart frame and one accepted step in {directory}')
    frames = []
    for part, time, _ in parts:
        rows = sorted(dual_particles(directory / 'data' / f'PartCsv_{part:04d}.csv'), key=lambda p: int(p['Idp']))
        frames.append((time, np.array([[float(row[key]) for key in
                         ('Idp', 'Type', 'Pos.x', 'Pos.z', 'Vel.x', 'Vel.z', 'Rho')] for row in rows])))
    return frames


def replay_contact(case, spec, dual_off, dual_on, output):
    from warpSPH.runner import run

    off, on = dual_options(dual_off), dual_options(dual_on)
    np.testing.assert_equal([off['No Penetration'], on['No Penetration']], ['False', 'True'])
    for key in ('Boundary', 'SlipMode', 'Kernel', 'StepAlgorithm', 'Gravity', 'Viscosity', 'Visco',
                'DensityDiffusion', 'DensityDiffusionValue', 'Shifting', 'FixedDt', 'Gamma', 'Cs0',
                'KernelSize', 'MassFluid', 'MassBound'):
        np.testing.assert_equal(off[key], on[key], err_msg=key)
    np.testing.assert_equal(off['Kernel'], {'Wendland2': '"Wendland"', 'CubicSpline': '"CubicSpline"'}[spec.kernel])
    np.testing.assert_equal(off['Shifting'], '"Full"' if spec.params['shifting'] else '"None"')
    (t0, start), (t1, end_off) = _frames(dual_off)
    (s0, other_start), (s1, end_on) = _frames(dual_on)
    np.testing.assert_array_equal([s0, s1], [t0, t1])
    np.testing.assert_array_equal(start, other_start)
    for frame in (end_off, end_on):
        np.testing.assert_array_equal(start[:, :2], frame[:, :2])
    fluid = start[:, 1] == 3
    sites = start[fluid]
    dt = t1 - t0
    period, gap = spec.params['W'], spec.L

    def restore(ctx, system):
        case.initialConditions(ctx, system)
        ctx.config.dt = dt
        state = system.state
        for kind, samples in [(0, sites), (1, start[~fluid])]:
            rows = torch.where(state.kinds == kind)[0]
            if len(rows) != len(samples):
                raise ValueError('The replay and case have different particle counts')
            positions = samples[:, 2:4] - [period / 2, gap / 2]
            if kind == 1:
                # Preserve wall ownership and ghost maps from the case builder.
                def order(points):
                    cells = np.rint((points + [period / 2, gap / 2]) / ctx.config.dx - .5)
                    return np.lexsort((cells[:, 1], cells[:, 0]))
                original = state.positions[rows].cpu().numpy()
                rows = rows[order(original)]
                by_site = order(positions)
                np.testing.assert_allclose(original[order(original)], positions[by_site], atol=2e-7, rtol=0)
                samples = samples[by_site]
            else:
                state.positions[rows] = state.positions.new_tensor(positions)
            state.velocities[rows] = state.velocities.new_tensor(samples[:, 4:6])
            state.densities[rows] = state.densities.new_tensor(samples[:, 6])

    # Both production steps start from the same exported state.
    replay = replace(case, initialConditions=restore, diagnostics=None, acceptedStep=None)
    outputs = []
    for policy in ('off', 'finalize'):
        single = spec.merged(nSteps=1, dt=dt, plot=False, video=False,
                             schemeOverrides={**spec.schemeOverrides, 'mdbcNoPenShiftMode': policy})
        result = run(replay, single)
        if result.diverged or result.nSteps != 1:
            raise RuntimeError(f'Incomplete {policy} replay')
        state = result.state.state
        outputs.append(state.velocities[state.kinds == 0].detach().cpu().numpy())
    warp_delta = outputs[1] - outputs[0]
    dual_delta = end_on[fluid, 4:6] - end_off[fluid, 4:6]
    affected = (dual_delta != 0).any(axis=1) | (warp_delta != 0).any(axis=1)
    if not np.any(dual_delta):
        raise ValueError('The reference step did not exercise no-penetration')
    with (Path(output) / 'contact.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'z_m', 'initial_vz_m_s', 'dual_off_vz_m_s', 'dual_on_vz_m_s',
                         'warp_off_vz_m_s', 'warp_on_vz_m_s', 'dual_delta_vx_m_s', 'dual_delta_vz_m_s',
                         'warp_delta_vx_m_s', 'warp_delta_vz_m_s'))
        for i in np.flatnonzero(affected):
            writer.writerow((int(sites[i, 0]), sites[i, 3], sites[i, 5],
                             end_off[fluid, 5][i], end_on[fluid, 5][i],
                             outputs[0][i, 1], outputs[1][i, 1], *dual_delta[i], *warp_delta[i]))
