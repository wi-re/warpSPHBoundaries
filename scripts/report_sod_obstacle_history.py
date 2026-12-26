"""Compare saved Sod polygon penetrations using the registered obstacle SDF."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from report_reflected_sod_cylinder import MATCH, cylinder_input, nearest_peers
from report_sod_cylinder_impact import read_states


def read_run(folder):
    from warpSPH.cases.compressibleWalls.sodCylinder import _geometry, sodCylinderCase
    from warpSPH.runner import CaseSpec, prepareContext

    config, accepted = cylinder_input(folder, include_polygons=True)
    spec = config['spec']
    if spec['scheme'] != 'CRKSPH' or spec['params']['obstacleShape'] != 'polygon':
        raise ValueError(f'Expected a CRKSPH polygon archive at {folder}')
    ctx = prepareContext(sodCylinderCase, CaseSpec.fromDict(spec).merged(device='cpu'))
    sdf = ctx.scratch['obstacleSDF']
    lower, upper, _, _ = _geometry(ctx)
    states, initial = read_states(folder, config, accepted, None)
    path, = folder.glob('*/trajectory.h5')
    with h5py.File(path) as archive:
        if 'frameUIDs' not in archive and spec['particleOrder'] != 'input':
            raise ValueError(f'{path} lacks the frame roster needed for this export')
        uid = archive['combinedUIDs'][archive['combinedKinds'][:] == 0]
    if len(set(uid)) != len(uid):
        raise ValueError(f'{path} has duplicate gas UIDs')

    for state in states:
        with torch.no_grad():
            state['gap'] = sdf(torch.as_tensor(state['x'], dtype=ctx.dtype)).numpy().astype(np.float64)
        state['gas_side'] = (state['gap'] >= 0) & ((state['x'] >= lower) & (state['x'] <= upper)).all(axis=1)
    gaps = np.stack([state['gap'] for state in states])
    if not np.array_equal((gaps < 0).sum(axis=1), [state['obstacle_count'] for state in states]):
        raise ValueError(f'{path}: recomputed crossing counts differ from accepted records')
    peak = np.abs(gaps.min(axis=1) - [state['obstacle_gap'] for state in states]).max()
    return config, accepted, states, initial, uid, gaps, float(peak)


def fields(state, row, dx):
    return dict(x=state['x'][row, 0], y=state['x'][row, 1], gap_dx=state['gap'][row] / dx,
                pressure=state['p'][row], density=state['rho'][row], internal_energy=state['u'][row],
                vx=state['v'][row, 0], vy=state['v'][row, 1], support_dx=state['support'][row] / dx)


def peer_fields(state, position, uid, excluded_row, dx):
    """Use nearest distinct nonpenetrating gas rows in current space."""
    eligible = state['gas_side'].copy()
    eligible[excluded_row] = False
    peer = nearest_peers(state['x'], position, eligible, 3 * dx, 5)
    if not len(peer):
        return {'peer_count': 0}
    return dict(peer_count=len(peer), peer_uid=' '.join(str(uid[row]) for row in peer),
                peer_farthest_dx=np.linalg.norm(state['x'][peer] - position, axis=1).max() / dx,
                **{f'peer_{name}': np.median(value) for name, value in fields(state, peer, dx).items()})


def trace(states, other, gaps, uid, dx, trial, writer):
    times = np.array([state['time'] for state in other])
    matched = [int(np.argmin(abs(times - state['time']))) for state in states]
    witnesses = []
    for row in np.flatnonzero((gaps < 0).any(axis=0)):
        crossing = np.flatnonzero(gaps[:, row] < 0)
        groups = np.split(crossing, np.flatnonzero(np.diff(crossing) > 1) + 1)
        history = []
        for frame, state in enumerate(states):
            control = other[matched[frame]]
            sample = dict(run=trial, uid=int(uid[row]), t=state['time'], other_t=control['time'],
                          **fields(state, row, dx))
            sample.update(peer_fields(state, state['x'][row], uid, row, dx))
            sample.update({'other_' + k: v for k, v in fields(control, row, dx).items()})
            sample.update({'other_' + k: v for k, v in
                           peer_fields(control, state['x'][row], uid, row, dx).items()})
            history.append(sample)
        writer.writerows(history)
        first = int(crossing[0])
        records = [history[k] for k in crossing]
        longest = max(groups, key=lambda group: states[group[-1]]['time'] - states[group[0]]['time'])
        witnesses.append(dict(uid=int(uid[row]), initial=history[0], prior=history[first-1] if first else None,
                              first=history[first], deepest=min(records, key=lambda sample: sample['gap_dx']),
                              lowest_pressure=min(records, key=lambda sample: sample['pressure']),
                              last=history[crossing[-1]], final=history[-1], negative_frames=len(crossing),
                              episode_lengths=[len(group) for group in groups],
                              longest_saved_duration=states[longest[-1]]['time'] - states[longest[0]]['time'],
                              reentry=[history[group[-1]+1] for group in groups if group[-1]+1 < len(history)]))
    return witnesses


def compare(baseline, experiment, output):
    runs = [read_run(path) for path in (baseline, experiment)]
    specs = [run[0]['spec'] for run in runs]
    if any(specs[0][key] != specs[1][key] for key in (*MATCH, 'params')) or any(
            runs[0][0][key] != runs[1][0][key] for key in ('integrator', 'solverConfig')):
        raise ValueError('The two archives have different physical settings')
    if not np.array_equal(runs[0][4], runs[1][4]) or not all(
            np.array_equal(a, b) for a, b in zip(runs[0][3], runs[1][3], strict=True)):
        raise ValueError('The two archives have different initial gas fields or UIDs')
    dx = specs[0]['L'] / specs[0]['nx']
    with (output / 'history.csv').open('w', newline='') as stream:
        row_names = tuple(fields(runs[0][2][0], 0, dx))
        peer_names = ('peer_count', 'peer_uid', 'peer_farthest_dx', *('peer_' + key for key in row_names))
        writer = csv.DictWriter(stream, fieldnames=['run', 'uid', 't', 'other_t', *row_names, *peer_names,
                                                   *('other_' + key for key in (*row_names, *peer_names))])
        writer.writeheader()
        summary = []
        for i, (path, trial) in enumerate(zip((baseline, experiment), ('baseline', 'matched'), strict=True)):
            _, accepted, states, _, uid, gaps, max_gap_difference = runs[i]
            outside = gaps < 0
            count = outside.sum(axis=1)
            other = runs[1-i][2]
            witnesses = trace(states, other, gaps, uid, dx, trial, writer)
            crossings = [row for row in accepted if row['inObstacle']]
            pressure = np.stack([state['p'] for state in states])
            summary.append(dict(run=trial, path=str(path), spacing=dx, saved_frames=len(states),
                                first_accepted=crossings[0]['t'] if crossings else None,
                                peak_accepted=max(row['inObstacle'] for row in accepted),
                                final_accepted=accepted[-1]['inObstacle'],
                                min_accepted_gap_dx=min(row['minObstacleGap'] for row in accepted) / dx,
                                peak_saved=int(count.max()), final_saved=int(count[-1]),
                                peak_saved_mass_fraction=max(float(state['mass'][mask].sum() / state['mass'].sum())
                                                             for state, mask in zip(states, outside, strict=True)),
                                min_saved_pressure=float(pressure.min()),
                                min_crossed_pressure=float(pressure[outside].min()) if outside.any() else None,
                                max_crossed_pressure=float(pressure[outside].max()) if outside.any() else None,
                                max_gap_difference=max_gap_difference, witnesses=witnesses))
    (output / 'history.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


def main():
    from warpSPHBootstrap import bootstrap

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    precision = json.loads((args.baseline / 'resolved.json').read_text())['spec']['precision']
    bootstrap(precision=precision, initWarp=False, setArchList=False)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    compare(args.baseline, args.experiment, args.output)


if __name__ == '__main__':
    main()
