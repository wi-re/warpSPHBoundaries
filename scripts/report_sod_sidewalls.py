"""Trace gas centres observed outside the Sod obstacle channel in saved states."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from report_crk_sod_cylinder import SHOCK_SPEED, geometry
from report_reflected_sod_cylinder import cylinder_input, gap_fields
from report_sod_cylinder_impact import polygon_outline, read_states


FACE_NAMES = ('left', 'right', 'bottom', 'top')
PEER_FIELDS = ('pressure', 'density', 'internal_energy', 'vx', 'outward_velocity')


def particle_history(states, faces, index, face, peers, dx):
    """Use the first observed exit face throughout the particle's history."""
    axis = face // 2
    outward = 2 * (face % 2) - 1
    for state, gaps in zip(states, faces, strict=True):
        x, y = state['x'][index]
        vx, vy = state['v'][index]
        row = dict(t=state['time'], x=x, y=y, vx=vx, vy=vy, face_gap_dx=gaps[face, index] / dx,
                   box_gap_dx=gaps[:, index].min() / dx,
                   outward_velocity=outward * state['v'][index, axis],
                   pressure=state['p'][index], density=state['rho'][index],
                   internal_energy=state['u'][index], support_dx=state['support'][index] / dx,
                   mass=state['mass'][index])
        fields = (state['p'], state['rho'], state['u'], state['v'][:, 0], outward * state['v'][:, axis])
        for name, field in zip(PEER_FIELDS, fields, strict=True):
            row['peer_' + name] = float(np.median(field[peers])) if peers.size else None
        yield row


def analyze(folder, output):
    config, accepted = cylinder_input(folder, include_polygons=True, include_sampled_circle=True)
    spec = config['spec']
    params = spec['params']
    length, dx, diaphragm, centre, radius, _ = geometry(spec)
    shape = params.get('obstacleShape', 'circle')
    nose = polygon_outline(spec)[:, 0].min() if shape == 'polygon' else centre - radius
    states, initial = read_states(folder, config, accepted, None)
    pos = initial[0].astype(np.float64)
    path, = folder.glob('*/trajectory.h5')
    with h5py.File(path) as archive:
        if 'frameUIDs' not in archive and spec['particleOrder'] != 'input':
            raise ValueError(f'{path} lacks the frame roster needed for this export')
        uid = archive['combinedUIDs'][archive['combinedKinds'][:] == 0]
    if len(set(uid)) != len(uid):
        raise ValueError(f'{path} has duplicate gas UIDs')

    faces = [gap_fields(state['x'], length, centre, radius)[1] for state in states]
    outside = np.stack([gaps.min(axis=0) < 0 for gaps in faces])
    if not np.array_equal(outside.sum(axis=1), [state['box_count'] for state in states]):
        raise ValueError(f'{path} has box counts inconsistent with accepted.csv')
    crossed = outside.any(axis=0)
    _, initial_faces = gap_fields(pos, length, centre, radius)
    if (initial_faces < 0).any() or accepted[0]['outsideBox']:
        raise ValueError(f'{path} starts with gas outside the box')
    first_accepted = next((i for i, row in enumerate(accepted) if row['outsideBox']), None)
    first_obstacle = next((row['t'] for row in accepted
                           if row['inObstacle' if shape == 'polygon' else 'inCylinder']), None)
    witnesses = []
    upstream = pos[:, 0] < diaphragm
    with output.open('w', newline='') as stream:
        writer = None
        for index in np.flatnonzero(crossed):
            outside_frames = np.flatnonzero(outside[:, index])
            first, last = outside_frames[[0, -1]]
            face = int(np.argmin(faces[first][:, index]))
            # Follow the nearest initially inward rows on the same normal
            # line and side of the jump. Take peers that stay inside in saved states.
            tangent_axis = 1 - face // 2
            candidates = np.flatnonzero((abs(pos[:, tangent_axis] - pos[index, tangent_axis]) < dx / 4)
                                        & (initial_faces[face] > initial_faces[face, index])
                                        & (upstream == upstream[index]) & ~crossed)
            distance2 = np.sum((pos[candidates] - pos[index])**2, axis=1)
            peers = candidates[np.argsort(distance2, kind='stable')[:3]]
            history = list(particle_history(states, faces, index, face, peers, dx))
            data = dict(uid=int(uid[index]), face=FACE_NAMES[face], x0=pos[index, 0], y0=pos[index, 1],
                        x0_from_jump_dx=(pos[index, 0] - diaphragm) / dx,
                        initial_gap_dx=initial_faces[face, index] / dx,
                        peer_uids=' '.join(str(uid[peer]) for peer in peers),
                        farthest_initial_peer_dx=float(np.linalg.norm(pos[peers[-1]] - pos[index]) / dx)
                        if peers.size else None)
            witnesses.append(dict(**data, outside_frames=len(outside_frames),
                                  prior_saved=history[first - 1] if first else None,
                                  first_saved=history[first],
                                  deepest_saved=min(history, key=lambda row: row['box_gap_dx']),
                                  next_inside=next((row for row in history[first+1:] if row['box_gap_dx'] >= 0), None),
                                  last_outside=history[last], final_saved=history[-1]))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=[*data, *history[0]])
                writer.writeheader()
            writer.writerows(dict(**data, **row) for row in history)

    outside_mass = np.array([state['mass'][mask].sum() / state['mass'].sum()
                             for state, mask in zip(states, outside, strict=True)])
    return dict(source=str(folder), scheme=spec['scheme'], wall=params['wallRepresentation'],
                shape=shape, spacing=dx, planar_nose_arrival=(nose - diaphragm) / SHOCK_SPEED,
                first_obstacle_accepted=first_obstacle,
                previous_accepted=accepted[first_accepted - 1]['t'] if first_accepted is not None else None,
                first_accepted=accepted[first_accepted]['t'] if first_accepted is not None else None,
                peak_accepted_count=int(max(row['outsideBox'] for row in accepted)),
                final_accepted_count=int(accepted[-1]['outsideBox']),
                frames=len(states), peak_saved_count=int(outside.sum(axis=1).max()),
                peak_saved_mass_fraction=float(outside_mass.max()), final_saved_mass_fraction=outside_mass[-1],
                histories=str(output) if witnesses else None, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [analyze(run, args.output / f'{index:02d}-{run.name}.csv')
               for index, run in enumerate(args.runs, 1)]
    (args.output / 'sidewalls.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
