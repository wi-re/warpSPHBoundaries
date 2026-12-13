"""Plot a native fluid particle and its two warpSPH replays in tank coordinates."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def native_track(directory, roll, particle):
    rows = []
    for path in sorted(directory.glob('track_[0-9]*.csv')):
        with path.open() as stream:
            next(stream)
            time, count = next(stream).split(';')[:2]
            if int(count) != 1:
                raise ValueError(f'Expected one selected particle in {path}')
            next(stream)
            names = next(stream).strip().split(';')
            fields = dict(zip(names, next(stream).strip().split(';'), strict=True))
            if int(fields['Idp']) != particle:
                raise ValueError(f'Unexpected particle ID in {path}')
            rows.append((float(time), float(fields['Pos.x [m]']), float(fields['Pos.z [m]'])))
    time, world_x, world_z = np.array(rows).T
    angle = np.deg2rad(np.interp(time, roll[:, 0], roll[:, 1]))
    x = np.cos(angle)*world_x + np.sin(angle)*world_z
    z = np.cos(angle)*world_z - np.sin(angle)*world_x
    return time, x, z, np.minimum.reduce([.45+x, .45-x, z, .508-z])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native_frames', type=Path)
    parser.add_argument('roll', type=Path)
    parser.add_argument('warp_runs', nargs='+', type=Path)
    args = parser.parse_args()
    tracks = {}
    ids = set()
    for path in args.warp_runs:
        rows = json.loads((path/'trajectory.json').read_text())
        ids.update(row['tracked_native_id'] for row in rows)
        scheme = json.loads((path/'summary.json').read_text())['scheme']
        tracks[f'warpSPH {scheme}'] = np.array([[row[k] for row in rows]
            for k in ('time_s', 'tracked_x_m', 'tracked_z_m', 'tracked_gap_m')])
    particle, = ids
    tracks['Native DualSPHysics'] = native_track(args.native_frames, np.loadtxt(args.roll), particle)
    fig, (plan, gap) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    plan.plot([-.45,.45,.45,-.45,-.45], [0,0,.508,.508,0], color='.6')
    gap.axhline(0, color='.6')
    for label, (time, x, z, clearance) in tracks.items():
        plan.plot(x, z, label=label, lw=1)
        gap.plot(time, clearance, label=label, lw=1)
    plan.set(aspect='equal', xlabel='Tank x (m)', ylabel='Tank z (m)')
    gap.set(xlabel='Time (s)', ylabel='Signed distance to nearest tank wall (m)')
    gap.legend()
    fig.suptitle(f'SPHERIC moving tank, fluid particle {particle}')
    fig.savefig(args.output, dpi=170)
