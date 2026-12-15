"""Compare corresponding fluid velocities on the two fixed-step rotating-flow trajectories.

The warp driver imports the native release in ascending Idp order, with fluid
UIDs starting at zero. Match that identity map at release, then pair only on
physical timesteps. Native outputs straddle some requested save times by one
step. Report the nearest saved native time and its difference explicitly.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from warpSPHCases.dualsphysics import save_csv


def paired_fluid_velocities(warp_ids, warp_velocity, native_ids, native_velocity):
    """Pair water particles that both solvers retained, using their release IDs."""
    for ids in (warp_ids, native_ids):
        if len(np.unique(ids)) != len(ids):
            raise ValueError('Repeated particle identity in a saved frame')
    common, iw, ind = np.intersect1d(warp_ids, native_ids, assume_unique=True, return_indices=True)
    if len(common) == 0:
        raise ValueError('No retained fluid particle in common')
    return warp_velocity[iw], native_velocity[ind]


def compare(native, warp, output):
    dt = json.loads((native / 'spec.json').read_text())['dt_s']
    with (native / 'run/RunPARTs.csv').open() as stream:
        native_frames = [row for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]
    native_time = np.array([float(row['TimeStep [s]']) for row in native_frames])
    rows = []
    initial_native_ids = None
    for path in sorted(warp.glob('part-*.npz')):
        with np.load(path) as saved:
            time = float(saved['time'])
            fields = saved['fields']
        if not np.isfinite(fields).all():
            raise ValueError(f'Nonfinite particle field at {path}')
        index = int(np.argmin(np.abs(native_time - time)))
        offset = native_time[index] - time
        if abs(offset) > dt * 1.01:
            continue
        part = int(native_frames[index]['Part'])
        frame = np.loadtxt(native / 'run/data' / f'PartCsv_{part:04d}.csv', delimiter=';',
                           skiprows=1, usecols=(0, 2, 3, 4, 6, 8))
        fluid = frame[frame[:, -1] == 3]
        fluid = fluid[np.argsort(fluid[:, 2])]
        native_ids = fluid[:, 2].astype(np.int64)
        assert np.all(np.diff(native_ids) > 0)
        warp_fields = fields[np.argsort(fields[:, 5])]
        if index == 0 and time == 0:
            initial_native_ids = native_ids
            np.testing.assert_array_equal(warp_fields[:, 5], np.arange(len(native_ids)))
            np.testing.assert_array_equal(warp_fields[:, :4], fluid[:, [0, 1, 3, 4]])
        assert initial_native_ids is not None
        mapped = initial_native_ids[warp_fields[:, 5].astype(np.int64)]
        velocity, reference = paired_fluid_velocities(mapped, warp_fields[:, 2:4], native_ids, fluid[:, 3:5])
        difference = velocity - reference
        rows.append(dict(warp_time_s=time, native_time_s=native_time[index], offset_s=offset,
                         paired_fluid=len(difference), warp_fluid=len(warp_fields), native_fluid=len(fluid),
                         velocity_vector_rms_m_s=float(np.sqrt(np.sum(difference**2)/len(difference)))))
    if not rows or rows[-1]['warp_time_s'] == 0:
        raise ValueError(f'No post-release matched frames at {warp}')
    save_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'warp', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.native, args.warp, args.output)
