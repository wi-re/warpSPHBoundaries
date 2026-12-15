"""Compare dam-break fluid velocities at the same accepted times and particle IDs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_rotating_velocities import paired_fluid_velocities
from warpSPHCases.dualsphysics import save_csv
from run_dambreak import GEOMETRIES


def wall_crossings(position, case):
    width, height = GEOMETRIES[case][:2]
    x, z = position.T
    signed = [-x, x-width, -z]
    if case == 'martin-moyce':
        signed.append(z-height)
    return np.maximum(np.maximum.reduce(signed), 0.), np.argmax(signed, axis=0)


def containment(position, ids, prefix, case):
    depth, _ = wall_crossings(position, case)
    index = np.argmax(depth)
    return {f'{prefix}_outside': int(np.count_nonzero(depth > 0)),
            f'{prefix}_deepest_crossing_m': max(0., depth[index]),
            f'{prefix}_deepest_native_id': int(ids[index]) if depth[index] > 0 else None}


def paired_frames(native, warp):
    with (native / 'physical-history.csv').open() as stream:
        native_times = {int(row['part']): float(row['time_s']) for row in csv.DictReader(stream)}
    if (warp / 'samples.csv').is_file():
        with (warp / 'samples.csv').open() as stream:
            warp_times = {int(row['part']): float(row['time_s']) for row in csv.DictReader(stream)}
    else:
        with (warp / 'samples.jsonl').open() as stream:
            warp_times = {part: json.loads(line)['time_s'] for part, line in enumerate(stream)}
    release_ids = {}
    for path in sorted((warp / 'velocity-snapshots').glob('*.npz')):
        part = int(path.stem)
        if part not in warp_times:
            continue  # The trajectory writer flushes its latest samples periodically.
        time = native_times[part]
        np.testing.assert_allclose(warp_times[part], time, rtol=0, atol=1e-12)
        reference = np.loadtxt(native / f'snapshots/fluid_{part:04d}.csv', delimiter=';',
                               skiprows=4, usecols=(0, 2, 3, 4, 6))
        native_ids = reference[:, 2].astype(np.int64)
        with np.load(path) as frame:
            uid, position, velocity = (frame[key] for key in ('warp_uid', 'position', 'velocity'))
        if part == 0:
            # Establish identities independently of VTK export order or solver storage order.
            distance, nearest = cKDTree(reference[:, :2]).query(position)
            if len(uid) != len(native_ids) or len(np.unique(nearest)) != len(uid):
                raise ValueError('Release coordinates do not pair one-to-one')
            # PartVTK prints positions to single precision even for an FP64 warpSPH run.
            np.testing.assert_allclose(distance, 0, rtol=0, atol=5e-7)
            release_ids = dict(zip(uid, native_ids[nearest], strict=True))
        mapped = np.array([release_ids[key] for key in uid])
        yield part, time, mapped, position, velocity, native_ids, reference[:, :2], reference[:, 3:5]


def compare(native, warp, output, case=None):
    rows = []
    for part, time, mapped, position, velocity, native_ids, native_position, native_velocity in paired_frames(native, warp):
        velocity, native_velocity = paired_fluid_velocities(mapped, velocity, native_ids, native_velocity)
        difference = velocity-native_velocity
        if not np.isfinite(difference).all():
            raise ValueError(f'Nonfinite fluid velocity at {warp}, part {part}')
        square = np.sum(difference**2, axis=1)
        rows.append(dict(part=part, time_s=time, paired_fluid=len(square), warp_fluid=len(mapped),
                         native_fluid=len(native_ids), velocity_vector_rms_m_s=np.sqrt(square.mean()),
                         native_speed_rms_m_s=np.sqrt(np.sum(native_velocity**2, axis=1).mean()),
                         warp_speed_rms_m_s=np.sqrt(np.sum(velocity**2, axis=1).mean()),
                         p95_velocity_difference_m_s=np.sqrt(np.quantile(square, .95))))
        if case:
            rows[-1].update(containment(position, mapped, 'warp', case),
                            **containment(native_position, native_ids, 'native', case))
    if len(rows) < 2:
        raise ValueError(f'No post-release paired velocity snapshot in {warp}')
    save_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'warp', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--case', choices=('marrone', 'martin-moyce'),
                        help='Also identify the deepest centre crossing the physical tank walls')
    args = parser.parse_args()
    compare(args.native, args.warp, args.output, args.case)
