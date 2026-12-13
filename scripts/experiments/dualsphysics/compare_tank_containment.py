"""Compare particle-centre clearance in the physically rolling 4 mm SPHERIC tank."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def crossing_summary(times, clearance, outside, support):
    def first(mask):
        indices = np.flatnonzero(mask)
        return float(times[indices[0]]) if len(indices) else None

    if not np.all(np.diff(times) > 0) or not np.all(np.isfinite(clearance)):
        raise ValueError('Expected increasing sample times and finite tank clearances')
    if not np.array_equal(outside > 0, clearance < 0):
        raise ValueError('Outside counts disagree with the signed minimum clearance')
    i = int(clearance.argmin())
    return dict(samples=len(times), first_outside_s=first(clearance < 0),
                first_beyond_support_s=first(clearance < -support),
                deepest_m=float(max(0., -clearance[i])), deepest_time_s=float(times[i]),
                max_outside=int(outside.max()), last_outside=int(outside[-1]))


def warp_run(path, native_times):
    info = json.loads((path / 'summary.json').read_text())
    if (info['scheme'] != 'DualSPHysics' or info['drive'] != 'physical' or info['diverged']
            or info['stop_reason'] or info['end_time_s'] < 7.2):
        raise ValueError(f'{path} is not a completed moving-tank trajectory')
    history = json.loads((path / 'trajectory.json').read_text())
    times, gaps, outside, angles = np.array([
        (row['time_s'], row['min_clearance_m'], row['outside_count'], row['theta_rad'])
        for row in history]).T
    if len(history) != info['frames'] or times[0] != 0 or times[-1] != info['end_time_s']:
        raise ValueError(f'{path} has an incomplete sample history')
    # Stock samples about every 20 ms. Check how much could be missed at that cadence.
    right = np.searchsorted(times, native_times).clip(1, len(times) - 1)
    index = np.where(abs(times[right-1] - native_times) < abs(times[right] - native_times),
                     right-1, right)
    summary = crossing_summary(times, gaps, outside, info['support_m'])
    summary.update(steps=info['steps'], end_time_s=info['end_time_s'],
                   deepest_on_native_grid_m=float(max(0., -gaps[index].min())),
                   max_native_time_offset_s=float(abs(times[index] - native_times).max()))
    if 'tracked_gap_m' in history[-1]:
        if any(row['tracked_native_id'] != 7312 for row in history):
            raise ValueError('Expected the original escaping particle, native ID 7312')
        particle_gaps = np.array([row['tracked_gap_m'] for row in history])
        summary['particle_7312_final_clearance_m'] = float(particle_gaps[-1])
        summary['particle_7312_min_clearance_m'] = float(particle_gaps.min())
        summary['deepest_native_id'] = history[int(gaps.argmin())]['worst_native_id']
        indices = np.flatnonzero(gaps < 0)
        summary['first_outside_native_id'] = history[int(indices[0])]['worst_native_id'] if len(indices) else None
    return info, times, angles, summary


def compare(native_csv, old, new):
    with native_csv.open() as stream:
        rows = list(csv.DictReader(stream))
    times, gaps, outside = np.array([
        (float(r['time_s']), float(r['min_clearance_m']), int(r['outside_faceted_tank'])) for r in rows]).T
    report = {}
    for precision, archived in [('fp32', 'DualSPHysics-physical'), ('fp64', 'DualSPHysics-physical-fp64')]:
        before, bt, ba, report['before_' + precision] = warp_run(old / archived, times)
        path = new / ('rolling-' + precision)
        after, at, aa, result = warp_run(path, times)
        for field in ('fluid_count', 'wall_count', 'support_m', 'initial_sha256', 'dt_s'):
            if before[field] != after[field]:
                raise ValueError(f'{precision} release mismatch in {field}')
        result['max_roll_difference_rad'] = float(abs(aa - np.interp(at, bt, ba)).max())
        result['max_roll_rad'] = float(abs(aa).max())
        with np.load(path / 'endpoint.npz') as endpoint:
            ids = endpoint['native_id']
            release = np.loadtxt(path / 'release_0000.csv', delimiter=';', skiprows=4, usecols=(3, 8))
            initial_ids = release[release[:, 1] == 3, 0].astype(int)
            if len(ids) != after['fluid_count'] or not np.array_equal(np.sort(ids), np.sort(initial_ids)):
                raise ValueError(f'{precision} endpoint particle IDs are incomplete')
            # Independently recover the final clearance from all centres in tank coordinates.
            x, z = endpoint['x'], endpoint['z']
            distances = np.minimum.reduce((.45 - np.abs(x), z, .508 - z))
            result['end_min_clearance_m'] = float(distances.min())
            result['end_outside_ids'] = ids[distances < 0].tolist()
            if (int((distances < 0).sum()) != result['last_outside']
                    or distances[ids == 7312].item() != result['particle_7312_final_clearance_m']):
                raise ValueError(f'{precision} endpoint and final sampled clearance disagree')
        report['after_' + precision] = result
    report['native'] = crossing_summary(times, gaps, outside, after['support_m'])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_clearance', type=Path)
    parser.add_argument('archived_runs', type=Path)
    parser.add_argument('repaired_runs', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.native_clearance, args.archived_runs, args.repaired_runs),
                     indent=2, allow_nan=False))
