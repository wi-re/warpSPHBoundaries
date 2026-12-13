"""Score the fixed-step rolling-tank wall timing and kernel coefficient experiments."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_tc10_warp_wall_motion import outcome
from compare_tank_containment import crossing_summary
from warpSPHCases.reference import TC10Reference


def load(path):
    return json.loads(path.read_text())


def outside_duration(times, outside):
    if times[0] != 0 or times[-1] < 7.2 or np.diff(times).max() > .0021:
        raise ValueError('Expected all particle frames from release through 7.2 seconds')
    return float(np.trapezoid(outside, times))


def clearance_history_rms(times, gaps, comparison):
    # Evaluate the signed minimum clearance on the reference run's saved times.
    reference_times, reference_gaps = comparison
    shared = (reference_times >= times[0]) & (reference_times <= times[-1])
    residual = np.interp(reference_times[shared], times, gaps) - reference_gaps[shared]
    return float(np.sqrt(np.mean(residual**2)))


def native(path, comparison):
    report = load(path/'comparison.json')
    if not report['complete'] or report['initial_fluid'] != 5175:
        raise ValueError(f'Incomplete or unmatched DualSPHysics run at {path}')
    times, gaps, outside = np.loadtxt(path/'clearance.csv', delimiter=',', skiprows=1).T
    return dict(**crossing_summary(times, gaps, outside, .016),
                clearance_history_rms_vs_unmodified_dualsphysics_m=clearance_history_rms(times, gaps, comparison),
                outside_particle_seconds=outside_duration(times, outside),
                particle_count_at_end=report['final_fluid'],
                pressure_peaks_kpa=[item['lab_93mm']['filtered_peak_pa']/1000 for item in report['impacts']])


def warp(path, reference, comparison):
    info = load(path/'summary.json')
    if (info['drive'] != 'physical' or info['precision'] != 'float64' or info['scheme'] != 'DualSPHysics'
            or info['stop_reason'] or info['diverged'] or info['fluid_count'] != 5175):
        raise ValueError(f'Incomplete or unmatched warpSPH run at {path}')
    series = load(path/'trajectory.json')
    times, gaps, outside = np.array([[row[k] for row in series] for k in ('time_s', 'min_clearance_m', 'outside_count')])
    result = outcome(series, reference)
    result['pressure_peaks_kpa'] = result.pop('filtered_peaks_kpa')
    result['outside_particle_seconds'] = outside_duration(times, outside)
    result['clearance_history_rms_vs_unmodified_dualsphysics_m'] = clearance_history_rms(times, gaps, comparison)
    with np.load(path/'endpoint.npz') as data:
        result['particle_count_at_end'] = len(np.unique(data['native_id']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='append', nargs=2, metavar=('LABEL', 'ANALYSIS_DIR'), default=[])
    parser.add_argument('--warp', action='append', nargs=2, metavar=('LABEL', 'RUN_DIR'), default=[])
    parser.add_argument('--reference', type=Path, required=True, help='SPHERIC Test Case 10 gauge reference directory')
    parser.add_argument('--baseline-clearance', type=Path, required=True, help='Unmodified DualSPHysics fixed-step clearance.csv')
    args = parser.parse_args()
    comparison = np.loadtxt(args.baseline_clearance, delimiter=',', skiprows=1, usecols=(0, 1)).T
    reference = TC10Reference(args.reference)
    results = {name: native(Path(path), comparison) for name, path in args.native}
    results.update({name: warp(Path(path), reference, comparison) for name, path in args.warp})
    print(json.dumps(results, indent=2, allow_nan=False))
