"""Compare flume elevations using a common 20 mm sampling half-width and native output times."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_warp_matched import read_json, stock_snapshots, weir
from compare_weir import triangular_profiles
from warpSPHCases.dualsphysics import save_csv


def compare(native, comparison, cantero_reference):
    spec = read_json(native / 'spec.json')
    if spec['case'] == 'triangular':
        laboratory = triangular_profiles(spec)
        plot_times = sorted(laboratory)
    elif spec['case'] == 'cantero':
        laboratory = {float(t): np.asarray(points)[:, :2]
                      for t, points in read_json(cantero_reference)['profiles'].items()}
        plot_times = [2., 8., 10.]
    else:
        raise ValueError(f"Expected a weir input, found {spec['case']}")
    _, native_profiles = weir(stock_snapshots(native), spec, laboratory)
    np.testing.assert_array_equal([p['target_s'] for p in native_profiles], sorted(laboratory))
    curves = {'DualSPHysics': native_profiles}
    for name, run in read_json(comparison / 'comparison.json').items():
        if 'run_status' in run:
            if run['run_status'] is not None and not run['run_status']['diverged']:
                np.testing.assert_array_equal([p['target_s'] for p in run['profiles']], sorted(laboratory))
            curves[name] = run['profiles']

    fig, axes = plt.subplots(len(plot_times), 1, figsize=(9, 2.3 * len(plot_times)),
                             squeeze=False, layout='constrained', sharex=True)
    panels = dict(zip(plot_times, axes.flat, strict=True))
    labels = {'DualSPHysics': 'DualSPHysics', 'matched': 'warpSPH replica',
              'refit-floor': 'warpSPH alternative'}
    styles = {'DualSPHysics': '-', 'matched': '--', 'refit-floor': '-.'}
    rows = []
    for base in native_profiles:
        target = base['target_s']
        stations, measured = laboratory[target].T
        native_height = np.asarray(base['common_window_surface_m'])
        axis = panels.get(target)
        if axis is not None:
            axis.plot(*np.asarray(spec['bed']).T, color='0.6', linewidth=1., label='Bed')
            axis.plot(stations, measured, 'k.', markersize=2.7, label='Laboratory')
            axis.set(ylabel='Height (m)', title=f'{target:g} s')
        for name, profiles in curves.items():
            profile = next((p for p in profiles if p['target_s'] == target), None)
            if profile is None:
                continue
            np.testing.assert_allclose(profile['frame_s'], base['frame_s'], rtol=0, atol=1e-9)
            height = np.asarray(profile['common_window_surface_m'])
            rows.append(dict(target_s=target, frame_s=base['frame_s'], stations=len(stations), solver=name,
                             height_mae_to_lab_cm=100 * np.mean(abs(height - measured)),
                             height_mae_to_native_cm=100 * np.mean(abs(height - native_height))))
            if axis is not None:
                axis.plot(stations, height, styles.get(name, '-'), linewidth=1.1, label=labels.get(name, name))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncol=5, fontsize=8)
    axes[-1, 0].set_xlabel('Distance along flume (m)')
    save_csv(comparison / 'profile-differences-common-20mm.csv', rows)
    fig.savefig(comparison / 'surface-profiles.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('comparison', type=Path, help='Directory written by compare_warp_matched.py')
    parser.add_argument('--cantero-reference', type=Path,
                        default=Path('results/dual-case-survey/weir/cantero-reference.json'))
    args = parser.parse_args()
    compare(args.native, args.comparison, args.cantero_reference)
