"""Score P1 at identical observed steps and show growth of paired particle velocity errors."""
import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from check_lobovsky_matched_steps import match_release_sites, read_particles
from compare_channel_work import load_json, write_csv
from plot_lobovsky_impact import impulse, smooth_trace


def compare_fields(root):
    out = root / 'state-restart'
    rows = []
    for case in ('from-warp-020', 'positions', 'velocities', 'densities', 'pair-020',
                 'from-dual-020', 'positions-release'):
        history = np.genfromtxt(out/case/'trajectory-errors.csv', delimiter=',', names=True,
                                dtype=None, encoding='utf-8')
        bed = history[history['region'] == 'bed']
        row = {'case': case}
        for target in (.20, .30, .40):
            sample, = bed[np.abs(bed['time_s'] - target) < .0001]
            row[f'bed_velocity_rms_at_{target:.2f}s_m_s'] = sample['restarted_vs_dual_m_s']
        samples = np.genfromtxt(out/case/'p1.csv', delimiter=',', names=True)
        for part in (359, 433):
            sample, = samples[samples['part'] == part]
            row[f'part_{part}_time_s'] = sample['time_s']
            row[f'part_{part}_kernel_sum'] = sample['kernel_sum']
            row[f'part_{part}_estimate_kPa'] = sample['pressure_kPa']
            row[f'part_{part}_reported_kPa'] = sample['pressure_kPa'] if sample['kernel_sum'] >= .10 else 0.
        rows.append(row)
    write_csv(out/'field-comparison.csv', rows)


def contributor_history(root, dual):
    baseline = root/'bed-ablation/all-three'
    directory = baseline/'fp64'
    setup = load_json(directory/'setup.json')
    release = read_particles(dual/'snapshots/fluid_0000.csv')
    impact = read_particles(root/'wall-velocity-normalization/native-states/fluid_0359.csv')
    np.testing.assert_array_equal(impact[:, 2], release[:, 2])
    contributing = np.linalg.norm(impact[:, :2] - [1.61, .003], axis=1) < .020
    selected = np.genfromtxt(root/'state-restart/pair-020/replaced-particles.csv', delimiter=',', names=True)
    first, second = np.flatnonzero(np.isin(release[:, 2], selected['id']))
    frames = np.genfromtxt(dual/'physical-history.csv', delimiter=',', names=True)[1:]
    history = np.genfromtxt(baseline/'matched-fluid-history.csv', delimiter=',', names=True)
    rows, pair_rows = [], []
    with h5py.File(next(directory.glob('*/trajectory.h5'))) as h:
        order = match_release_sites(h, setup, release)
        for frame, sample in zip(frames, history, strict=True):
            assert frame['time_s'] == sample['time_s']
            native = read_particles(dual/'snapshots'/f"fluid_{int(frame['part']):04d}.csv")
            np.testing.assert_array_equal(native[:, 2], release[:, 2])
            key = f"frame_{int(sample['accepted_steps'])-1:05d}"
            dv = h['velocities'][key][:][order] - native[:, 3:5]
            positions = h['positions'][key][:][order] - setup['tank_min_m']
            dx = positions - native[:, :2]
            speed_error = (dv**2).sum(axis=1)
            pair_error = speed_error[[first, second]]
            pair_rows.append(dict(time_s=frame['time_s'],
                                  native_separation_mm=1000*np.linalg.norm(native[first, :2]-native[second, :2]),
                                  warp_separation_mm=1000*np.linalg.norm(positions[first]-positions[second]),
                                  velocity_rms_m_s=np.sqrt(pair_error.mean()),
                                  fraction_of_total_squared_velocity_difference=pair_error.sum()/speed_error.sum()))
            rows.append(dict(time_s=frame['time_s'], count=contributing.sum(),
                             velocity_rms_m_s=np.sqrt(speed_error[contributing].mean()),
                             position_rms_mm=1000*np.sqrt((dx[contributing]**2).sum(axis=1).mean()),
                             fraction_of_total_squared_velocity_difference=speed_error[contributing].sum()/speed_error.sum()))
    write_csv(root/'state-restart/p1-contributor-history.csv', rows)
    write_csv(root/'state-restart/pair-history.csv', pair_rows)


def score(root):
    out = root / 'state-restart'
    original = np.genfromtxt(root/'bed-ablation/p1/p1-samples.csv', delimiter=',', names=True)
    times = original['time_s']
    dual = np.where(original['dual_kernel_sum'] >= .10, original['dual_kPa'], 0)
    base = np.where(original['warp_kernel_sum'] >= .10, original['warp_kPa'], 0)
    grid, ref = smooth_trace(times, dual, 10.)
    fig, (bed, gauge) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout='constrained')
    histories = [('Original warpSPH', 'from-warp-020'), ('All particles reset at 0.20 s', 'from-dual-020'),
                 ('Two particles reset at 0.20 s', 'pair-020'), ('All particles reset at impact', 'from-dual-impact')]
    rows = []
    for label, directory in histories:
        path = out/directory
        history = np.genfromtxt(path/'trajectory-errors.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        near = history[history['region'] == 'bed']
        bed.semilogy(near['time_s'], near['restarted_vs_dual_m_s'], label=label)
        samples = np.genfromtxt(path/'p1.csv', delimiter=',', names=True)
        part = samples['part'].astype(int)
        np.testing.assert_array_equal(times[part], samples['time_s'])
        # Use the reference outside the observed section to keep the same
        # filter grid and gap handling. Score only where the complete 4-sigma
        # Gaussian window lies within the restarted trajectory.
        p = dual.copy()
        p[part] = np.where(samples['kernel_sum'] >= .10, samples['pressure_kPa'], 0.)
        _, filtered = smooth_trace(times, p, 10.)
        windows = [(.465, .49)]
        if times[part[0]] < .40:
            windows.append((.40, .60))
        for start, end in windows:
            assert times[part[0]] < start - .017 and times[part[-1]] > end + .017
            which = (grid >= start) & (grid <= end)
            data = dict(run=label, from_s=start, to_s=end, peak_kPa=filtered[which].max(),
                        filtered_rmse_kPa=np.sqrt(np.mean((filtered[which] - ref[which])**2)))
            if start == .40:
                data['impulse_Pa_s'] = 1000*impulse(times, p)
            else:
                data['impulse_Pa_s'] = ''
            rows.append(data)
        if directory == 'from-warp-020':
            write_csv(out/'restart-control.csv', [dict(
                max_abs_reported_p1_difference_kPa=np.max(np.abs(p[part]-base[part])),
                max_near_bed_velocity_rms_difference_m_s=near['original_vs_restarted_m_s'].max())])
        visible = (grid >= max(.436, times[part[0]]+.017)) & (grid <= .495)
        gauge.plot(grid[visible], filtered[visible], label=label)
    gauge.plot(grid, ref, color='black', linestyle='--', label='DualSPHysics')
    bed.set(xlim=(.195, .51), xlabel='Time after release (s)', ylabel='Near-bed velocity RMS error (m/s)')
    gauge.set(xlim=(.436, .495), xlabel='Time after release (s)', ylabel='Filtered P1 pressure (kPa)')
    handles, labels = gauge.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=8)
    fig.savefig(out/'restarts.png', dpi=160)
    plt.close(fig)
    write_csv(out/'p1-comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dual', type=Path)
    args = parser.parse_args()
    compare_fields(args.root)
    contributor_history(args.root, args.dual)
    score(args.root)
