"""Compare the downstream P1 pressure and gauge coverage at the same accepted steps."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_channel_work import write_csv
from compare_lobovsky_reference import warp_history
from plot_lobovsky_impact import impulse, smooth_trace


def compare_p1(warp, dual, out):
    native = np.loadtxt(dual / 'check-fluid_0000.csv', delimiter=';', skiprows=4, usecols=(0, 2, 7))
    (warp_time, warp_p, warp_k, _), _, _ = warp_history(warp, native)
    records, coverage = [np.loadtxt(dual / f'pressure-wall_{field}.csv', delimiter=';', skiprows=4)
                         for field in ('Press', 'Kcorr')]
    np.testing.assert_array_equal(records[:, :2], coverage[:, :2])
    # MeasureTool prints a rounded time. Match it to the unique accepted step.
    printed_time = records[:, 1]
    right = np.searchsorted(warp_time, printed_time).clip(1, len(warp_time) - 1)
    indices = np.where(abs(warp_time[right] - printed_time) < abs(warp_time[right-1] - printed_time),
                       right, right-1)
    assert np.all(np.diff(indices) > 0) and np.min(np.diff(warp_time)) > 1e-6
    time = warp_time[indices]
    np.testing.assert_allclose(time, printed_time, atol=5.01e-7, rtol=0)
    wp, wk = warp_p[indices], warp_k[indices]
    dp, dk = records[:, 2] / 1000., coverage[:, 2]
    lab = np.genfromtxt(dual / 'experimental-p1-band.csv', delimiter=',', names=True)
    out.mkdir(exist_ok=True, parents=True)
    np.savetxt(out / 'p1-samples.csv', np.column_stack((time, wp, dp, wk, dk)),
               header='time_s,warp_kPa,dual_kPa,warp_kernel_sum,dual_kernel_sum', delimiter=',', comments='')

    impact = (time >= .4) & (time <= .6)
    rows = []
    for threshold in (.05, .10):
        w_wet, d_wet = wk >= threshold, dk >= threshold
        w = np.where(w_wet, wp, 0.)
        d = np.where(d_wet, dp, 0.)
        square = (w-d)**2
        different = w_wet != d_wet
        both = w_wet & d_wet
        # impulse integrates the supplied series from 0.40–0.60 s including interpolated endpoints.
        mse = impulse(time, square) / .20
        worst = np.flatnonzero(impact)[np.argmax(square[impact])]
        grid, wf = smooth_trace(time, w, 10.)
        _, df = smooth_trace(time, d, 10.)
        event = (grid >= .40) & (grid <= .60)
        peak_diff = np.flatnonzero(event)[np.argmax(abs(wf[event]-df[event]))]
        row = dict(min_kernel_sum=threshold, raw_time_weighted_rmse_kPa=np.sqrt(mse),
                   opposite_threshold_duration_ms=1000*impulse(time, different.astype(float)),
                   opposite_threshold_fraction_squared_error=impulse(time, square*different)/(.20*mse),
                   jointly_wet_raw_rmse_kPa=np.sqrt(impulse(time, square*both)/impulse(time, both.astype(float))),
                   raw_max_gap_time_s=time[worst], warp_at_gap_kPa=w[worst], dual_at_gap_kPa=d[worst],
                   filtered_rmse_kPa=np.sqrt(np.mean((wf[event]-df[event])**2)),
                   filtered_max_gap_time_s=grid[peak_diff], warp_at_filtered_gap_kPa=wf[peak_diff],
                   dual_at_filtered_gap_kPa=df[peak_diff])
        tail = (lab['time_s'] >= .445) & (lab['time_s'] <= .595)
        for name, raw, filtered in [('warp', w, wf), ('dual', d, df)]:
            fit = np.interp(lab['time_s'][tail], grid, filtered)
            inside = (fit >= lab['p025_kPa'][tail]) & (fit <= lab['p975_kPa'][tail])
            row.update({f'{name}_raw_peak_kPa': max(raw[impact]), f'{name}_10ms_peak_kPa': max(filtered[event]),
                        f'{name}_impulse_Pa_s': 1000*impulse(time, raw),
                        f'{name}_fraction_in_lab_band': np.mean(inside)})
        rows.append(row)
        if threshold == .10:
            curves = [('warpSPH', w, wf, wk, '#00708b'), ('DualSPHysics', d, df, dk, '#aa4934')]
            plot_p1(out, time, grid, curves, lab, threshold)
    write_csv(out / 'p1-errors.csv', rows)



def plot_p1(out, time, grid, curves, lab, threshold):
    fig, (ax, raw_ax, k_ax) = plt.subplots(3, 1, figsize=(8.6, 7.8), layout='constrained')
    ax.fill_between(lab['time_s'], lab['p025_kPa'], lab['p975_kPa'], color='0.84', label='Lab, central 95%')
    ax.plot(lab['time_s'], lab['median_kPa'], color='0.20', label='Lab median')
    for name, raw, filtered, k, color in curves:
        ax.plot(grid, filtered, color=color, label=name)
        raw_ax.plot(time, raw, color=color, lw=1.1)
        k_ax.plot(time, k, color=color, lw=1.1)
    ax.set(xlim=(.405, .605), ylabel='10 ms filtered P1 (kPa)')
    ax.legend(ncol=2, frameon=False)
    raw_ax.set(xlim=(.438, .48), ylabel='Unfiltered P1 (kPa)')
    k_ax.axhline(threshold, color='0.25', ls='--', lw=1, label='Reporting threshold')
    k_ax.set(xlim=(.438, .48), ylabel='Gauge kernel sum', xlabel='Time after release (s)')
    k_ax.legend(frameon=False)
    fig.savefig(out / 'p1.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('warp', type=Path)
    parser.add_argument('dual', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compare_p1(args.warp, args.dual, args.out)
