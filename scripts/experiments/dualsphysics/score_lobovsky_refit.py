"""Compare compact Lobovský P1 and bed-front histories with native and laboratory measurements."""

import argparse
import csv
from pathlib import Path

import numpy as np

from plot_lobovsky_impact import impulse, smooth_trace


def read_native(native):
    def read_probe(quantity):
        return np.loadtxt(native / f'pressure-wall_{quantity}.csv', delimiter=';', skiprows=4)

    p, w = read_probe('Press'), read_probe('Kcorr')
    np.testing.assert_array_equal(p[:, :2], w[:, :2])
    physical = np.genfromtxt(native / 'physical-history.csv', delimiter=',', names=True)
    return p[:, 1], p[:, 2], w[:, 2], physical['time_s'], physical['front_m']


def score(native, laboratory, variants, output):
    lab = np.genfromtxt(laboratory / 'experimental-front.csv', delimiter=',', names=True)
    times, pressure, coverage, front_times, front = read_native(native)
    traces = {'DualSPHysics': (times, pressure, coverage, front_times, front)}
    for directory in variants:
        trace = np.genfromtxt(directory / 'p1-front.csv', delimiter=',', names=True)
        if len(trace) != len(times):
            raise ValueError(f'{directory} has {len(trace)} of {len(times)} native probe times')
        # MeasureTool prints fewer time digits than RunPARTs.csv.
        np.testing.assert_allclose(trace['time_s'], times, rtol=0, atol=5.1e-7)
        traces[directory.name] = (trace['time_s'], trace['pressure_Pa'], trace['coverage'],
                                  trace['time_s'], trace['bed_front_m'])
    rows = []
    for name, (t, p, w, tf, xf) in traces.items():
        signal = np.where(w >= .1, p/1000, 0.)
        grid, filtered = smooth_trace(t, signal, 10.)
        impact = (grid >= .4) & (grid <= .6)
        if name == 'DualSPHysics':
            native_grid, native_pressure = grid, filtered
        arrived = np.flatnonzero((t >= .38) & (signal >= 1.))
        residual = np.interp(lab['time_s'], tf, xf) - lab['experiment_m']
        pressure_residual = filtered[impact] - np.interp(grid[impact], native_grid, native_pressure)
        rows.append(dict(solver=name, impulse_Pa_s=1000*impulse(t, signal),
                         filtered_peak_kPa=float(filtered[impact].max()),
                         first_1kPa_s=float(t[arrived[0]]) if len(arrived) else None,
                         front_rmse_mm=1000*float(np.sqrt(np.mean(residual**2))),
                         pressure_rmse_to_native_kPa=float(np.sqrt(np.mean(pressure_residual**2)))))
    with output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('laboratory', type=Path, help='Directory containing the digitized experimental front')
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='*', type=Path)
    args = parser.parse_args()
    score(args.native, args.laboratory, args.variants, args.output)
