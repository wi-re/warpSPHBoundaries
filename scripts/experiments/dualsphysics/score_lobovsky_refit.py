"""Compare compact Lobovský P1 and bed-front histories with native and laboratory measurements."""

import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
    fig, (pressure_axis, front_axis) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    parameters = ET.parse(native / 'Lobovsky.xml').find('execution/parameters')
    slip = parameters.find("parameter[@key='SlipMode']").get('value')
    wall = {'1': 'original mDBC', '2': 'no-slip mDBC2', '3': 'free-slip mDBC2'}[slip]
    fig.suptitle(f'Lobovský dam break · {wall}')
    band = np.genfromtxt(laboratory / 'experimental-p1-band.csv', delimiter=',', names=True)
    pressure_axis.fill_between(band['time_s'], band['p025_kPa'], band['p975_kPa'],
                               color='0.88', label='Lab central 95%')
    pressure_axis.plot(band['time_s'], band['median_kPa'], color='black', linewidth=1.1, label='Lab median')
    front_axis.plot(lab['time_s'], lab['experiment_m'], color='black', linewidth=1.1, label='Lab')
    labels = {'matched': 'warpSPH replica', 'refit-floor': 'warpSPH refit + floor'}
    for name, (t, p, w, tf, xf) in traces.items():
        signal = np.where(w >= .1, p/1000, 0.)
        grid, filtered = smooth_trace(t, signal, 10.)
        impact = (grid >= .4) & (grid <= .6)
        if name == 'DualSPHysics':
            native_grid, native_pressure = grid, filtered
        arrived = np.flatnonzero((t >= .38) & (signal >= 1.))
        residual = np.interp(lab['time_s'], tf, xf) - lab['experiment_m']
        pressure_residual = filtered[impact] - np.interp(grid[impact], native_grid, native_pressure)
        pressure_axis.plot(grid, filtered, linewidth=1.1, label=labels.get(name, name))
        front_axis.plot(tf, xf, linewidth=1.2, label=labels.get(name, name))
        rows.append(dict(solver=name, impulse_Pa_s=1000*impulse(t, signal),
                         filtered_peak_kPa=float(filtered[impact].max()),
                         first_1kPa_s=float(t[arrived[0]]) if len(arrived) else None,
                         front_rmse_mm=1000*float(np.sqrt(np.mean(residual**2))),
                         pressure_rmse_to_native_kPa=float(np.sqrt(np.mean(pressure_residual**2)))))
    with output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    pressure_axis.set(xlabel='Time after release (s)', ylabel='P1 pressure, 10 ms Gaussian FWHM (kPa)',
                      xlim=(.39, .61))
    front_axis.set(xlabel='Time after release (s)', ylabel='Bed-front position (m)',
                   xlim=(0, max(lab['time_s'])))
    for axis in (pressure_axis, front_axis):
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output.with_suffix('.png'), dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('laboratory', type=Path, help='Directory containing the digitized experimental front')
    parser.add_argument('output', type=Path)
    parser.add_argument('variants', nargs='*', type=Path)
    args = parser.parse_args()
    score(args.native, args.laboratory, args.variants, args.output)
