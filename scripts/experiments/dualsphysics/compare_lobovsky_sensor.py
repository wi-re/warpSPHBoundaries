"""Measure centre-point and circular-diaphragm P1 signals on an existing 2D DualSPHysics run."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from warpSPH.cases.freeSurface.dambreak import _GAUSS7_NODES, _DISC_CHORD_WEIGHTS
from warpSPHCases.dualsphysics import save_csv
from plot_lobovsky_impact import impulse, smooth_trace


def compare(dual, measuretool, out):
    out.mkdir(parents=True, exist_ok=True)
    points = out / 'p1-points.txt'
    # The case uses seven chord samples. Refine the same diaphragm integral
    # to check the effect of the reporting cutoff within partly wet strips.
    rules = [(np.array(_GAUSS7_NODES), _DISC_CHORD_WEIGHTS)]
    for count in (21, 63):
        nodes, weights = np.polynomial.legendre.leggauss(count)
        rules.append((nodes, weights * np.sqrt(1 - nodes**2)))
    all_nodes = np.concatenate([nodes for nodes, _ in rules])
    points.write_text('POINTS\n' + ''.join(f'1.61 0 {.003 + .0021*node:.10f}\n' for node in all_nodes))
    with (out / 'measure.log').open('w') as log:
        subprocess.run([measuretool, '-dirdata', dual/'run/data', '-points', points, '-onlytype:-all,+fluid',
                        '-vars:-all,+press,+kcorr', '-kcusedummy:0', '-kclimit:0.01', '-threads:2',
                        '-savecsv', out/'p1'], stdout=log, stderr=subprocess.STDOUT, check=True)
    pressure, kernel_sum = [np.loadtxt(out / f'p1_{field}.csv', delimiter=';', skiprows=4)
                            for field in ('Press', 'Kcorr')]
    np.testing.assert_array_equal(pressure[:, :2], kernel_sum[:, :2])
    times = pressure[:, 1]
    wet_pressure = np.where(kernel_sum[:, 2:] >= .10, pressure[:, 2:]/1000, 0.)
    center = _GAUSS7_NODES.index(0.)
    original = np.loadtxt(dual/'pressure-wall_Press.csv', delimiter=';', skiprows=4)
    np.testing.assert_array_equal(pressure[:, center+2], original[:, 2])
    rows = []
    signals = [('Centre', wet_pressure[:, center])]
    start = 0
    for nodes, weights in rules:
        end = start + len(nodes)
        values = wet_pressure[:, start:end]
        signals.append((f'4.2 mm diaphragm ({len(nodes)} points)', np.average(values, axis=1, weights=weights)))
        start = end
    for label, signal in signals:
        t, filtered = smooth_trace(times, signal, 10.)
        event = (times >= .4) & (times <= .6)
        rows.append(dict(gauge=label, arrival_1kPa_s=times[np.flatnonzero(event & (signal >= 1.))[0]],
                         peak_kPa=signal[event].max(), filtered_peak_kPa=filtered[(t>=.4)&(t<=.6)].max(),
                         impulse_Pa_s=1000*impulse(times, signal)))
    save_csv(out/'sensor-comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('dual', 'measuretool', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.dual, args.measuretool, args.out)
