"""Compare both registered schemes at the native accepted observation times."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from warpSPHCases.dualsphysics import save_csv
from run_marrone_scheme_comparison import (DX, FILL, GRAVITY, MARRONE_GAUGES, MARRONE_OFFSETS,
                                           marrone_diaphragm_weights, gauge_readings)


def check_probes(native, root):
    reference = np.genfromtxt(native/'pressure-trajectory.csv', delimiter=',', names=True)
    native_physical = np.genfromtxt(native/'physical-history.csv', delimiter=',', names=True)
    z = [0., *(c+d for c in MARRONE_GAUGES for d in MARRONE_OFFSETS)]
    weights = marrone_diaphragm_weights()
    checks = []
    for frame in native_physical:
        part = int(frame['part'])
        f = np.loadtxt(native/f'snapshots/fluid_{part:04d}.csv', delimiter=';', skiprows=4, usecols=(0, 2, 7))
        p = gauge_readings(f[:, :2], f[:, 2], z, weights)
        checks.append(dict(part=part, **{f'P{j}_difference': p[j]-reference[f'P{j}'][part] for j in range(4)}))
    save_csv(root/'native-probe-check.csv', checks)
    return reference, native_physical


def score(native, root):
    reference, native_physical = check_probes(native, root)
    targets = np.genfromtxt(native/'pressure-references.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    rows = []
    runs = [('Native DualSPHysics', None), ('warpSPH DualSPHysics', 'DualSPHysics'),
            ('Base warpSPH, approaching pairs', 'deltaSPH-matched'), ('Base warpSPH, all pairs', 'deltaSPH')]
    for line, directory in runs:
        if directory is None:
            data = reference
            star = reference['t_star']
            clearance = native_physical['min_tank_clearance_m'].min()
            final_fluid = native_physical['fluid'][-1]
            front = native_physical['overall_front_m']
        else:
            data = np.genfromtxt(root/directory/'samples.csv', delimiter=',', names=True)
            status = json.loads((root/directory/'end.json').read_text())
            config = json.loads((root/directory/'configuration.json').read_text())['solverConfig']
            assert config['diffusionParams']['approachOnly'] == (directory != 'deltaSPH')
            assert not status['diverged'] and status['steps'] == 32788
            np.testing.assert_array_equal(data['part'], np.arange(len(reference)))
            # MeasureTool prints the timestamp, with lower precision than RunPARTs.
            star = data['time_s']*np.sqrt(GRAVITY/FILL)
            np.testing.assert_allclose(star, reference['t_star'], rtol=0, atol=3e-5)
            clearance = min(data['min_clearance_m'][native_physical['part'].astype(int)])
            final_fluid = data['fluid'][-1]
            front = data['front_m'][native_physical['part'].astype(int)]+DX/2
        before_impact = native_physical['time_s'] < .60
        front_rms = np.mean((front[before_impact]-native_physical['overall_front_m'][before_impact])**2)**.5
        for j, ax in enumerate(axes, start=1):
            key = f'P{j}'
            active = (star >= (2 if j == 1 else 3)) & (star <= (7.3 if j == 1 else 7.7))
            ax.plot(star[active], data[key][active], label=line, lw=1)
            row = dict(solver=line, gauge=key, samples=len(data), final_particles=int(final_fluid),
                       min_clearance_mm=1000*clearance, preimpact_front_rmse_mm=1000*front_rms,
                       rmse_to_native=np.mean((data[key][active]-reference[key][active])**2)**.5)
            for label, field in [('Buchner experiment', 'lab'), ('Marrone H/dp=40', 'published_sph')]:
                use = (targets['gauge'] == j) & (targets['reference'] == label)
                t, p = targets['t_star'][use], targets['p_star'][use]
                assert min(t) >= star[0] and max(t) < star[-1]
                difference = np.interp(t, star, data[key])-p
                row[f'rmse_to_{field}'] = np.mean(difference**2)**.5
                if directory is None:
                    ax.plot(t, p, '.' if field == 'published_sph' else '^', markersize=2.5, alpha=.6, label=label)
            rows.append(row)
            ax.set(xlabel='Time × √(g/H)', ylabel=f'{key} / (ρgH)')
    axes[0].legend(fontsize=7)
    fig.savefig(root/'pressure.png', dpi=160)
    plt.close(fig)
    save_csv(root/'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.native, args.output)
