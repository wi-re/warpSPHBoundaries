"""Plot Lobovský H300 pressure traces and the experimental peak ranges."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Lobovský et al. (2014), Table 2. Values are median, 2.5th and 97.5th
# percentile peak pressures in mbar. The 2L sensor is off the central plane.
MEASURED_PEAKS = ((91.44, 75.06, 130.98), (57.49, 53.26, 63.31),
                  (43.76, 39.79, 49.62), (30.15, 24.18, 36.32))
PA_PER_KPA = 1000.
WATER_PRESSURE_SCALE = 997. * 9.81 * 0.30


def read_run(root, walls):
    directory = root / walls
    summary = json.loads((directory / 'summary.json').read_text())
    rows = json.loads((directory / 'trajectory.json').read_text())
    samples = [row for row in rows if row['step'] >= 0]
    if [row['step'] for row in samples] != list(range(summary['steps'])):
        raise ValueError(f'{walls} is missing an accepted-step gauge sample')
    times = np.array([row['t'] for row in samples])
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError(f'{walls} gauge sample times must increase strictly')
    return summary, samples, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory containing analytic and sampled runs')
    args = parser.parse_args()
    root = args.output
    runs = {walls: read_run(root, walls) for walls in ('analytic', 'sampled')}
    analytic, sampled = (run[0] for run in runs.values())
    for key in ('initial_fluid', 'gauge_heights_m', 'gauge_radius_m', 'tank_min_m', 'tank_max_m'):
        if analytic[key] != sampled[key]:
            raise ValueError(f'Wall treatments have different {key}')

    figure, panels = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, layout='constrained')
    figure.suptitle('Lobovský dam break · H = 300 mm · downstream wall probes')
    comparison = {walls: dict(max_step_ms=float(np.diff(times).max() * 1000.), gauges=[])
                  for walls, (_, _, times) in runs.items()}
    colors = {'analytic': '#276482', 'sampled': '#b55231'}
    for gauge, (ax, height, measured) in enumerate(zip(panels.flat, analytic['gauge_heights_m'],
                                                        MEASURED_PEAKS, strict=True)):
        median, lower, upper = (p / 10. for p in measured)
        ax.axhspan(lower, upper, color='#555555', alpha=.10, label='Measured peak range')
        ax.axhline(median, color='#555555', ls=':', lw=1.2, label='Measured median peak')
        for walls, (_, rows, times) in runs.items():
            count = np.asarray([row[f'pProbe{gauge}Nnbr'] for row in rows])
            pressures = np.asarray([row[f'pProbe{gauge}Star'] for row in rows])
            shepard = np.asarray([row[f'pProbe{gauge}ShepStar'] for row in rows])
            if not np.isfinite(pressures).all() or not np.isfinite(shepard).all():
                raise ValueError(f'Nonfinite pressure at {walls} gauge {gauge + 1}')
            valid = count > 1
            if not valid.any():
                raise ValueError(f'{walls} gauge {gauge + 1} remained dry')
            trace = np.where(valid, pressures * WATER_PRESSURE_SCALE / PA_PER_KPA, np.nan)
            peak = int(np.nanargmax(trace))
            comparison[walls]['gauges'].append(dict(
                height_mm=1000. * height, peak_kpa=float(trace[peak]), peak_time_s=float(times[peak]),
                neighbours_at_peak=int(count[peak]),
                shepard_peak_kpa=float(shepard[valid].max() * WATER_PRESSURE_SCALE / PA_PER_KPA),
                experimental_median_peak_kpa=median, experimental_peak_range_kpa=[lower, upper],
            ))
            ax.plot(times, trace, color=colors[walls], lw=1.25, label=f'{walls.capitalize()} walls')
            ax.plot(times[peak], trace[peak], 'o', color=colors[walls], ms=4)
        ax.set(title=f'P{gauge + 1} · {1000. * height:g} mm above bed', ylabel='Pressure (kPa)',
               xlim=(0.3, max(run[2][-1] for run in runs.values())))
        ax.grid(alpha=.2)
    for ax in panels[-1]:
        ax.set_xlabel('Time after release (s)')
    panels[0, 0].legend(frameon=False, fontsize=8)
    figure.savefig(root / 'pressure-traces.png', dpi=175)
    plt.close(figure)
    (root / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')


if __name__ == '__main__':
    main()
