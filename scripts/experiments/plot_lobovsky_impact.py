"""Plot Lobovský H300 pressure traces and the experimental peak ranges."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from warpSPHCases.reference import gaussianSmooth


# Lobovský et al. (2014), Table 2. Values are median, 2.5th and 97.5th
# percentile peak pressures in mbar. The 2L sensor is off the central plane.
MEASURED_PEAKS = ((91.44, 75.06, 130.98), (57.49, 53.26, 63.31),
                  (43.76, 39.79, 49.62), (30.15, 24.18, 36.32))
PA_PER_KPA = 1000.
# The runner logs p/(rho0 g H). Convert it to pressure for water at the H300 fill.
WATER_PRESSURE_SCALE = 997. * 9.81 * 0.30
FILTER_WIDTHS_MS = (5, 10, 20)
PLOT_WIDTH_MS = 10
FILTER_DT = 0.00005
IMPULSE_WINDOW_S = (0.40, 0.60)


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


def read_pair(root):
    runs = {walls: read_run(root, walls) for walls in ('analytic', 'sampled')}
    analytic, sampled = (run[0] for run in runs.values())
    for key in ('dx_m', 'initial_fluid', 'gauge_heights_m', 'gauge_radius_m', 'tank_min_m', 'tank_max_m'):
        if analytic[key] != sampled[key]:
            raise ValueError(f'Wall treatments have different {key}')
    return runs


def impulse(times, pressures):
    start, stop = IMPULSE_WINDOW_S
    if times[0] > start or times[-1] < stop:
        return None
    interior = (times > start) & (times < stop)
    grid = np.r_[start, times[interior], stop]
    return float(np.trapezoid(np.interp(grid, times, pressures), grid))


def smooth_trace(times, pressures, width_ms):
    # A Gaussian FWHM gives a physical width independent of the solver dt.
    sigma = width_ms * 1e-3 / np.sqrt(8. * np.log(2.))
    return gaussianSmooth(times, pressures, sigma=sigma, dt=FILTER_DT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory containing analytic and sampled runs')
    parser.add_argument('--coarse', type=Path, help='Optional directory with the coarser matched pair')
    args = parser.parse_args()
    root = args.output
    runs = read_pair(root)
    analytic = runs['analytic'][0]
    coarser = read_pair(args.coarse) if args.coarse else {}
    if coarser:
        coarse_setup = coarser['analytic'][0]
        for key in ('gauge_heights_m', 'gauge_radius_m', 'tank_min_m', 'tank_max_m', 'sound_speed_m_s'):
            if coarse_setup[key] != analytic[key]:
                raise ValueError(f'Resolution changes {key}')

    figure, panels = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, layout='constrained')
    figure.suptitle('Lobovský dam break · H = 300 mm · downstream wall probes')
    filtered_fig, filtered_panels = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, layout='constrained')
    filtered_fig.suptitle(f'Lobovský dam break · Gaussian smoothing ({PLOT_WIDTH_MS} ms FWHM)')
    comparison = {walls: dict(max_step_ms=float(np.diff(times).max() * 1000.), gauges=[])
                  for walls, (_, _, times) in runs.items()}
    colors = {'analytic': '#276482', 'sampled': '#b55231'}
    for gauge, (ax, filtered_ax, height, measured) in enumerate(zip(
            panels.flat, filtered_panels.flat, analytic['gauge_heights_m'], MEASURED_PEAKS, strict=True)):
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
            # Use ambient gauge pressure while the wall probe has no water
            # support. Keep those instants on the time axis through filtering.
            complete = np.nan_to_num(trace)
            smoothed = {width: smooth_trace(times, complete, width) for width in FILTER_WIDTHS_MS}
            filtered_peaks = {width: int(np.nanargmax(values)) for width, (_, values) in smoothed.items()}
            display_times, display_pressure = smoothed[PLOT_WIDTH_MS]
            comparison[walls]['gauges'].append(dict(
                height_mm=1000. * height, peak_kpa=float(trace[peak]), peak_time_s=float(times[peak]),
                neighbours_at_peak=int(count[peak]),
                shepard_peak_kpa=float(shepard[valid].max() * WATER_PRESSURE_SCALE / PA_PER_KPA),
                experimental_median_peak_kpa=median, experimental_peak_range_kpa=[lower, upper],
                filtered_peak_kpa={str(width): float(values[filtered_peaks[width]])
                                   for width, (_, values) in smoothed.items()},
                filtered_peak_time_s={str(width): float(grid[filtered_peaks[width]])
                                      for width, (grid, _) in smoothed.items()},
                raw_impulse_kpa_s=impulse(times, complete),
                filtered_impulse_kpa_s=impulse(display_times, display_pressure),
            ))
            ax.plot(times, trace, color=colors[walls], lw=1.25, label=f'{walls.capitalize()} walls')
            ax.plot(times[peak], trace[peak], 'o', color=colors[walls], ms=4)
            filtered_ax.plot(display_times, display_pressure, color=colors[walls], lw=1.5,
                             label=f"{walls.capitalize()}, {analytic['dx_m'] * 1000:g} mm")
            if coarser:
                _, coarse_rows, coarse_times = coarser[walls]
                coarse_pressure = np.array([
                    row[f'pProbe{gauge}Star'] if row[f'pProbe{gauge}Nnbr'] > 1 else 0.
                    for row in coarse_rows]) * WATER_PRESSURE_SCALE / PA_PER_KPA
                coarse_t, coarse_y = smooth_trace(coarse_times, coarse_pressure, PLOT_WIDTH_MS)
                filtered_ax.plot(coarse_t, coarse_y, ls='--', color=colors[walls], lw=1.,
                                 label=f"{walls.capitalize()}, {coarse_setup['dx_m'] * 1000:g} mm")
        for panel in (ax, filtered_ax):
            panel.set(title=f'P{gauge + 1} · {1000. * height:g} mm above bed', ylabel='Pressure (kPa)',
                      xlim=(0.3, max(run[2][-1] for run in runs.values())))
            panel.grid(alpha=.2)
    for ax in (*panels[-1], *filtered_panels[-1]):
        ax.set_xlabel('Time after release (s)')
    panels[0, 0].legend(frameon=False, fontsize=8)
    filtered_panels[0, 0].legend(frameon=False, fontsize=8)
    figure.savefig(root / 'pressure-traces.png', dpi=175)
    filtered_fig.savefig(root / 'pressure-smoothed.png', dpi=175)
    plt.close(figure)
    plt.close(filtered_fig)
    (root / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    (root / 'filter-settings.json').write_text(json.dumps(dict(
        gaussian_fwhm_ms=FILTER_WIDTHS_MS, plotted_gaussian_fwhm_ms=PLOT_WIDTH_MS,
        uniform_grid_step_s=FILTER_DT, impulse_window_s=IMPULSE_WINDOW_S,
        coarse_directory=str(args.coarse) if args.coarse else None,
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()
