"""Compare a recorded SPHERIC Test 10 wall pair with the measured pressure trace."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from warpSPHCases.reference import TC10Reference, gaussianSmooth


COLORS = {'Measured': '#393935', 'Analytic': '#276482', 'Sampled': '#b55231'}
PUBLISHED_LABEL = 'Published mDBC, as plotted'


def published_trace(path):
    """Read visible red pixels in English et al. Fig. 9, lower panel."""
    image = np.asarray(Image.open(path).convert('RGB')).astype(np.int16)
    if image.shape[:2] != (1466, 1498):
        raise ValueError('Expected the full-size Figure 9 PNG')
    # Calibrate from the 2 s and 7 s ticks and the 0 and 4000 Pa gridlines.
    x2, x7, y0, y4000 = 156, 1484, 1284, 1014
    pixels = image[1013:1351, x2:x7 + 1]
    red = (pixels[:, :, 0] > 130) & (pixels[:, :, 0] - pixels[:, :, 1] > 65)
    red &= pixels[:, :, 0] - pixels[:, :, 2] > 65
    red[1033 - 1013:1141 - 1013, 1240 - x2:] = False  # legend box
    y, x = np.nonzero(red)
    return 2. + 5. * x / (x7 - x2), 4000. * (y0 - y - 1013) / (y0 - y4000)


def impulse(t, p, centre, half_width):
    lower, upper = centre - half_width, centre + half_width
    if t[0] > lower or t[-1] < upper:
        return None
    grid = np.r_[lower, t[(t > lower) & (t < upper)], upper]
    return float(np.trapezoid(np.interp(grid, t, p), grid))


def impacts(reference, impact_times, t, pressure, grid, smoothed, *, raw_pressure=None):
    if raw_pressure is None:
        raw_pressure = pressure
    rows = []
    for centre in impact_times:
        half = reference.window
        raw = (t >= centre - half) & (t <= centre + half)
        filtered = (grid >= centre - half) & (grid <= centre + half)
        if t[-1] < centre + half or not raw.any() or not filtered.any():
            rows.append(None)
            continue
        peak = np.flatnonzero(filtered)[np.argmax(smoothed[filtered])]
        rows.append(dict(window_centre_s=float(centre), raw_peak_pa=float(raw_pressure[raw].max()),
                         filtered_peak_pa=float(smoothed[peak]), peak_time_s=float(grid[peak]),
                         impulse_pa_s=impulse(t, pressure, centre, reference.impulseWindow)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('reference_case', type=Path, help='warpSPHCases sloshing-tank directory')
    parser.add_argument('--published-figure', type=Path, help='English et al. Figure 9 full-size PNG')
    args = parser.parse_args()
    root = args.output
    reference = TC10Reference(args.reference_case)
    runs = {}
    for label in ('Analytic', 'Sampled'):
        directory = root / label.lower()
        with np.load(directory / 'series.npz') as data:
            series = dict(data)
        runs[label] = (json.loads((directory / 'summary.json').read_text()), series)
    analytic, sampled = (run[0] for run in runs.values())
    for key in ('initial_fluid', 'dx_m', 'sound_speed_m_s'):
        if analytic[key] != sampled[key]:
            raise ValueError(f'Wall treatments have different {key}')

    limit = max(run[0]['end_time_s'] for run in runs.values())
    centres = reference.impactTimes[reference.impactTimes < limit + reference.window]
    pressure_traces = {'Measured': (reference.tSmooth, reference.pSmooth * 100.)}
    report = dict(
        gaussian_sigma_ms=reference.sigma * 1000.,
        peak_half_window_s=reference.window,
        impulse_half_window_s=reference.impulseWindow,
        measured_impacts=impacts(reference, centres, reference.t, reference.pMean * 100.,
                                 *pressure_traces['Measured'], raw_pressure=reference.pMax * 100.),
        runs={},
    )
    volume_fig, volume_axis = plt.subplots(figsize=(9.5, 4.3), layout='constrained')
    for label, (summary, series) in runs.items():
        times = series['t']
        pressure = np.where(series['sensorWet'], series['sensorPressureProbe'], 0.)
        volume = series['volume']
        if not np.all(np.diff(times) > 0.) or len(times) != summary['steps'] + 1:
            raise ValueError(f'{label} has inconsistent accepted-step diagnostics')
        if not np.all(np.isfinite(volume) & (volume > 0.)):
            raise ValueError(f'{label} produced invalid fluid volume')
        pressure_traces[label] = gaussianSmooth(times, pressure, reference.sigma)
        change = 100. * (volume / volume[0] - 1.)
        volume_axis.plot(times, change, color=COLORS[label], label=f'{label} walls')
        last = max(0., times[-1] - 0.25)
        window = np.r_[last, times[times > last]]
        average = np.trapezoid(np.interp(window, times, change), window) / (times[-1] - last)
        report['runs'][label.lower()] = dict(
            **summary, maximum_penetrating=int(series['nPenetrating'].max()),
            minimum_clearance_mm=float(series['minClearance'].min() * 1000.),
            initial_volume_per_span_m2=float(volume[0]),
            final_volume_change_percent=float(change[-1]), peak_volume_change_percent=float(change.max()),
            late_mean_volume_change_percent=float(average),
            impacts=impacts(reference, centres, times, pressure, *pressure_traces[label]),
        )
    volume_axis.axhline(0., color='0.65', linewidth=0.8)
    volume_axis.set(title='SPHERIC Test 10 · fluid volume per unit span', xlabel='Time (s)',
                    ylabel='Change from initial volume (%)')
    volume_axis.legend(frameon=False)
    volume_axis.grid(alpha=.2)
    volume_fig.savefig(root / 'volume-change.png', dpi=175)
    plt.close(volume_fig)

    columns = max(1, len(centres))
    fig = plt.figure(figsize=(11, 6.8) if centres.size else (10, 4), layout='constrained')
    gs = fig.add_gridspec(2 if centres.size else 1, columns)
    whole = fig.add_subplot(gs[0, :])
    zooms = [fig.add_subplot(gs[1, i]) for i in range(len(centres))]
    for axis in [whole, *zooms]:
        for label, (t, p) in pressure_traces.items():
            axis.plot(t, p / 1000., label=label, color=COLORS[label], lw=1.3)
        axis.set(xlabel='Time (s)', ylabel='Pressure (kPa)')
        axis.grid(alpha=.2)
    for index, (axis, centre) in enumerate(zip(zooms, centres, strict=True)):
        axis.set(title=f'Impact {index + 1}', xlim=(centre - .35, centre + .35))
        axis.axvline(centre, ls=':', lw=.8, color='0.4')
    whole.set(xlim=(0., limit), title='Sensor 1 · local runs and experiment smoothed with 10 ms Gaussian σ')
    plotted = list(pressure_traces.values())
    if args.published_figure:
        t, p = published_trace(args.published_figure)
        plotted.append((t, p))
        for axis in [whole, *zooms]:
            axis.plot(t, p / 1000., '.', color='#726092', alpha=.45, ms=.8, label=PUBLISHED_LABEL)
        report['published_reference'] = dict(
            source='https://link.springer.com/article/10.1007/s40571-021-00403-3/figures/9',
            particle_spacing_m=0.002, figure_pressure_ceiling_pa=4000.,
        )
    for axis in [whole, *zooms]:
        left, right = axis.get_xlim()
        visible = np.concatenate([p[(t >= left) & (t <= right)] for t, p in plotted]) / 1000.
        finite = visible[np.isfinite(visible)]
        low, high = finite.min(), finite.max()
        margin = max(0.05, 0.06 * (high - low))
        axis.set_ylim(low - margin, high + margin)
    whole.legend(frameon=False, loc='upper left', ncol=2)
    fig.savefig(root / 'sensor-pressure.png', dpi=175)
    plt.close(fig)
    (root / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
