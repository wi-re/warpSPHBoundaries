"""Compare the recorded Lobovský H300 volumes and published ISPH pressures."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from plot_lobovsky_impact import PA_PER_KPA, WATER_PRESSURE_SCALE, read_pair, smooth_trace


# Simone, Cannata and Fourtakas (2026), Figure 13, full-resolution publisher PNG.
# Pixel locations of t*=0, t*=7, p*=0 and p*=3, followed by the vertical
# extraction limit. The latter excludes the labels and plot frame.
FIGURE_SHAPE = (2168, 2739)
PANELS = ((273, 1262, 840, 88, 3.16), (1709, 2686, 811, 68, 2.1),
          (279, 1256, 1941, 1169, 1.7), (1697, 2694, 1956, 1166, 0.9))
TIME_SCALE = np.sqrt(0.30 / 9.81)
PUBLISHED_COMPARISON_END_S = 0.70
COLORS = {'analytic': '#276482', 'sampled': '#b55231'}


def fluid_area(mass, density):
    if not (np.isfinite(density).all() and (density > 0.).all()):
        raise ValueError('Fluid density must be finite and positive')
    return float(np.sum(mass / density.astype(np.float64)))


def vtk_areas(collection):
    for frame in ET.parse(collection).findall('./Collection/DataSet'):
        path = collection.parent / frame.attrib['file']
        fields = {node.attrib['Name']: node.text for node in
                  ET.parse(path).findall('./PolyData/Piece/PointData/DataArray')}
        fluid = np.fromstring(fields['kind'], sep=' ', dtype=int) == 0
        mass = np.fromstring(fields['mass'], sep=' ')[fluid]
        density = np.fromstring(fields['density'], sep=' ')[fluid]
        yield float(frame.attrib['timestep']), fluid_area(mass, density), len(mass), float(mass.sum())


def hdf5_areas(path):
    with h5py.File(path, 'r') as file:
        fluid = file['combinedKinds'][:] == 0
        mass = file['combinedMasses'][:][fluid].astype(np.float64)
        initial_density = file['combinedDensities'][:][fluid]
        yield 0., fluid_area(mass, initial_density), len(mass), float(mass.sum())
        for key in sorted(file['times'], key=lambda key: int(key.removeprefix('frame_'))):
            density = file['densities'][key][:][fluid]
            yield float(file['times'][key][0]), fluid_area(mass, density), len(mass), float(mass.sum())


def plot_volume(root, runs):
    analytic = root / 'analytic' / 'particles' / 'trajectory.pvd'
    sampled, = (root / 'sampled').glob('*/trajectory.h5')
    frames = {'analytic': vtk_areas(analytic), 'sampled': hdf5_areas(sampled)}
    figure, axis = plt.subplots(figsize=(8.5, 4.3), layout='constrained')
    report = {}
    for walls, series in frames.items():
        times, areas, counts, masses = np.asarray(list(series)).T
        summary = runs[walls][0]
        if (times[0] != 0. or not np.isclose(times[-1], summary['end_time_s'])
                or not np.all(np.diff(times) > 0.) or not np.all(counts == summary['fluid_particles'])
                or not np.allclose(masses, masses[0], rtol=1e-12, atol=0.)):
            raise ValueError(f'{walls} has inconsistent frames or fluid mass')
        change = 100. * (areas / areas[0] - 1.)
        axis.plot(times, change, color=COLORS[walls], label=f'{walls.capitalize()} walls')
        highest = int(np.argmax(change))
        lowest = int(np.argmin(change))
        window_start = max(0., times[-1] - 0.25)
        window_times = np.r_[window_start, times[times > window_start]]
        late_average = np.trapezoid(np.interp(window_times, times, change), window_times) / (
            times[-1] - window_start)
        report[walls] = dict(
            initial_area_m2=areas[0], final_area_m2=areas[-1], final_change_percent=change[-1],
            maximum_change_percent=change[highest], maximum_change_time_s=times[highest],
            minimum_change_percent=change[lowest], minimum_change_time_s=times[lowest],
            late_window_start_s=window_start, late_mean_change_percent=float(late_average),
            max_frame_interval_s=float(np.diff(times).max()),
            frame_time_s=times.tolist(), frame_area_m2=areas.tolist(),
        )
    axis.axhline(0., color='0.6', linewidth=0.8)
    spacing_mm = 1000. * runs['analytic'][0]['dx_m']
    axis.set(title=f'Lobovský dam break · {spacing_mm:g} mm particle spacing', xlabel='Time after release (s)',
             ylabel='Change in fluid volume per unit span (%)')
    axis.grid(alpha=.22)
    axis.legend(frameon=False)
    figure.savefig(root / 'volume-change.png', dpi=175)
    plt.close(figure)
    (root / 'volume-change.json').write_text(json.dumps(report, indent=2) + '\n')


def digitize_panel(image, panel, end_time):
    x0, x7, y0, y3, upper_pressure = panel
    x_per_time = (x7 - x0) / (7. * TIME_SCALE)
    x_lo, x_hi = (round(x0 + x_per_time * t) for t in (0.38, end_time))
    y_lo = round(y0 - (y0 - y3) * upper_pressure / 3.)
    pixels = image[y_lo:y0 + 22, x_lo:x_hi + 1]
    # The SPH trace is black, the experimental trace is red. Leave missing
    # columns blank where the latter obscures the former.
    dark = (pixels.max(axis=2) < 115) & (np.ptp(pixels, axis=2) < 24)
    pressure = np.full(dark.shape[1], np.nan)
    for column, mask in enumerate(dark.T):
        rows = np.flatnonzero(mask)
        segment = max(np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1), key=len)
        if len(segment) >= 3:
            pressure[column] = (y0 - y_lo - np.median(segment)) * 3. / (y0 - y3)
    times = (np.arange(x_lo, x_hi + 1) - x0) / x_per_time
    return times, pressure * WATER_PRESSURE_SCALE / PA_PER_KPA


def plot_published(root, runs, source):
    image = np.asarray(Image.open(source).convert('RGB'))
    if image.shape[:2] != FIGURE_SHAPE:
        raise ValueError(f'Expected the full-size Figure 13 PNG with shape {FIGURE_SHAPE}')
    figure, panels = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, layout='constrained')
    figure.suptitle('Lobovský dam break · comparison with published incompressible SPH')
    end_time = min(PUBLISHED_COMPARISON_END_S, *(run[2][-1] for run in runs.values()))
    report = {}
    for gauge, (axis, panel) in enumerate(zip(panels.flat, PANELS, strict=True)):
        t, p = digitize_panel(image, panel, end_time)
        axis.plot(t, p, '.', color='0.22', ms=2, label='Published ISPH, digitized')
        complete = np.isfinite(p)
        report[str(gauge + 1)] = dict(time_s=t[complete].tolist(), pressure_kpa=p[complete].tolist())
        for walls, (summary, rows, times) in runs.items():
            heights = summary['gauge_heights_m']
            pressures = np.array([
                row[f'pProbe{gauge}Star'] if row[f'pProbe{gauge}Nnbr'] > 1 else 0.
                for row in rows
            ]) * WATER_PRESSURE_SCALE / PA_PER_KPA
            grid, values = smooth_trace(times, pressures, 10.)
            axis.plot(grid, values, color=COLORS[walls], label=f'{walls.capitalize()} walls, 10 ms FWHM')
        axis.set(title=f'P{gauge + 1} · {heights[gauge] * 1000:g} mm above bed',
                 ylabel='Gauge pressure (kPa)', xlim=(0.38, end_time))
        axis.grid(alpha=.22)
    panels[0, 0].legend(frameon=False, fontsize=8)
    for axis in panels[-1]:
        axis.set_xlabel('Time after release (s)')
    figure.savefig(root / 'published-sph-comparison.png', dpi=175)
    plt.close(figure)
    (root / 'published-sph-curves.json').write_text(json.dumps(dict(
        source='https://doi.org/10.3390/jmse14090863', figure=13, gauges=report), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--published-figure', type=Path)
    args = parser.parse_args()
    runs = read_pair(args.recording)
    plot_volume(args.recording, runs)
    if args.published_figure:
        plot_published(args.recording, runs, args.published_figure)


if __name__ == '__main__':
    main()
