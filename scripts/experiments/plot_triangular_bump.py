"""Compare the analytic and sampled triangular-hump runs with lab gauges."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_cantero_weir import fluid_snapshot, surface_at
from run_triangular_bump import BED, DEPTH, GATE, GRAVITY, HEIGHT, LENGTH


# Selected points on the experiment curve in Fig. 5 of Yılmaz et al. (2017),
# https://doi.org/10.22161/ijaers.4.12.30, from the lab data of Özmen-Çağatay
# et al. (2014), Fig. 9, https://doi.org/10.1016/j.jher.2014.01.005.
# The axes are t sqrt(g / h0) and free-surface elevation / h0. P5 and P6
# show the bed elevation until the front arrives. These are figure readings.
LAB = [
    [(0, 1), (2, .70), (4, .58), (6, .52), (10, .48), (20, .46), (30, .45),
     (37, .41), (40, .39), (41.5, .40), (42.5, .49), (43.2, .58), (45, .58),
     (47, .55), (49, .56), (52, .53), (56, .51), (60, .47), (65, .44)],
    [(0, 0), (.7, 0), (1.3, .24), (2, .32), (4, .39), (7, .41), (15, .43),
     (30, .44), (36, .42), (38, .43), (39, .50), (40, .62), (42, .63),
     (44, .59), (47, .57), (50, .55), (55, .52), (60, .48), (65, .45)],
    [(0, 0), (2.2, 0), (2.6, .09), (4, .18), (6, .25), (9, .31), (14, .36),
     (20, .39), (26, .40), (28, .42), (30, .48), (31, .57), (32, .66),
     (33, .69), (35, .68), (40, .67), (45, .63), (50, .57), (55, .53),
     (60, .48), (65, .45)],
    [(0, 0), (3.5, 0), (4, .04), (6, .12), (10, .23), (15, .32), (18, .38),
     (20, .42), (21, .52), (22, .62), (23.2, .71), (24.5, .68), (29, .67),
     (35, .70), (40, .68), (45, .67), (50, .59), (55, .55), (60, .49), (65, .45)],
    [(0, .15), (4.5, .15), (5.5, .19), (7, .27), (10, .37), (14, .47),
     (18, .59), (20, .68), (21.2, .74), (22.5, .73), (24.5, .68), (28, .66),
     (35, .69), (40, .67), (45, .65), (50, .59), (55, .54), (60, .49), (65, .45)],
    [(0, .30), (5, .30), (5.8, .34), (8, .41), (12, .51), (16, .58),
     (19, .63), (21, .63), (23, .58), (25, .61), (30, .61), (35, .60),
     (40, .60), (45, .58), (50, .55), (55, .50), (60, .46), (65, .43)],
]
WALLS = ('analytic', 'sampled')
COLORS = ('#007990', '#b55a22')

# Experiment markers in Fig. 7(d, f) of Özmen-Çağatay et al. (2014),
# read from doubled crops of the publisher's figures. Axes are x/h0
# relative to the gate (0 to 14), and height/h0 (0 to 1).
PROFILES = {
    3.68: ((7, 1013, 256, 10), [(8, 145), (52, 148), (105, 149), (160, 152),
          (214, 158), (265, 160), (330, 164), (372, 158), (386, 150), (393, 129),
          (405, 103), (420, 86), (436, 70), (463, 64), (484, 70), (538, 90),
          (569, 98), (590, 110), (620, 138), (650, 157), (676, 172), (701, 189),
          (735, 208), (767, 208), (838, 208), (893, 208), (981, 208)]),
    5.72: ((15, 919, 240, 18), [(16, 146), (42, 146), (75, 142), (103, 131),
          (113, 111), (123, 100), (137, 89), (155, 87), (182, 87), (200, 91),
          (227, 89), (277, 87), (319, 84), (357, 79), (391, 83), (422, 79),
          (456, 80), (494, 85), (529, 100), (547, 117), (571, 139), (587, 151),
          (605, 159), (631, 177), (662, 196), (706, 197), (745, 194), (790, 197),
          (821, 194), (866, 194), (914, 194)]),
}


def crossing(time, stage, start, height):
    crosses = np.flatnonzero((time[:-1] >= start) & (stage[:-1] < height) & (stage[1:] >= height))
    if not crosses.size:
        return None
    i = crosses[0]
    return float(np.interp(height, stage[i:i + 2], time[i:i + 2]))


def gauge_trace(rows, index, bed_elevation):
    t = np.asarray([row['time_s'] for row in rows])
    z = np.asarray([row['stage_m'][index] for row in rows], dtype=float)
    z[np.isnan(z)] = bed_elevation
    return t, z


def gauge_plot(root, runs):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey=True, layout='constrained')
    stations = runs['analytic']['gauges_m']
    bed_x, bed_z = np.array(BED).T
    traces = {wall: json.loads((root / wall / 'gauges.json').read_text()) for wall in WALLS}
    metrics = {}
    # Stage levels within the bore rise seen in the lab curves.
    bore_levels = ((4., .13), (3.5, .13), (3.3, .1375), (2.5, .1375))
    for i, (ax, x, lab) in enumerate(zip(axes.flat, stations, LAB, strict=True)):
        t_lab, z_lab = np.asarray(lab).T
        t_lab = t_lab * np.sqrt(DEPTH / GRAVITY)
        z_lab = z_lab * DEPTH
        ax.plot(t_lab, z_lab * 100, '--', lw=1.6, color='.23', label='Lab, digitized')
        location = metrics[f'P{i+1}'] = dict(station_m=x)
        bore = bore_levels[i] if i < len(bore_levels) else None
        if bore is not None:
            location['bore_threshold_m'] = bore[1]
            location['lab_bore_crossing_s'] = crossing(t_lab, z_lab, *bore)
        for wall, color in zip(WALLS, COLORS, strict=True):
            t, z = gauge_trace(traces[wall], i, np.interp(x, bed_x, bed_z))
            ax.plot(t, 100 * z, color=color, lw=1.25, label=wall.capitalize())
            lab_overlap = t <= t_lab[-1]
            error = z[lab_overlap] - np.interp(t[lab_overlap], t_lab, z_lab)
            location[wall] = dict(mae_m=float(np.abs(error).mean()),
                                  peak_stage_m=float(z.max()),
                                  bore_crossing_s=crossing(t, z, *bore) if bore else None)
        ax.set_title(f'P{i+1} · {x:.2f} m from inlet', loc='left')
        ax.grid(alpha=.20)

    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_xlim(0, max(run['end_s'] for run in runs.values()))
    fig.supylabel('Water surface above the flume datum (cm)')
    fig.supxlabel('Time after gate release (s)')
    fig.suptitle('Dry-bed dam break over a triangular hump')
    fig.savefig(root / 'gauge-comparison.png', dpi=185)
    plt.close(fig)
    (root / 'gauge-comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


def dualsphysics_overlay(root, runs, reference):
    """Align our gauge traces with the original axes of Dal et al., Fig. 3."""
    image = plt.imread(reference).copy()
    # Pixel centres at (T=0, T=60, h/h0=0, h/h0=1) in the authors' 763×912 image.
    plots = ((83, 749, 238, 24), (91, 755, 558, 343), (82, 749, 861, 646))
    # Replace the three inset raster legends with one legible legend. Their
    # rectangles sit above the data at these streamwise gauges.
    for left, right, top, bottom in ((155, 638, 27, 64), (198, 647, 346, 386), (185, 638, 651, 690)):
        image[top:bottom, left:right] = 255
    time_max = 60 * np.sqrt(DEPTH / GRAVITY)
    elevation_max = 100 * DEPTH
    traces = {wall: json.loads((root / wall / 'gauges.json').read_text()) for wall in WALLS}
    bed_x, bed_z = np.array(BED).T
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8.4), sharex=True, sharey=True, layout='constrained')
    for dal, (ax, index, (left, right, bottom, top)) in enumerate(zip(axes, (0, 2, 4), plots, strict=True), 1):
        x = runs['analytic']['gauges_m'][index]
        half_dt = time_max / (right - left) / 2
        half_dz = elevation_max / (bottom - top) / 2
        ax.imshow(image[top:bottom + 1, left:right + 1], interpolation='nearest', aspect='auto',
                  extent=(-half_dt, time_max + half_dt, -half_dz, elevation_max + half_dz))
        for wall, color, style in zip(WALLS, ('#007485', '#762d8d'), ('-', '--'), strict=True):
            t, z = gauge_trace(traces[wall], index, np.interp(x, bed_x, bed_z))
            ax.plot(t, z * 100, color=color, linestyle=style, lw=1.6, label=f'warpSPH {wall}, 5 mm')
        ax.set_title(f'{x:.2f} m from inlet · Dal P{dal} · lab P{index + 1}', loc='left', fontsize=11)
        ax.set(xlim=(0, time_max), ylim=(0, elevation_max), yticks=range(0, 26, 5), xticks=range(10))
    published = [Line2D([], [], marker='o', mfc='none', mec='.15', linestyle='none', label='Lab'),
                 Line2D([], [], color='.65', label='DualSPHysics, 10 mm'),
                 Line2D([], [], color='.15', linestyle='--', label='DualSPHysics, 5 mm'),
                 Line2D([], [], color='#d02221', label='DualSPHysics, 2.5 mm')]
    axes[0].legend(handles=published + axes[0].get_legend_handles_labels()[0],
                   loc='upper right', ncols=3, fontsize=9, frameon=False)
    fig.suptitle('Triangular hump · Published DualSPHysics and warpSPH', fontsize=14)
    fig.supxlabel('Time after gate release (s)')
    fig.supylabel('Water surface above the flume datum (cm)')
    fig.savefig(root / 'dualsphysics-overlay.png', dpi=200)
    plt.close(fig)


def bump_detail(root, runs):
    profiles, profile_axes = plt.subplots(2, 1, figsize=(9.7, 6.2), sharex=True, sharey=True,
                                          layout='constrained')
    x_bed, z_bed = np.array(BED).T
    metrics = {}
    detail_time = max(PROFILES)
    detail = {}
    for column, (time, (calibration, markers)) in enumerate(PROFILES.items()):
        left, right, bottom, top = calibration
        px, py = np.array(markers).T
        x_lab = GATE + 14 * DEPTH * (px - left) / (right - left)
        z_lab = DEPTH * (bottom - py) / (bottom - top)
        profile_ax = profile_axes[column]
        profile_ax.fill_between(x_bed, 0., z_bed * 100, color='#d6d4ce')
        profile_ax.plot(x_lab, z_lab * 100, '.--', ms=3, lw=1.4, color='.23', label='Lab, digitized')
        lee = (7.25 <= x_lab) & (x_lab <= 8.15)
        row = metrics[time] = dict(lab_lee_elevation_range_m=float(np.ptp(z_lab[lee])))
        for wall, color in zip(WALLS, COLORS, strict=True):
            records = runs[wall]['snapshots']
            frame = min(records, key=lambda item: abs(item['target_s'] - time))
            if abs(frame['target_s'] - time) > .01:
                raise ValueError(f'{wall} is missing the profile near t = {time:g} s')
            xy, velocity, _ = fluid_snapshot(root / wall / frame['file'], kinematics=True,
                                             origin=(LENGTH / 2, HEIGHT / 2))
            if time == detail_time:
                detail[wall] = (xy, np.linalg.norm(velocity, axis=1))
            dx = runs[wall]['dx_m']
            stations = np.linspace(GATE, 8.15, 140)
            profile_ax.plot(stations, 100 * surface_at(xy, stations, dx), color=color, label=wall.capitalize())
            z_sim = surface_at(xy, x_lab, dx)
            row[wall] = dict(mae_m=float(np.nanmean(abs(z_sim - z_lab))),
                             lee_elevation_range_m=float(np.ptp(z_sim[lee])))
        profile_ax.set(title=f'{time:.2f} s', xlim=(GATE, 8.15), ylim=(0, 24))
        profile_ax.grid(axis='y', alpha=.2)
    profile_axes[0].legend(frameon=False)
    profiles.supxlabel('Distance from inlet (m)')
    profiles.supylabel('Water surface above the flume datum (cm)')
    profiles.savefig(root / 'profile-comparison.png', dpi=190)
    plt.close(profiles)
    (root / 'profile-comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')

    figure, axes = plt.subplots(2, 2, figsize=(10.8, 4.0), sharex='col', sharey='col', layout='constrained')
    views = (('Crest', (6.35, 6.96), (.015, .185)), ('Downstream sheet', (7.37, 7.98), (-.018, .152)))
    clouds = []
    for column, (label, xlim, ylim) in enumerate(views):
        for ax, wall in zip(axes[:, column], WALLS, strict=True):
            xy, speed = detail[wall]
            x, z = xy.T
            keep = (xlim[0] <= x) & (x <= xlim[1]) & (ylim[0] <= z) & (z <= ylim[1])
            clouds.append((ax, x[keep], z[keep], speed[keep]))
            ax.fill_between(x_bed, ylim[0], z_bed, color='#d6d4ce', zorder=-1)
            ax.plot(x_bed, z_bed, color='#474747', lw=.75)
            ax.set(xlim=xlim, ylim=ylim, title=f'{wall.capitalize()} · {label}', aspect='equal')
    hi = max(speed.max() for _, _, _, speed in clouds)
    for ax, x, z, speed in clouds:
        points = ax.scatter(x, z, c=speed, s=3, lw=0., vmin=0., vmax=hi, cmap='viridis')
    figure.colorbar(points, ax=axes.ravel().tolist(), label='Speed (m/s)', shrink=.86)
    figure.suptitle(f'Particle speeds at {detail_time:.2f} s')
    figure.supylabel('Elevation (m)')
    figure.supxlabel('Distance from inlet (m)')
    figure.savefig(root / 'hump-detail.png', dpi=220)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--dual-figure', type=Path, help='Original Dal et al. Fig. 3 JPEG (763 × 912)')
    args = parser.parse_args()
    runs = {wall: json.loads((args.root / wall / 'summary.json').read_text()) for wall in WALLS}
    if runs['analytic']['initial_fluid'] != runs['sampled']['initial_fluid']:
        raise ValueError('The two dam-break runs started from different fluid fields')
    gauge_plot(args.root, runs)
    bump_detail(args.root, runs)
    if args.dual_figure is not None:
        dualsphysics_overlay(args.root, runs, args.dual_figure)
