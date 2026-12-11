"""Compare coarse and refined weir jets and the return of the reflected bore."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_cantero_weir import JET_REACH, LEE_REACH, fluid_snapshot, surface_at

TIME = 8.
SCREENSHOT_TIME = 8.458
REFLECTION_TIME = 10.
WAVE_REACH = (7.65, 8.8)
WAVE_COLUMNS = np.linspace(*WAVE_REACH, 13)
COMPARISON_WIDTH = .02


def measure(directory, x, bed_x, bed_z, time):
    summary = json.loads((directory/'summary.json').read_text())
    snapshot, = (row for row in summary['snapshots'] if row['target_s'] == time)
    positions, velocity, area = fluid_snapshot(directory/snapshot['file'], kinematics=True)
    spacing = summary['dx_m']
    surface = surface_at(positions, x, COMPARISON_WIDTH)
    native_surface = surface_at(positions, x, spacing)
    wave = (WAVE_REACH[0] <= x) & (x <= WAVE_REACH[1])
    px, py = positions.T
    height = py - np.interp(px, bed_x, bed_z)
    column_depth = np.histogram(px, bins=WAVE_COLUMNS, weights=area)[0] / np.diff(WAVE_COLUMNS)
    bed_layer = ((LEE_REACH[0] <= px) & (px <= LEE_REACH[1])
                 & (0 <= height) & (height < COMPARISON_WIDTH))
    jet = (JET_REACH[0] <= px) & (px < JET_REACH[1])
    jet_width = JET_REACH[1] - JET_REACH[0]
    depth = area[jet].sum() / jet_width
    metrics = dict(actual_s=snapshot['actual_s'], fluid_particles=summary['n_fluid'],
                   spacing_m=spacing, wave_reach_mean_surface_m=float(surface[wave].mean()),
                   wave_reach_surface_range_m=float(np.ptp(surface[wave])),
                   wave_reach_native_window_range_m=float(np.ptp(native_surface[wave])),
                   wave_reach_column_depth_range_m=float(np.ptp(column_depth)),
                   wave_reach_mean_column_depth_m=float(column_depth.mean()),
                   jet_depth_m=float(depth), jet_depth_in_spacings=float(depth / spacing),
                   jet_unit_discharge_m2_s=float(np.dot(area[jet], velocity[jet, 0]) / jet_width),
                   lee_bed_layer_streamwise_velocity_m_s=float(np.average(velocity[bed_layer, 0],
                                                                        weights=area[bed_layer])))
    return surface, metrics


def compare(coarse, fine):
    ref = json.loads((fine/'analytic'/'reference.json').read_text())
    bed_x, bed_z = np.asarray(ref['bed']).T
    metrics = dict(time_s=TIME, wave_reach_m=WAVE_REACH, jet_reach_m=JET_REACH,
                   lee_reach_m=LEE_REACH, comparison_window_half_width_m=COMPARISON_WIDTH,
                   column_edges_m=WAVE_COLUMNS.tolist())
    reflection = metrics['reflection_at_10s'] = dict(time_s=REFLECTION_TIME)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7), sharex=True, sharey=True, layout='constrained')
    view = (6.25, 10.6)
    top = .39
    for row, time, report in zip(axes, (TIME, REFLECTION_TIME), (metrics, reflection), strict=True):
        x, lab, lab_bed = np.asarray(ref['profiles'][str(time)]).T
        shown = (view[0] <= x) & (x <= view[1])
        top = max(top, float(np.nanmax(lab[shown])) + .02)
        wave = (WAVE_REACH[0] <= x) & (x <= WAVE_REACH[1])
        jet = (JET_REACH[0] <= x) & (x < JET_REACH[1])
        report['lab'] = dict(wave_reach_mean_surface_m=float(lab[wave].mean()),
                             wave_reach_surface_range_m=float(np.ptp(lab[wave])),
                             jet_mean_depth_at_stations_m=float((lab[jet] - lab_bed[jet]).mean()))
        for ax, wall in zip(row, ('analytic', 'sampled'), strict=True):
            report[wall] = {}
            ax.fill_between(bed_x, -.04, bed_z, color='#ddd8cb')
            ax.plot(x, lab, '--', color='#292529', lw=1.3, label='Lab')
            ax.axvspan(*WAVE_REACH, color='#788594', alpha=.15, zorder=-1)
            for root, label, color in [(coarse, 'Coarse', '#9b542c'), (fine, 'Refined', '#205c85')]:
                surface, measured = measure(root/wall, x, bed_x, bed_z, time)
                report[wall][label.lower()] = measured
                top = max(top, float(np.nanmax(surface[shown])) + .02)
                ax.plot(x, surface, color=color, lw=1.35, label=f'{label}, {1000*measured["spacing_m"]:g} mm')
            ax.set(title=f'{wall.capitalize()} walls · {time:g} s', xlim=view)
            ax.grid(axis='y', alpha=.2)
        row[0].set_ylabel('Water surface elevation (m)')
    for ax in axes[1]:
        ax.set_xlabel('Distance along flume (m)')
    axes[0, 0].set_ylim(-.025, top)
    axes[0, 1].legend(frameon=False)
    fig.suptitle('Submerged weir · free surface during the reflected surge')
    fig.savefig(fine/'resolution-comparison.png', dpi=175)
    plt.close(fig)
    x = np.asarray(ref['profiles'][str(TIME)])[:, 0]
    metrics['at_screenshot_time'] = {
        label: {wall: measure(root/wall, x, bed_x, bed_z, SCREENSHOT_TIME)[1]
                for wall in ('analytic', 'sampled')
                if (root/wall/f'profile-{SCREENSHOT_TIME:g}s.vtp').exists()}
        for label, root in [('coarse', coarse), ('refined', fine)]
    }
    (fine/'resolution-comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    args = parser.parse_args()
    compare(args.coarse, args.fine)
