"""Compare coarse and refined weir jets at the measured 8 s profile."""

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
WAVE_REACH = (7.65, 8.8)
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
    bed_layer = ((LEE_REACH[0] <= px) & (px <= LEE_REACH[1])
                 & (0 <= height) & (height < COMPARISON_WIDTH))
    jet = (JET_REACH[0] <= px) & (px < JET_REACH[1])
    jet_width = JET_REACH[1] - JET_REACH[0]
    depth = area[jet].sum() / jet_width
    metrics = dict(actual_s=snapshot['actual_s'], fluid_particles=summary['n_fluid'],
                   spacing_m=spacing, wave_reach_mean_surface_m=float(surface[wave].mean()),
                   wave_reach_surface_range_m=float(np.ptp(surface[wave])),
                   wave_reach_native_window_range_m=float(np.ptp(native_surface[wave])),
                   jet_depth_m=float(depth), jet_depth_in_spacings=float(depth / spacing),
                   jet_unit_discharge_m2_s=float(np.dot(area[jet], velocity[jet, 0]) / jet_width),
                   lee_bed_layer_streamwise_velocity_m_s=float(np.average(velocity[bed_layer, 0],
                                                                        weights=area[bed_layer])))
    return surface, metrics


def compare(coarse, fine):
    ref = json.loads((fine/'analytic'/'reference.json').read_text())
    x, lab, _ = np.asarray(ref['profiles'][str(TIME)]).T
    bed_x, bed_z = np.asarray(ref['bed']).T
    wave = (WAVE_REACH[0] <= x) & (x <= WAVE_REACH[1])
    metrics = dict(time_s=TIME, wave_reach_m=WAVE_REACH, jet_reach_m=JET_REACH,
                   lee_reach_m=LEE_REACH, comparison_window_half_width_m=COMPARISON_WIDTH,
                   lab=dict(wave_reach_mean_surface_m=float(lab[wave].mean()),
                            wave_reach_surface_range_m=float(np.ptp(lab[wave]))))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), sharex=True, sharey=True, layout='constrained')
    for ax, wall in zip(axes, ('analytic', 'sampled'), strict=True):
        metrics[wall] = {}
        ax.fill_between(bed_x, -.04, bed_z, color='#ddd8cb')
        ax.plot(x, lab, '--', color='#292529', lw=1.3, label='Lab')
        ax.axvspan(*WAVE_REACH, color='#788594', alpha=.15, zorder=-1)
        for root, label, color in [(coarse, 'Coarse', '#9b542c'), (fine, 'Refined', '#205c85')]:
            surface, measured = measure(root/wall, x, bed_x, bed_z, TIME)
            metrics[wall][label.lower()] = measured
            ax.plot(x, surface, color=color, lw=1.35, label=f'{label}, {1000*measured["spacing_m"]:g} mm')
        ax.set(title=f'{wall.capitalize()} walls', xlim=(6.25, 10.6), ylim=(-.025, .39),
               xlabel='Distance along flume (m)')
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Water surface elevation (m)')
    axes[1].legend(frameon=False)
    fig.suptitle('Submerged weir · free surface at 8 s')
    fig.savefig(fine/'resolution-comparison.png', dpi=175)
    plt.close(fig)
    metrics['refined_at_screenshot_time'] = {
        wall: measure(fine/wall, x, bed_x, bed_z, SCREENSHOT_TIME)[1]
        for wall in ('analytic', 'sampled')
        if (fine/wall/f'profile-{SCREENSHOT_TIME:g}s.vtp').exists()
    }
    (fine/'resolution-comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    args = parser.parse_args()
    compare(args.coarse, args.fine)
