"""Compare particle speeds and wall crossings with no-penetration off and on."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import torch

from compare_dambreak_velocities import wall_crossings
from warpSPHCases.dualsphysics import save_csv
from plot_dambreak_velocities import draw_tank, paired_times, read_velocities
from render_dambreak_velocities import save_held_frame
from run_dambreak import GEOMETRIES
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def measure(position, velocity, width, height, spacing):
    """Speeds inside the tank and the velocity away from the nearest wall."""
    x, z = position.T
    clearance = np.stack((x, width - x, z, height - z), axis=1)
    distance = clearance.min(axis=1)
    inside = distance >= 0
    near = inside & (distance <= spacing)
    speed = np.linalg.norm(velocity[inside], axis=1)
    normal_speeds = np.column_stack((velocity[:, 0], -velocity[:, 0], velocity[:, 1], -velocity[:, 1]))
    away = normal_speeds[near, np.argmin(clearance[near], axis=1)]
    return dict(retained=len(x), outside=int((~inside).sum()), beyond_spacing=int((distance < -spacing).sum()),
                in_tank_rms_speed_m_s=float(np.sqrt(np.mean(speed**2))),
                in_tank_p99_speed_m_s=float(np.quantile(speed, .99)), in_tank_max_speed_m_s=float(speed.max()),
                near_wall_count=int(near.sum()), near_wall_away_p99_m_s=float(np.quantile(away, .99)) if len(away) else None)


def render(off_native, off, on_native, on, spacing, output):
    pairs_off, times_off = paired_times(off)
    pairs_on, times_on = paired_times(on)
    np.testing.assert_array_equal(pairs_off, pairs_on)
    # Output labels have the same scheduled times; adaptive runs may cross
    # the nominal time on different accepted steps. Retain both measured clocks.
    np.testing.assert_allclose(times_off, times_on, rtol=0, atol=.00025)
    width, height = GEOMETRIES['martin-moyce'][:2]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.82, hspace=.52, wspace=.16)
    names = ('DualSPHysics CPU', 'warpSPH · rational density step', 'warpSPH · midpoint density addition')
    fig.suptitle('Martin–Moyce dam break  ·  no-penetration off and on', x=.075, ha='left', fontweight='bold', fontsize=21)
    fig.text(.075,.89,'Free-slip walls  ·  Fluid speed on a common scale  ·  Particle spacing 15.625 mm  ·  Particle shifting off')
    clouds, rings, counts = {}, {}, {}
    clocks = []
    norm = Normalize(0, 6)
    options = PlottingOptions(markerSize=4, showColorBar=False, colorMap=ColorMap.viridis)
    for (row, col), ax in np.ndenumerate(axes):
        ax.set(aspect='equal', xlim=(-.06, width+.06), ylim=(-.045, height+.06), facecolor='#f1f5f7')
        if col == 0:
            ax.set_ylabel('Height (m)')
            clocks.append(ax.text(0, -.17, '', transform=ax.transAxes, fontsize=11, weight='bold'))
        if row == 0:
            ax.set_title(names[col], fontsize=13, pad=19)
        draw_tank(ax, 'martin-moyce')
        counts[row,col] = ax.text(.005, 1.018, '', transform=ax.transAxes, fontsize=10)
        clouds[row,col] = None
        rings[row,col] = ax.scatter([], [], s=20, facecolors='none', edgecolors='#d8372e', linewidths=.8)
    fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=fig.add_axes([.075,.061,.28,.02]),
                 orientation='horizontal', extend='max', label='Fluid speed (m/s)')
    fig.text(.43,.058,'Red rings mark centres outside the tank   ·   Counts include particles beyond the view')
    rows = []
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as temp:
        for i, part in enumerate(pairs_off):
            for row, (native, warp, time, label) in enumerate(((off_native, off, times_off[i], 'off'),
                                                               (on_native, on, times_on[i], 'on'))):
                clocks[row].set_text(f'Contact {label}   ·   {time:.5f} s')
                for col, (position, velocity) in enumerate(read_velocities(native, warp, part)):
                    key = row, col
                    stats = measure(position, velocity, width, height, spacing)
                    rows.append(dict(part=int(part), contact=label, scheme=names[col], time_s=time, **stats))
                    counts[key].set_text(f'{stats["outside"]} outside   ·   {stats["beyond_spacing"]} beyond one spacing')
                    state = SimpleNamespace(positions=torch.from_numpy(position), quantities=None)
                    clouds[key] = updateScatterVisualize(clouds[key], fig, axes[key], state, None, options,
                                                         precomputedQs=np.linalg.norm(velocity,axis=1), precomputedNorm=norm)
                    clouds[key][0].set_linewidth(0)
                    depth, _ = wall_crossings(position, 'martin-moyce')
                    rings[key].set_offsets(position[depth > 0])
            save_held_frame(fig, temp, i, 5)
        movie = encodeFrames(temp, framerate=25, fps=25, bitrate='6M', gif=False)
        if movie is None:
            raise RuntimeError('Failed to encode velocity movie')
        shutil.copyfile(movie, output/'martin-moyce-on-off.mp4')
    plt.close(fig)
    save_csv(output/'martin-moyce-speeds.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('off_native', 'off_trajectories', 'on_native', 'on_trajectories', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.off_native, args.off_trajectories, args.on_native, args.on_trajectories, .015625, args.output)
