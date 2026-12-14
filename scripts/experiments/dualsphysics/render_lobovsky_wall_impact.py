"""Render Lobovský particle velocities at common output times around wall impact."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch

from compare_dambreak_velocities import wall_crossings
from render_dambreak_velocities import save_held_frame
from run_dambreak import TANK_LENGTH, TANK_HEIGHT
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(native, warp, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8))
    fig.subplots_adjust(left=.07, right=.97, top=.83, bottom=.17, hspace=.40, wspace=.16)
    fig.suptitle('Lobovský dam break  ·  no-slip walls', x=.06, ha='left', fontsize=20, weight='bold')
    fig.text(.06, .90, 'First impact at the downstream wall  ·  5 mm spacing  ·  no shifting or contact correction')
    stamp = fig.text(.95, .95, '', fontsize=16, ha='right')
    axes[0, 0].set_title('DualSPHysics CPU')
    axes[0, 1].set_title('warpSPH with corrected no-slip viscosity')
    norm = Normalize(0, 3)
    options = PlottingOptions(markerSize=4.5, showColorBar=False, colorMap=ColorMap.viridis)
    clouds = {}
    rings = {}
    for (row, col), ax in np.ndenumerate(axes):
        ax.set(xlim=(-.03, 1.64) if row == 0 else (1.46, 1.625),
               ylim=(-.018, .62) if row == 0 else (-.012, .125), aspect='equal',
               xlabel='Horizontal position (m)', facecolor='#f1f5f7')
        ax.plot([0, 0, TANK_LENGTH, TANK_LENGTH], [TANK_HEIGHT, 0, 0, TANK_HEIGHT], lw=1, color='#384656')
        if col == 0:
            ax.set_ylabel('Height (m)')
        rings[row, col] = ax.scatter([], [], s=22, facecolors='none', edgecolors='#dc382e', linewidths=.85, zorder=4)
        clouds[row, col] = None

    fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), cax=fig.add_axes([.10, .068, .32, .020]),
                 orientation='horizontal', extend='max', label='Fluid speed (m/s)')
    fig.text(.53, .068, 'Red rings mark centres beyond the bed or walls')
    count = 0
    with TemporaryDirectory() as temp:
        for path in sorted(warp.glob('velocity-*.npz')):
            with np.load(path) as frame:
                time = frame['time'].item()
                if time < .4 or time > .647:
                    continue
                part = int(path.stem.split('-')[-1])
                csv_path = native / f'fluid_{part:04d}.csv'
                with csv_path.open() as stream:
                    next(stream)
                    native_time = float(next(stream).split(';')[0])
                np.testing.assert_allclose(time, native_time, rtol=0, atol=1e-6)
                particles = np.loadtxt(csv_path, delimiter=';', skiprows=4, usecols=(0, 2, 4, 6))
                fields = [(particles[:, :2], particles[:, 2:]), (frame['positions'], frame['velocities'])]
            stamp.set_text(f'{time:.3f} s')
            for col, (xy, vel) in enumerate(fields):
                speed = np.linalg.norm(vel, axis=1)
                depth, _ = wall_crossings(xy, 'lobovsky')
                state = SimpleNamespace(positions=torch.from_numpy(xy), quantities=None)
                for row in range(2):
                    key = row, col
                    clouds[key] = updateScatterVisualize(clouds[key], fig, axes[key], state, None, options,
                                                         precomputedQs=speed, precomputedNorm=norm)
                    clouds[key][0].set_linewidth(0)
                    rings[key].set_offsets(xy[depth > 0])
            save_held_frame(fig, temp, count, 3)
            count += 1
        if count < 2:
            raise ValueError('At least two common impact snapshots are required')
        movie = encodeFrames(temp, framerate=25, fps=25, bitrate='5M', gif=False)
        if movie is None:
            raise RuntimeError('Velocity video encoding failed')
        shutil.copyfile(movie, output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path, help='Directory with PartVTK fluid CSV outputs')
    parser.add_argument('warp', type=Path, help='Lobovský output with velocity snapshots')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.native, args.warp, args.output)
