"""Render particle-resolved velocities from a mirrored tank VTK time series."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import AsinhNorm
import numpy as np
import pyvista as pv
import torch

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.scatter import updateScatterVisualize


# The registered tank uses the same speed range for all panels and frames.
SPEED = AsinhNorm(linear_width=.025, vmin=0., vmax=.8)


def speed_bar(fig):
    bar = fig.colorbar(ScalarMappable(norm=SPEED, cmap='viridis'),
                       cax=fig.add_axes([.061, .885, .44, .013]), orientation='horizontal')
    ticks = [0, .01, .025, .05, .1, .2, .4, .8]
    bar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
    bar.ax.tick_params(labelsize=9)
    bar.minorticks_off()
    fig.text(.525, .88, 'Speed (m/s)     ·     Ring marks particle 0', size=12)


def particle_view(ax, xlim, ylim):
    """Draw the physical walls and size particle markers in initial spacings."""
    ax.set(aspect='equal', xlim=xlim, ylim=ylim,
           xlabel='Distance from left wall (Δx)', ylabel='Height above floor (Δx)')
    ax.axhspan(-5, 0, color='#e1e7ea', lw=0)
    ax.axvspan(-5, 0, color='#e1e7ea', lw=0)
    ax.axvline(0, color='#263e4a', lw=1.1)
    ax.axhline(0, color='#263e4a', lw=1.1)
    ax.figure.canvas.draw()
    pts_per_spacing = ax.bbox.width / (xlim[1] - xlim[0]) * 72 / ax.figure.dpi
    options = PlottingOptions(markerSize=(.36 * pts_per_spacing)**2, showColorBar=False)
    ring = ax.scatter([], [], s=(.76 * pts_per_spacing)**2, facecolors='none',
                      edgecolor='#19252a', linewidth=1.2, zorder=5)
    cloud = None

    def update(xy, speed, tracked):
        nonlocal cloud
        lo, hi = np.array([ax.get_xlim(), ax.get_ylim()]).T
        visible = ((xy >= lo - .3) & (xy <= hi + .3)).all(1)
        points = SimpleNamespace(positions=torch.from_numpy(xy[visible]), quantities=torch.from_numpy(speed[visible]))
        cloud = updateScatterVisualize(cloud, ax.figure, ax, points, None, options,
                                       precomputedQs=points.quantities, precomputedNorm=SPEED)
        if cloud[0] is not None:
            cloud[0].set_linewidth(0)
        ring.set_offsets(tracked)

    return update


def render(collection, output):
    frames = ElementTree.parse(collection).findall('Collection/DataSet')
    if not frames:
        raise ValueError(f'Empty particle collection {collection}')
    output.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.4, 8.64), dpi=125)
    fig.text(.06, .951, 'Particle velocities along the tank walls', size=21, weight='bold')
    speed_bar(fig)
    time = fig.text(.949, .95, '', size=15, ha='right')
    views = []
    for rect, xlim, ylim, title in (
        ((.065, .102, .395, .715), (-1, 49), (-1, 66), 'Left wall and water surface'),
        ((.53, .50, .425, .323), (-.75, 18), (-.65, 8.6), 'Lower-left corner'),
        ((.53, .065, .425, .323), (-.75, 14.25), (-.55, 6.5), 'Floor around particle 0'),
    ):
        ax = fig.add_axes(rect)
        ax.set_title(title, loc='left', weight='bold', pad=9, size=14)
        views.append((ax, particle_view(ax, xlim, ylim)))
    with TemporaryDirectory(dir=output) as scratch:
        for i, entry in enumerate(frames):
            mesh = pv.read(collection.parent / entry.get('file'))
            meta = json.loads(mesh.field_data['metadata'][0])
            xy = (mesh.points[:, :2] - meta['lower']) / meta['dx']
            speed = np.linalg.norm(mesh['velocity'], axis=1)
            tracked = xy[mesh['uid'] == 0]
            if len(tracked) != 1:
                raise ValueError('Expected exactly one fluid particle with UID 0')
            left = max(-.75, tracked[0, 0] - 7.5)
            views[-1][0].set_xlim(left, left + 15)
            for _, update in views:
                update(xy, speed, tracked)
            t = float(entry.get('timestep'))
            time.set_text(f't = {t:.3f} s')
            frame = Path(scratch) / f'frame_{i:06d}.png'
            fig.savefig(frame, pil_kwargs={'compress_level': 1})
        copyfile(frame, output / 'detail.png')
        if not encodeFrames(scratch, str(output), framerate=24, gif=False, bitrate='15M'):
            raise RuntimeError('No tank detail movie was encoded')
    plt.close(fig)

    width = (meta['upper'][0] - meta['lower'][0]) / meta['dx']
    fig, ax = plt.subplots(figsize=(20, 6.5), dpi=120)
    fig.subplots_adjust(left=.06, right=.98, bottom=.14, top=.82)
    fig.text(.06, .945, f'Split tank at {t:.3f} s', fontsize=18, weight='bold')
    speed_bar(fig)
    ax.axvline(width, color='#263e4a', lw=1.1)
    update = particle_view(ax, (-1, width + 1), (-1, 66))
    update(xy, speed, tracked)
    fig.savefig(output / 'whole-tank.svg')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection', type=Path, help='PVD with uid, velocity, and dx/lower/upper metadata')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.collection, args.output)
