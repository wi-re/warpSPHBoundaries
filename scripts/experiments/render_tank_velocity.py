"""Render particle-speed close-ups from a split tank's VTK time series."""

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
from matplotlib.colors import Normalize
import numpy as np
import pyvista as pv
import torch

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.scatter import updateColorBar, updateScatterVisualize


def particle_view(ax, title, side, at_surface):
    """Use one physical spacing on both axes and leave room on either side of the wall."""
    xlim = (-1., 23.)
    ylim = (-11., 4.) if at_surface else (-1., 14.)
    ax.set(aspect='equal', xlim=xlim, ylim=ylim,
           xlabel=f'Distance from {side} wall (Δx)',
           ylabel='Height relative to initial surface (Δx)' if at_surface else 'Height above floor (Δx)')
    ax.set_title(title, loc='left', weight='bold', pad=9, size=14)
    ax.axvspan(xlim[0], 0, color='#e1e7ea', lw=0, zorder=0)
    ax.axvline(0, color='#263e4a', lw=1.1)
    if not at_surface:
        ax.axhspan(ylim[0], 0, color='#e1e7ea', lw=0, zorder=0)
        ax.axhline(0, color='#263e4a', lw=1.1)
    ax.figure.canvas.draw()
    points_per_spacing = ax.bbox.width / (xlim[1] - xlim[0]) * 72 / ax.figure.dpi
    options = PlottingOptions(markerSize=(.34 * points_per_spacing)**2, showColorBar=False)
    cloud = None

    def samples(xy, width, surface_height, speed):
        inward = xy[:, 0] if side == 'left' else width - xy[:, 0]
        y = xy[:, 1] - surface_height if at_surface else xy[:, 1]
        visible = (xlim[0] <= inward) & (inward <= xlim[1]) & (ylim[0] <= y) & (y <= ylim[1])
        local = np.column_stack((inward[visible], y[visible]))
        return SimpleNamespace(positions=torch.from_numpy(local), quantities=torch.from_numpy(speed[visible]))

    def update(points, norm):
        nonlocal cloud
        cloud = updateScatterVisualize(cloud, ax.figure, ax, points, None, options,
                                       precomputedQs=points.quantities, precomputedNorm=norm)
        if cloud[0] is not None:
            cloud[0].set_linewidth(0)

    return samples, update


def render(collection, output):
    frames = ElementTree.parse(collection).findall('Collection/DataSet')
    if not frames:
        raise ValueError(f'Empty particle collection {collection}')
    first = pv.read(collection.parent / frames[0].get('file'))
    meta = json.loads(first.field_data['metadata'][0])
    lower, upper, dx = np.asarray(meta['lower']), np.asarray(meta['upper']), meta['dx']
    width = (upper[0] - lower[0]) / dx
    surface_height = (meta.get('surface', float(first.points[:, 1].max())) - lower[1]) / dx

    output.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.4, 8.64), dpi=125)
    fig.text(.075, .943, 'Fluid speed at the tank walls', size=22, weight='bold')
    time = fig.text(.924, .946, '', size=15, ha='right')
    norm = Normalize(vmin=0., vmax=1.)
    mappable = ScalarMappable(norm=norm, cmap='viridis')
    bar = fig.colorbar(mappable, cax=fig.add_axes([.075, .882, .43, .016]), orientation='horizontal')
    bar.ax.tick_params(labelsize=10)
    range_label = fig.text(.53, .882, '', size=12)

    views = []
    for rect, title, side, at_surface in (
        ((.075, .502, .39, .315), 'Left waterline', 'left', True),
        ((.535, .502, .39, .315), 'Right waterline', 'right', True),
        ((.075, .084, .39, .315), 'Lower left corner', 'left', False),
        ((.535, .084, .39, .315), 'Lower right corner', 'right', False),
    ):
        views.append(particle_view(fig.add_axes(rect), title, side, at_surface))

    with TemporaryDirectory(dir=output) as scratch:
        for index, entry in enumerate(frames):
            mesh = first if index == 0 else pv.read(collection.parent / entry.get('file'))
            xy = (mesh.points[:, :2] - lower) / dx
            speed = np.linalg.norm(mesh['velocity'], axis=1)
            panels = [sample(xy, width, surface_height, speed) for sample, _ in views]
            visible_speed = torch.cat([points.quantities for points in panels]).numpy()
            visible_speed = visible_speed[np.isfinite(visible_speed)]
            limit = max(1e-6, float(np.quantile(visible_speed, .99))) if len(visible_speed) else 1e-6
            norm.vmax = limit
            for (_, update), points in zip(views, panels, strict=True):
                update(points, norm)
            updateColorBar(bar, mappable)
            ticks = np.linspace(0., limit, 5)
            bar.set_ticks(ticks, labels=[f'{v:.3g}' for v in ticks])
            peak = float(visible_speed.max()) if len(visible_speed) else 0.
            range_label.set_text(f'Speed (m/s)   ·   Scale to visible 99th percentile   ·   Peak {peak:.3g}')
            time.set_text(f't = {float(entry.get("timestep")):.3f} s')
            frame = Path(scratch) / f'frame_{index:06d}.png'
            fig.savefig(frame, pil_kwargs={'compress_level': 1})
        copyfile(frame, output / 'detail.png')
        if not encodeFrames(scratch, str(output), framerate=24, gif=False, bitrate='15M'):
            raise RuntimeError('No tank detail movie was encoded')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection', type=Path, help='PVD with velocity and dx/lower/upper metadata')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.collection, args.output)
