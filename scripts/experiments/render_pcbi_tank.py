"""Render a recorded tank VTK collection at native resolution with fixed physical views."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pyvista as pv
import torch

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlotScaling, PlottingOptions, UniformColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(collection, receipt, destination, *, onset=False):
    initial = receipt['initial']
    dx, floor, surface = (initial[key] for key in ('dx', 'floor', 'surface'))
    frames = ET.parse(collection).findall('./Collection/DataSet')
    first = pv.read(collection.parent / frames[0].get('file'))
    domain = json.loads(first.field_data['metadata'][0])['domain']
    x_range = domain['min'][0], domain['max'][0]
    centre = sum(x_range) / 2
    zoom_x = centre - 20 * dx, centre + 20 * dx
    floor_x = zoom_x
    period = x_range[1] - x_range[0]
    if onset:
        event = receipt['first_crossing']
        floor_centre = event['x'][0]
        floor_x = floor_centre - 20*dx, floor_centre + 20*dx
        frames = [f for f in frames if float(f.get('timestep')) >= event['t'] - .30]
    whole = receipt['pressure_model'] == 'Reconstructed gradient throughout'
    wide_speed = whole or onset or receipt.get('diverged', False)
    fig = plt.figure(figsize=(16, 9), dpi=120)
    title = 'Hydrostatic tank   /   ' + ('whole-tank reconstruction' if whole else 'floor-only reconstruction')
    if initial.get('shifting'):
        title += '   /   ' + ('integrated floor shift' if receipt.get('integrated_shift') else 'projected floor shift')
    fig.text(.065, .951, title, fontsize=21, weight='bold')
    status = fig.text(.065, .915, '', fontsize=14, family='monospace')
    axes = []
    for rect, title, xlim, ylim in (
        ((.06, .465, .83, .395), 'Tank overview', x_range, (floor - 3 * dx, surface + 4 * dx)),
        ((.06, .081, .392, .268), 'Floor close-up', floor_x, (floor - 2 * dx, floor + 11 * dx)),
        ((.50, .081, .392, .268), 'Free-surface close-up', zoom_x, (surface - 10 * dx, surface + 3 * dx)),
    ):
        ax = fig.add_axes(rect, xlim=xlim, ylim=ylim, aspect='equal')
        ax.set_title(title, loc='left', weight='bold', fontsize=13)
        ax.set(xlabel='x (m)', ylabel='y (m)')
        if ylim[0] < floor:
            ax.axhspan(ylim[0], floor, color='#e6e8eb', zorder=0)
            ax.axhline(floor, color='#343b43', lw=.9, zorder=1)
        axes.append(ax)
    for closeup in axes[1:]:
        lo, hi = closeup.get_ylim()
        left, right = closeup.get_xlim()
        # A zoom straddling the periodic seam appears at both ends of the overview.
        for offset in (-period, 0., period):
            if left + offset < x_range[1] and right + offset > x_range[0]:
                axes[0].add_patch(Rectangle((left + offset, lo), right-left, hi-lo, fill=False,
                                            linestyle='--', edgecolor='#a2462b', linewidth=1.1, zorder=5))
    fig.canvas.draw()
    options = []
    for i, ax in enumerate(axes):
        # A marker is 60% of the initial lattice spacing in each physical view.
        diameter = .60 * dx * ax.bbox.width / np.diff(ax.get_xlim())[0] * 72 / fig.dpi
        opts = PlottingOptions(markerSize=diameter**2, showColorBar=False, vMin=.995, vMax=1.015)
        if i:
            opts.colorMap = UniformColorMap.plasma
            opts.vMin, opts.vMax = 0., .15
            if wide_speed:
                peak = receipt['peak_speed']['maxVelocity']
                opts.vMax = 4000. if whole else 10.**np.ceil(np.log10(max(1., peak)))
                opts.quantityScaling, opts.quantityLogThreshold = PlotScaling.SymmetricLog, .01
        options.append(opts)
    destination.mkdir(parents=True, exist_ok=True)
    plots = [None] * len(axes)
    with TemporaryDirectory(dir=destination) as scratch:
        for index, frame in enumerate(frames):
            mesh = pv.read(collection.parent / frame.get('file'))
            t = float(frame.get('timestep'))
            xy = torch.from_numpy(np.asarray(mesh.points[:, :2]))
            density = torch.from_numpy(np.asarray(mesh['density']))
            speed = torch.from_numpy(np.linalg.norm(mesh['velocity'], axis=1))
            for i, ax in enumerate(axes):
                positions = xy
                if onset and i == 1:
                    positions = xy.clone()
                    positions[:, 0] = floor_centre + (xy[:, 0]-floor_centre+period/2).remainder(period)-period/2
                points = SimpleNamespace(positions=positions, quantities=speed if i else density)
                plots[i] = updateScatterVisualize(plots[i], fig, ax, points, None, options[i])
                plots[i][0].set_linewidth(0)
            if index == 0:
                for i, bottom, height, label, extend in ((0, .515, .29, 'Density (kg/m³)', 'both'),
                                                       (1, .092, .24, 'Speed (m/s)', 'max')):
                    bar = fig.colorbar(plots[i][0], cax=fig.add_axes([.912, bottom, .012, height]), extend=extend)
                    bar.set_label(label)
            crossed = int((xy[:, 1] < floor).sum())
            status.set_text(f't = {t:8.5f} s      Max speed {float(speed.max()):9.4f} m/s      Below floor {crossed:3d} / {len(xy)}')
            filename = Path(scratch) / f'frame_{index:05d}.png'
            fig.savefig(filename, pil_kwargs={'compress_level': 1})
            if index == len(frames) - 1:
                copyfile(filename, destination / 'final.png')
        if encodeFrames(scratch, str(destination), framerate=8 if onset else 25, bitrate='20M', gif=False) is None:
            raise RuntimeError('The tank video was not encoded')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection', type=Path, help='tank.pvd from --export-interval')
    parser.add_argument('receipt', type=Path, help='summary.json from the corresponding run')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--onset', action='store_true',
                        help='Slow the replay and centre the floor view on the first recorded crossing, starting 0.3 s before it.')
    args = parser.parse_args()
    render(args.collection, json.loads(args.receipt.read_text()), args.destination, onset=args.onset)
