"""Render native and corrected warpSPH dam-break velocities at the saved simulation times."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch

from compare_dambreak_velocities import wall_crossings
from plot_dambreak_velocities import CASES, draw_tank, paired_times, read_velocities
from run_dambreak import GEOMETRIES
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def save_held_frame(fig, directory, index, repeats):
    number = index*repeats
    path = Path(directory)/f'frame_{number:05d}.png'
    fig.savefig(path, dpi=100, pil_kwargs={'compress_level': 1})
    for repeat in range(1, repeats):
        os.link(path, Path(directory)/f'frame_{number+repeat:05d}.png')


def render(case, native, trajectories, output):
    parameters = {p.attrib['key']: p.attrib['value'] for p in
                  ET.parse(native/'DamBreak.xml').iter('parameter')}
    if (parameters['Boundary'], parameters['SlipMode'], parameters['Shifting']) != ('2', '3', '0'):
        raise ValueError('This comparison requires free-slip mDBC2 with ordinary shifting off')
    contact = bool(int(parameters['NoPenetration']))
    for arm in ('matched', 'refit-floor'):
        options = json.loads((trajectories/arm/'caseSpec.json').read_text())['schemeOverrides']
        if options['mdbcNoPenShiftMode'] != ('finalize' if contact else 'off'):
            raise ValueError(f'{arm} and DualSPHysics use different no-penetration settings')
    parts, times = paired_times(trajectories)
    np.testing.assert_allclose(np.diff(times), .05, rtol=0., atol=.0002)
    frames = [read_velocities(native, trajectories, part) for part in parts]
    width, height = GEOMETRIES[case][:2]
    closed = case == 'martin-moyce'
    norm = Normalize(0., 6.)
    ink = '#162f40'
    ring_color = '#d34535'
    options = [PlottingOptions(markerSize=size, showColorBar=False, colorMap=ColorMap.viridis)
               for size in (3.0, 5.0)]
    names = ('DualSPHysics CPU', 'warpSPH · rational density step', 'warpSPH · midpoint density addition')
    upper = ((-.045*width, width*1.045), (-.08*height, 1.08*height))
    if closed:
        lower = ((width-.80, width+.10), (-.06, .72))
        second_view = 'Downstream wall at first impact'
    else:
        lower = ((width-1.05, width+.15), (-.05, height+.05))
        second_view = 'Impact wall detail'
        # The full tank view must include every recorded particle in the open tank.
        for frame in frames:
            for xy, _ in frame:
                np.testing.assert_array_less((upper[0][0], upper[1][0]), xy.min(axis=0))
                np.testing.assert_array_less(xy.max(axis=0), (upper[0][1], upper[1][1]))

    fig = plt.figure(figsize=(16., 9.), dpi=100, facecolor='white')
    fig.text(.048, .943, f'{CASES[case]} dam break', fontsize=25, weight='bold', color=ink)
    fig.text(.048, .901, f'Free-slip mDBC2 walls  ·  Shifting off  ·  No-penetration {"on" if contact else "off"}' + ('  ·  Spacing 15.625 mm' if closed else ''),
             fontsize=13, color=ink)
    clock = fig.text(.96, .945, '', ha='right', fontsize=20, color=ink, family='DejaVu Sans Mono')
    fig.text(.96, .903, 'Snapshots every 0.05 s  ·  0.25× speed', ha='right', fontsize=13, color=ink)
    detail_label = fig.text(.048, .439, second_view, fontsize=14, weight='bold', color=ink)
    fig.text(.399, .057, '○', color=ring_color, fontsize=18, va='center')
    fig.text(.418, .057, 'Centre outside a physical wall', color=ink, fontsize=12, va='center')
    fig.text(.96, .057, 'Arrows in tank view show velocity over 0.04 s', color=ink,
             fontsize=12, va='center', ha='right')
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'),
                       cax=fig.add_axes([.049, .055, .275, .014]), orientation='horizontal', extend='max')
    bar.set_ticks(np.arange(7))
    bar.ax.tick_params(labelsize=9)
    fig.text(.049, .079, 'Fluid speed (m/s)', color=ink, fontsize=11)
    columns = []
    for i, name in enumerate(names):
        left = .046 + i*.321
        fig.text(left, .852, name, fontsize=15, weight='bold', color=ink)
        stats = fig.text(left, .820, '', fontsize=11, color=ink)
        views = []
        for j, ((xlim, zlim), bottom, panel_height) in enumerate(((upper, .510, .283), (lower, .141, .271))):
            ax = fig.add_axes([left, bottom, .283, panel_height], facecolor='#f4f7f8')
            draw_tank(ax, case)
            ax.set(xlim=xlim, ylim=zlim, aspect='equal')
            ax.tick_params(labelsize=9, colors=ink, length=3)
            ax.set_xlabel('x (m)', fontsize=9, color=ink, labelpad=1)
            if i == 0:
                ax.set_ylabel('z (m)', fontsize=10, color=ink, labelpad=2)
            for spine in ax.spines.values():
                spine.set_color('#b4c2c8')
            rings = ax.scatter([], [], s=18 if j == 0 else 24, facecolors='none',
                               edgecolors=ring_color, linewidths=.8, zorder=4)
            views.append(dict(ax=ax, rings=rings, cloud=None, arrows=None))
        columns.append((stats, views))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        for i, (time, frame) in enumerate(zip(times, frames, strict=True)):
            clock.set_text(f't = {time:.3f} s')
            if closed:
                if time < 1.0:
                    detail, limits = 'Downstream wall at first impact', lower
                elif time < 1.70:
                    detail, limits = 'Lid during the first run-up', ((width-1.0, width+.08), (height-.50, height+.12))
                else:
                    detail, limits = 'Upstream wall and floor during the return flow', ((-.12, .95), (-.10, .55))
                detail_label.set_text(detail)
            for (stats, views), (position, velocity) in zip(columns, frame, strict=True):
                depth, _ = wall_crossings(position, case)
                outside = depth > 0
                if closed:
                    views[1]['ax'].set(xlim=limits[0], ylim=limits[1])
                    stats.set_text(f'{outside.sum()} outside   ·   {(depth > .015625).sum()} beyond 1 spacing   ·   {len(frames[0][0][0])-len(position)} removed')
                else:
                    stats.set_text(f'{len(position):,} retained   ·   {outside.sum()} outside')
                speed = np.linalg.norm(velocity, axis=1)
                state = SimpleNamespace(positions=torch.from_numpy(position), quantities=None)
                for j, view in enumerate(views):
                    ax = view['ax']
                    view['cloud'] = updateScatterVisualize(view['cloud'], fig, ax, state, None, options[j],
                                                          precomputedQs=speed, precomputedNorm=norm)
                    view['cloud'][0].set_linewidth(0)
                    view['rings'].set_offsets(position[outside])
                    if j == 0:
                        if view['arrows'] is not None:
                            view['arrows'].remove()
                        # One physical velocity vector per occupied cell, at its particle.
                        _, picks = np.unique(np.floor(position/(width*.042)), axis=0, return_index=True)
                        fast = picks[speed[picks] > .15]
                        view['arrows'] = None
                        if len(fast):
                            view['arrows'] = ax.quiver(*position[fast].T, *(velocity[fast]*.04).T,
                                angles='xy', scale_units='xy', scale=1, width=.0027, color=ink,
                                headwidth=4, headlength=4.5, zorder=3)
            save_held_frame(fig, temp, i, 5)
        mp4 = encodeFrames(temp, framerate=25, fps=25, bitrate='6M', gif=False)
        if mp4 is None:
            raise RuntimeError('The video encoder produced no MP4')
        shutil.copyfile(mp4, output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    for name in ('native', 'trajectories', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.case, args.native, args.trajectories, args.output)
