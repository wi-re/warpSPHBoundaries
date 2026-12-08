"""Plot the kinetic energy and triangle-outline crossings of matched periodic triangle runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import torch
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions, UniformColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(root, names=('analytic', 'sampled'), titles=('Analytic triangle', 'Sampled triangle')):
    root.mkdir(parents=True, exist_ok=True)
    receipts = [json.loads((root / n / 'summary.json').read_text()) for n in names]
    initial = receipts[0]['initial']
    if initial['fluid_position_hash'] != receipts[1]['initial']['fluid_position_hash']:
        raise ValueError('The two walls started on different fluid lattices')
    pressure_only = initial.get('pressure_only', False)
    if pressure_only != receipts[1]['initial'].get('pressure_only', False):
        raise ValueError('The two runs use different pressure experiments')
    velocity_x = initial.get('velocity_x', 1.)
    if velocity_x != receipts[1]['initial'].get('velocity_x', 1.):
        raise ValueError('The two runs have different initial velocities')
    random_speed = initial.get('random_speed')
    for key in ('random_speed', 'unit_velocity_hash'):
        if initial.get(key) != receipts[1]['initial'].get(key):
            raise ValueError(f'The initial noise fields differ in {key}')
    histories = [json.loads((root / n / 'trajectory.json').read_text()) for n in names]
    normalize = all(rows[0]['kinetic_energy'] > 0 for rows in histories)
    energy_label = 'Kinetic energy / initial' if normalize else 'Kinetic energy (J per unit depth)'
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout='constrained')
    for rows, label, color in zip(histories, titles, ('#ad4528', '#126381')):
        times = [r['t'] for r in rows]
        energy = [r['kinetic_energy'] for r in rows]
        if normalize:
            energy = [value / energy[0] for value in energy]
        for ax, values in zip(axes, (energy,
                                     [r['max_speed'] for r in rows],
                                     [max(0, -r['min_gap_dx']) for r in rows])):
            ax.plot(times, values, color=color, lw=1.1, label=label)
    for ax, ylabel in zip(axes, (energy_label, 'Max fluid speed (m/s)', 'Depth inside triangle outline (Δx)')):
        ax.set_ylabel(ylabel)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.18)
    if any(r['initial'].get('diverged') for r in receipts):
        for ax in axes[:2]:
            ax.set_yscale('log')
    if normalize:
        axes[0].axhline(1., ls=':', color='#656565', lw=.9)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel('Time (s)')
    title = 'Continuity and pressure only' if pressure_only else 'Periodic triangle decay'
    if random_speed is None:
        field = 'far-field ' if any(r['initial'].get('initial_ramp_width_m') for r in receipts) else ''
        title += f' · initial {field}$u_x$ = {velocity_x:g} m/s'
    else:
        title += f' · initial random peak speed {random_speed:g} m/s'
    fig.suptitle(title, weight='bold')
    fig.savefig(root / 'decay.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), dpi=130,
                             gridspec_kw={'height_ratios': [1.35, 1.]})
    fig.subplots_adjust(left=.065, right=.95, bottom=.12, top=.88, wspace=.15, hspace=.18)
    heading = fig.suptitle('', weight='bold', fontsize=17)
    fig.text(.065, .915, 'Red markers show fluid centres inside the exact triangle outline for either wall.')
    vertices = initial['vertices']
    for col, label in enumerate(titles):
        axes[0, col].set_title(label, weight='bold')
        for ax, limits in zip(axes[:, col], ((-1, 1, -1, 1), (-.42, .36, -.225, .225))):
            ax.set(xlim=limits[:2], ylim=limits[2:], aspect='equal')
            ax.add_patch(Polygon(vertices, facecolor='#e5e6e8', edgecolor='#303640', lw=1, zorder=0))
        axes[1, col].set_xlabel('x (m)')
    for ax in axes[:, 0]:
        ax.set_ylabel('y (m)')
    fig.canvas.draw()
    plots, marks, options = {}, {}, {}
    for ax in axes.flat:
        diameter = .62 * initial['dx'] * ax.bbox.width / (ax.get_xlim()[1] - ax.get_xlim()[0]) * 72 / fig.dpi
        options[ax] = PlottingOptions(markerSize=diameter**2, colorMap=UniformColorMap.viridis,
                                      vMin=0., vMax=2. if random_speed is None else 2 * random_speed,
                                      showColorBar=False)
        marks[ax] = ax.scatter([], [], s=diameter**2+4, color='#ed3651', zorder=4, linewidths=0)
    files = [{p.stem: p for p in (root / name / 'frames').glob('*.pt')} for name in names]
    strides = [r['initial'].get('frame_stride', 100) for r in receipts]
    keys = sorted(k for k in files[0].keys() & files[1].keys()
                  if all(int(k) % stride == 0 for stride in strides))
    with TemporaryDirectory(dir=root) as scratch:
        for index, key in enumerate(keys):
            pair = [torch.load(paths[key], map_location='cpu') for paths in files]
            if pair[0]['t'] != pair[1]['t']:
                raise ValueError('Snapshot times do not agree')
            heading.set_text(f"{title}     ·     t = {pair[0]['t']:.4f} s")
            for col, data in enumerate(pair):
                x, speed, inside = (data[k] for k in ('x', 'speed', 'inside'))
                for ax in axes[:, col]:
                    lo, hi = ax.get_xlim()
                    bottom, top = ax.get_ylim()
                    visible = (x[:, 0] >= lo) & (x[:, 0] <= hi) & (x[:, 1] >= bottom) & (x[:, 1] <= top)
                    particles = SimpleNamespace(positions=x[visible], quantities=speed[visible])
                    plots[ax] = updateScatterVisualize(plots.get(ax), fig, ax, particles, None, options[ax])
                    plots[ax][0].set_linewidth(0)
                    marks[ax].set_offsets(x[inside].numpy())
            if index == 0:
                fig.colorbar(plots[axes[0, 0]][0], cax=fig.add_axes([.35,.045,.32,.017]),
                             orientation='horizontal', extend='max', label='Speed (m/s)')
            fig.savefig(Path(scratch) / f'frame_{index:05d}.png', pil_kwargs={'compress_level': 1})
        if not encodeFrames(scratch, str(root / 'comparison'), framerate=24, gif=False):
            raise RuntimeError('Video encoding failed')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--runs', nargs=2, default=('analytic', 'sampled'),
                        help='Two run directories, absolute or relative to the output directory.')
    parser.add_argument('--labels', nargs=2, default=('Analytic triangle', 'Sampled triangle'))
    args = parser.parse_args()
    render(args.root.resolve(), args.runs, args.labels)
