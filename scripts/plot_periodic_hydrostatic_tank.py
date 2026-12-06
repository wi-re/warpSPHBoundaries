"""Plot the periodic hydrostatic tank and compare the element-floor diagnostic."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def pressure_profile(state, edges):
    y = state['positions'][:, 1].numpy()
    p = state['pressures'].numpy()
    bins = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    counts = np.bincount(bins, minlength=len(edges) - 1)
    valid = counts > 0
    mean_y = np.bincount(bins, weights=y, minlength=len(counts))[valid] / counts[valid]
    mean_p = np.bincount(bins, weights=p, minlength=len(counts))[valid] / counts[valid]
    return mean_y, mean_p


def plot(directory, element=None):
    report = json.loads((directory / 'summary.json').read_text())
    initial = report['initial']
    floor, surface, dx = (initial[key] for key in ('floor', 'surface', 'dx'))
    pressure_scale = initial['reference_density'] * initial['gravity']
    edges = np.arange(floor, surface + dx, dx)
    datasets = [('Sampled wall', '#236c82', directory, 'sampled-final.pt')]
    if element is None:
        fig, (profile, speeds, height) = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
        fig.suptitle('Open hydrostatic tank with sampled walls and periodic x', fontweight='bold')
        output = directory / 'hydrostatic-response.png'
    else:
        fig, ((profile, speeds), (height, clearance)) = plt.subplots(2, 2, figsize=(11, 7.2),
                                                                     layout='constrained')
        fig.suptitle('Open hydrostatic tank · element diagnostic and sampled control', fontweight='bold')
        datasets.append(('Element floor', '#a93e33', element, 'element-final.pt'))
        output = element / 'hydrostatic-comparison.png'

    profile.plot(pressure_scale * (surface - edges), edges - floor, color='#455461',
                 linestyle='--', label='Initial hydrostatic profile')
    for label, color, path, state_name in datasets:
        rows = json.loads((path / 'trajectory.json').read_text())
        state = torch.load(path / state_name, weights_only=True)
        mean_y, mean_p = pressure_profile(state, edges)
        time = [row['t'] for row in rows]
        marker = 'D' if state_name == 'element-final.pt' else 'o'
        profile.plot(mean_p, mean_y - floor, linestyle='none', marker=marker, markersize=4.2,
                     markerfacecolor='white' if marker == 'D' else color, markeredgecolor=color,
                     label=label if element else f"At t = {time[-1]:.2f}")

        peak_color = '#a93e33' if element is None else color
        speeds.plot(time, [row['maxVelocity'] for row in rows], color=peak_color,
                    label='Peak' if element is None else label)
        speeds.plot(time, [row['rms_velocity'] for row in rows], color=color,
                    linestyle='-' if element is None else '--', label='RMS' if element is None else None)

        lower = [(row['surface_min'] - surface) / dx for row in rows]
        upper = [(row['surface_max'] - surface) / dx for row in rows]
        average = [(row['surface_mean'] - surface) / dx for row in rows]
        height.fill_between(time, lower, upper, color=color, alpha=.19,
                            label='Min to max' if element is None else None)
        height.plot(time, average, color=color, label='Mean' if element is None else label)
        if element is not None:
            clearance.plot(time, [row['floor_gap'] / dx for row in rows], color=color, label=label)

    profile.set(xlabel='Pressure', ylabel='Height above floor', title='Pressure by depth')
    speeds.set(xlabel='Simulated time', ylabel='Speed', title='Motion from rest')
    height.set(xlabel='Simulated time', ylabel='Top-row height change / Δx', title='Free-surface motion')
    height.axhline(0, color='#455461', linewidth=.7)
    if element is not None:
        profile.set_title('Final pressure by depth')
        speeds.set_title('Speed · solid peak, dashed RMS')
        height.set_title('Free-surface height · mean and range')
        clearance.set(xlabel='Simulated time', ylabel='Minimum signed gap / Δx', title='Floor clearance')
        clearance.axhline(0, color='#455461', linewidth=.7)
        handles, labels = profile.get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=9, ncols=3, markerscale=1.4,
                   loc='outside lower center')
    else:
        for axis in fig.axes:
            axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), frameon=False,
                        fontsize=8, ncols=2, markerscale=1.35)

    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def plot_first_kick(directory, element):
    stages = {}
    for name in ('sampled', 'element-diagnostic'):
        stages[name] = torch.load(directory / name / 'first-kick.pt', weights_only=True)[0]

    fluid = stages['element-diagnostic']
    initial = json.loads((element / 'summary.json').read_text())['initial']
    dx, floor, surface = (initial[key] for key in ('dx', 'floor', 'surface'))
    final = torch.load(element / 'element-final.pt', weights_only=True)['positions']
    start = fluid['positions']
    top = start[:, 1] == surface

    fig, axes = plt.subplot_mosaic(
        [['before', 'after'], ['surface_key', 'surface_key'],
         ['profile', 'balance'], ['force_key', 'force_key']],
        height_ratios=(1, .16, 1.65, .16), figsize=(11, 6.6), layout='constrained')
    before, after = axes['before'], axes['after']
    profile, balance = axes['profile'], axes['balance']
    fig.suptitle('Open hydrostatic tank', x=.02, ha='left', fontweight='bold')
    particle_style = (
        (~top, 'o', '#315b75', '#315b75', 27, 'Fluid below'),
        (top, 'D', 'none', '#af4c24', 49, 'Free-surface row'),
    )
    for axis, points, title in ((before, start, 'Free surface at startup'),
                                (after, final, 'Free surface at t = 2')):
        positions = points / dx
        visible = (positions[:, 0].abs() < 8.6) & (positions[:, 1] >= surface / dx - 3.1)
        for rows, marker, fill, edge, size, caption in particle_style:
            axis.scatter(*positions[visible & rows].T.numpy(), marker=marker, s=size,
                         facecolors=fill, edgecolors=edge, linewidths=1.25, label=caption)
        axis.set(title=title, xlabel='Horizontal offset / Δx', ylabel='Height / Δx',
                 xlim=(-9, 9), ylim=(surface / dx - 3.6, surface / dx + .65),
                 xticks=(-8, -4, 0, 4, 8), yticks=(-3, -2, -1, 0))

    force_style = (
        ('Sampled wall', '#315b75', 'o', '-', '#315b75', 'sampled'),
        ('Element floor', '#af4c24', 'D', '--', 'white', 'element-diagnostic'),
    )
    for label, color, marker, line, fill, name in force_style:
        stage = stages[name]
        y, rows = np.unique(stage['positions'][:, 1].numpy(), return_inverse=True)
        acceleration = stage['total_acceleration'][:, 1].numpy()
        mean = np.bincount(rows, weights=acceleration) / np.bincount(rows)
        gap = (y - floor) / dx
        near = gap <= 4.5
        profile.plot(gap[near], mean[near], color=color, label=label, linestyle=line, marker=marker,
                     markerfacecolor=fill, markeredgewidth=1.4, markersize=6, linewidth=1.4)
    profile.axhline(0, linewidth=.6, color='#566670')
    profile.axvline(4, linewidth=.7, color='#71808d', linestyle=':')
    profile.set(title='Initial acceleration near the floor', xlabel='Height above floor / Δx',
                ylabel='Vertical acceleration (m/s²)', xlim=(0., 4.8), xticks=(0, 1, 2, 3, 4))

    first = (fluid['positions'][:, 1] - floor) < dx
    total = float(fluid['total_acceleration'][first, 1].mean())
    constant = float((fluid['uniform_pressure_acceleration'][first, 1] * fluid['pressure'][first]).mean())
    reference = (directory / 'maple.log').read_text()
    affine = -float(next(line.split(' = ')[1] for line in reference.splitlines()
                         if line.startswith('vertical affine pressure acceleration = ')))
    titles = ('Constant-pressure residual', 'Missing affine pressure', 'Remaining residual')
    bars = balance.barh(titles, (constant, affine, total - constant - affine),
                        color=('#9d472f', '#c18148', '#677d89'))
    balance.bar_label(bars, fmt='%.2f', padding=3)
    balance.invert_yaxis()
    balance.set(title='Pressure imbalance in the first element-floor row',
                xlabel='Vertical acceleration contribution (m/s²)',
                xlim=(min(constant, affine) * 1.23, .25))
    for axis in (before, after, profile, balance):
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
        axis.spines[['top', 'right']].set_visible(False)
    for key, panel in (('surface_key', before), ('force_key', profile)):
        axes[key].axis('off')
        axes[key].legend(*panel.get_legend_handles_labels(), loc='center', ncols=2,
                         frameon=False, fontsize=9, markerscale=1.28)
    fig.savefig(directory / 'surface-and-first-kick.png', dpi=175)
    plt.close(fig)


def plot_floor_offset(directory):
    offset = directory / 'floor-offset'
    datasets = (
        ('Sampled wall', '#315b75', 'o', '-', directory / 'first-kick' / 'sampled',
         directory / 'open-top-sampled'),
        ('Analytic floor at original height', '#af4c24', 'D', '--', directory / 'first-kick' / 'element-diagnostic',
         directory / 'open-top-element'),
        ('Analytic floor lowered by 0.01984 Δx', '#24745e', 's', '-.', offset / 'inset-first-step',
         offset / 'inset-t2'),
    )
    initial = json.loads((offset / 'inset-t2' / 'summary.json').read_text())['initial']
    pressure_drop = initial['reference_density'] * initial['gravity'] * initial['depth']
    fig, (force, speed, pressure) = plt.subplots(1, 3, figsize=(12.6, 4.3), layout='constrained')
    fig.suptitle('Hydrostatic tank at two analytic floor heights', fontweight='bold')

    for label, color, marker, line, first_step, trajectory in datasets:
        stage = torch.load(first_step / 'first-kick.pt', weights_only=True)[0]
        y = stage['positions'][:, 1]
        levels = torch.unique(y)[:4]
        gaps = (levels - initial['authored_floor']) / initial['dx']
        acceleration = [stage['total_acceleration'][y == level, 1].double().mean().item() for level in levels]
        force.plot(gaps, acceleration, marker=marker, linestyle=line, color=color, label=label,
                   markersize=7, markerfacecolor='white', markeredgewidth=1.4)

        rows = json.loads((trajectory / 'trajectory.json').read_text())
        time = [row['t'] for row in rows]
        speed.plot(time, [row['rms_velocity'] for row in rows], linestyle=line, color=color)
        pressure.plot(time, [100 * row['pressure_rmse'] / pressure_drop for row in rows],
                      linestyle=line, color=color)

    force.set(title='Initial acceleration near the floor', xlabel='Height above original floor / Δx',
              ylabel='Vertical acceleration (m/s²)', xticks=(.5, 1.5, 2.5, 3.5))
    force.axhline(0., linewidth=.7, color='#455461')
    speed.set(title='Motion in the tank', xlabel='Time (s)', ylabel='RMS speed (m/s)', xlim=(0, 2))
    pressure.set(title='Error in hydrostatic pressure', xlabel='Time (s)',
                 ylabel='RMS error (% of hydrostatic pressure drop)', xlim=(0, 2))
    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.legend(*force.get_legend_handles_labels(), loc='outside lower center', frameon=False, ncols=3)
    fig.savefig(offset / 'comparison.png', dpi=175)
    plt.close(fig)


def plot_surface_cutoff(directory):
    initial = json.loads((directory / 'cutoff' / 'summary.json').read_text())['initial']
    cutoff = initial['surface_cutoff_y']
    fig, (flags, force) = plt.subplots(1, 2, figsize=(9, 4.6), layout='constrained')
    fig.suptitle('Hydrostatic tank at the first force evaluation', fontweight='bold')
    comparisons = (('control', 'Default detector', '#315b75', 'o', 5, '-'),
                   ('cutoff', f'Clear flags below y = {cutoff:g}', '#af4c24', 's', 8, '--'))
    for name, label, color, marker, size, line in comparisons:
        stage = torch.load(directory / name / 'first-kick.pt', weights_only=True)[0]
        y, rows = np.unique(stage['positions'][:, 1].numpy(), return_inverse=True)
        counts = np.bincount(rows, weights=stage['surface'].numpy())
        edges = np.append(y - initial['dx'] / 2, y[-1] + initial['dx'] / 2)
        flags.stairs(counts, edges, orientation='horizontal', baseline=None, color=color, linestyle=line)
        mean = np.bincount(rows, weights=stage['total_acceleration'][:, 1].numpy()) / np.bincount(rows)
        gap = (y[:4] - initial['floor']) / initial['dx']
        force.plot(gap, mean[:4], color=color, linestyle=line, marker=marker, markersize=size,
                   markerfacecolor=color if name == 'control' else 'none', label=label)

    flags.axhline(cutoff, linewidth=.75, color='#8a949c')
    flags.set(title='Particles flagged as free surface', xlabel='Flagged particles per row',
              ylabel='Height y', xticks=(0, 128, 256), ylim=(-1.03, .04))
    force.axhline(0, linewidth=.75, color='#8a949c')
    force.set(title='Acceleration near the floor', xlabel='Height above floor / Δx',
              ylabel='Vertical acceleration (m/s²)', xticks=(.5, 1.5, 2.5, 3.5))
    for axis in (flags, force):
        axis.grid(alpha=.22)
        axis.set_axisbelow(True)
    fig.legend(*force.get_legend_handles_labels(), loc='outside lower center', frameon=False, ncols=2)
    fig.savefig(directory / 'comparison.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--element', type=Path, help='Overlay an element-floor diagnostic')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--first-kick', type=Path, help='Plot first-kick records alongside the element run')
    mode.add_argument('--floor-offset', action='store_true', help='Compare both analytic floor positions with the sampled wall')
    mode.add_argument('--surface-cutoff', action='store_true', help='Plot the one-step surface cutoff comparison')
    args = parser.parse_args()
    if args.floor_offset:
        plot_floor_offset(args.directory)
    elif args.surface_cutoff:
        plot_surface_cutoff(args.directory)
    elif args.first_kick is None:
        plot(args.directory, args.element)
    elif args.element is not None:
        plot_first_kick(args.first_kick, args.element)
    else:
        parser.error('--first-kick requires --element')
