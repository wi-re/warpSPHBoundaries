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

    profile.plot(pressure_scale * (surface - edges), edges - floor, color='#455461', linestyle='--',
                 label='Initial hydrostatic profile')
    for label, color, path, state_name in datasets:
        rows = json.loads((path / 'trajectory.json').read_text())
        state = torch.load(path / state_name, weights_only=True)
        mean_y, mean_p = pressure_profile(state, edges)
        time = [row['t'] for row in rows]
        profile.plot(mean_p, mean_y - floor, '.', color=color,
                     label=f"{label} at t={time[-1]:.2f}")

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
        speeds.set_title('Solid gives peak speed and dashed gives RMS')
        clearance.set(xlabel='Simulated time', ylabel='Minimum signed gap / Δx', title='Floor clearance')
        clearance.axhline(0, color='#455461', linewidth=.7)

    for axis in fig.axes:
        axis.legend(frameon=False, fontsize=8)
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

    fig, ((before, after), (profile, balance)) = plt.subplots(
        2, 2, figsize=(11, 7.3), layout='constrained')
    fig.suptitle('Free-surface close-up and initial hydrostatic force balance', fontweight='bold')
    for axis, points, title in ((before, start, 'Initial free surface'), (after, final, 'Free surface at t=2')):
        positions = points / dx
        visible = (positions[:, 0].abs() < 8.6) & (positions[:, 1] >= surface / dx - 3.1)
        for rows, color, caption in ((~top, '#496679', 'Fluid below'), (top, '#c0412e', 'Top row')):
            axis.scatter(*positions[visible & rows].T.numpy(), color=color, s=19, linewidths=0, label=caption)
        axis.set(title=title, xlabel='Horizontal offset / Δx', ylabel='Height / Δx',
                 xlim=(-9, 9), ylim=(surface / dx - 3.6, surface / dx + 1.1))
        axis.set_aspect('equal')
    before.legend(loc='upper right', ncols=2, fontsize=8, frameon=False)

    for label, color, name in (('Sampled wall', '#236c82', 'sampled'),
                               ('Element floor', '#a93e33', 'element-diagnostic')):
        stage = stages[name]
        y, rows = np.unique(stage['positions'][:, 1].numpy(), return_inverse=True)
        acceleration = stage['total_acceleration'][:, 1].numpy()
        mean = np.bincount(rows, weights=acceleration) / np.bincount(rows)
        profile.plot((y - floor) / dx, mean, '.-', color=color, label=label, lw=1)
    profile.axhline(0, linewidth=.6, color='#566670')
    profile.set(title='First RHS at rest', xlabel='Height above floor / Δx', ylabel='Vertical acceleration')
    profile.legend(frameon=False, fontsize=8, loc='lower center')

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
    balance.set(title='Nearest element-floor row', xlabel='Contribution to vertical acceleration',
                xlim=(min(constant, affine) * 1.23, .25))
    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.savefig(directory / 'surface-and-first-kick.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--element', type=Path, help='Overlay an element-floor diagnostic')
    parser.add_argument('--first-kick', type=Path, help='Plot first-kick records alongside the element run')
    args = parser.parse_args()
    if args.first_kick is None:
        plot(args.directory, args.element)
    elif args.element is not None:
        plot_first_kick(args.first_kick, args.element)
    else:
        parser.error('--first-kick requires --element')
