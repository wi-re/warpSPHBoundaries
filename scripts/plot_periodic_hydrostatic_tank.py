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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--element', type=Path, help='Overlay an element-floor diagnostic')
    args = parser.parse_args()
    plot(args.directory, args.element)
