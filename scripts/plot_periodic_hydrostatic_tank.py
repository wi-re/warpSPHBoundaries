"""Plot the open hydrostatic tank's sampled-wall trajectory."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot(directory):
    report = json.loads((directory / 'summary.json').read_text())
    rows = json.loads((directory / 'trajectory.json').read_text())
    state = torch.load(directory / 'sampled-final.pt', weights_only=True)
    initial = report['initial']
    floor, surface, dx = (initial[key] for key in ('floor', 'surface', 'dx'))
    pressure_scale = initial['reference_density'] * initial['gravity']
    y = state['positions'][:, 1].numpy()
    p = state['pressures'].numpy()
    time = [row['t'] for row in rows]

    fig, (profile, speeds, height) = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
    fig.suptitle('Open hydrostatic tank with sampled walls and periodic x', fontweight='bold')
    edges = np.arange(floor, surface + dx, dx)
    bins = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    counts = np.bincount(bins, minlength=len(edges) - 1)
    valid = counts > 0
    average_y = np.bincount(bins, weights=y, minlength=len(counts))[valid] / counts[valid]
    average_p = np.bincount(bins, weights=p, minlength=len(counts))[valid] / counts[valid]
    profile.plot(pressure_scale * (surface - edges), edges - floor, color='#455461', linestyle='--',
                 label='Initial hydrostatic profile')
    profile.plot(average_p, average_y - floor, '.', color='#236c82', label=f"At t = {rows[-1]['t']:.2f}")
    profile.set(xlabel='Pressure', ylabel='Height above floor', title='Pressure by depth')
    profile.legend(frameon=False, fontsize=8)

    speeds.plot(time, [row['maxVelocity'] for row in rows], color='#a93e33', label='Peak')
    speeds.plot(time, [row['rms_velocity'] for row in rows], color='#236c82', label='RMS')
    speeds.set(xlabel='Simulated time', ylabel='Speed', title='Motion from rest')
    speeds.legend(frameon=False, fontsize=8)

    lower = [(row['surface_min'] - surface) / dx for row in rows]
    upper = [(row['surface_max'] - surface) / dx for row in rows]
    average = [(row['surface_mean'] - surface) / dx for row in rows]
    height.fill_between(time, lower, upper, color='#236c82', alpha=.22, label='Min to max')
    height.plot(time, average, color='#236c82', label='Mean')
    height.set(xlabel='Simulated time', ylabel='Top-row height change / Δx', title='Free-surface motion')
    height.legend(frameon=False, fontsize=8)
    height.axhline(0, color='#455461', linewidth=.7)
    for axis in (profile, speeds, height):
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.savefig(directory / 'hydrostatic-response.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    plot(parser.parse_args().directory)
