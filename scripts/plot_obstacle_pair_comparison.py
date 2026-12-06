"""Plot matched trajectories and the locations of the first element-wall crossings."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import torch
from warpSPH.cases import importCase
from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
from warpSPH.runner import RunConfiguration


def read_result(root, name, file):
    return json.loads((root / name / f'{file}.json').read_text())


def plot_history(root):
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 7.0), sharex=True, sharey='row',
                             layout='constrained')
    for col, (title, sampled, element) in enumerate((
            ('Two discs', 'default', 'elementDiscs'), ('Disc and square', 'circleBox', 'elementCircleBox'))):
        axes[0, col].set_title(title)
        for name, label, color in ((f'{sampled}-off', 'Sampled, impulse off', '#526b80'),
                                   (f'{element}-off', 'Elements, impulse off', '#b33c2d'),
                                   (f'{element}-impulse', 'Elements, impulse on', '#167267')):
            records = read_result(root, name, 'trajectory')
            t = [row['t'] for row in records]
            rho = [100 * (row['meanDensity'] - 1) for row in records]
            dx = read_result(root, name, 'summary')['dx']
            depth = [max(0.0, -row['minGap']) / dx for row in records]
            force = np.array([row['pressureReaction'] for row in records]) + np.array([
                row['viscousReaction'] for row in records])
            drag = force[:, :, 0].sum(axis=1)
            for axis, values in zip(axes[:, col], (rho, depth, drag), strict=True):
                axis.plot(t, values, label=label, color=color, lw=1.25)
                axis.grid(alpha=0.22)
            axes[-1, col].set_xlabel('Simulated time')
    for axis, label in zip(axes[:, 0], ('Mean density change (%)', 'Deepest penetration / Δx',
                                       'Total streamwise wall force'), strict=True):
        axis.set_ylabel(label)
    axes[0, 1].legend(loc='upper left', fontsize=8)
    fig.savefig(root / 'wake-comparison.png', dpi=180)
    plt.close(fig)


def plot_crossings(root):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.6), layout='constrained')
    case = importCase('obstaclePair')
    for axis, variant, title in zip(axes, ('elementDiscs', 'elementCircleBox'),
                                    ('Two discs', 'Disc and square'), strict=True):
        name = f'{variant}-off'
        first = read_result(root, name, 'summary')['firstCrossing']
        if first is None:
            continue
        frame = torch.load(root / name / 'first-crossing.pt', weights_only=True)
        spec = RunConfiguration(case=case.name, variant=variant).resolve(case)
        geometry = obstacleGeometry(SimpleNamespace(spec=spec, param=spec.param))
        for shape, size, (cx, cy) in geometry:
            patch = Circle((cx, cy), size) if shape == 'circle' else Rectangle(
                (cx - size, cy - size), 2 * size, 2 * size)
            patch.set(facecolor='#e8eef3', edgecolor='#293c51', linewidth=1.1)
            axis.add_patch(patch)
        fluid = frame['kinds'] == 0
        position = frame['positions'][fluid]
        crossing = torch.isin(frame['UIDs'][fluid], torch.tensor(first['uids']))
        axis.scatter(*position.T, c='#59758e', s=2.6, alpha=.30, linewidths=0)
        axis.scatter(*position[crossing].T, c='#c72d34', s=46, edgecolors='white', linewidths=.8,
                     zorder=3, label='First crossing')
        axis.set(xlim=(-.43, .38), ylim=(-.62, .62), aspect='equal', xlabel='x', ylabel='y',
                 title=f"{title} · step {first['step']}")
        axis.legend(loc='upper right', fontsize=8)
    fig.suptitle('First accepted crossings with impulse off')
    fig.savefig(root / 'first-crossings.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    root = parser.parse_args().results
    plot_history(root)
    plot_crossings(root)
