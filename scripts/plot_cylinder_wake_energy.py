"""Plot the velocity fields and measured kinetic work of the cylinder wake."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Circle
import numpy as np
import torch


VARIANTS = (
    ('elementDisc', 'Element disc', '#a93c32'),
    ('default', 'Sampled wall', '#286580'),
)


def plot_budget(root):
    figure, axes = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True, layout='constrained')
    figure.suptitle('Cylinder-wake kinetic energy and work', fontweight='bold')
    for variant, title, color in VARIANTS:
        rows = json.loads((root / variant / 'trajectory.json').read_text())
        time = [row['t'] for row in rows]
        kinetic = np.array([row['kinetic_energy'] for row in rows])
        compression = np.array([row['compression_energy'] for row in rows])
        exterior_rms = np.sqrt([2 * row['exterior_band_energy'] / row['exterior_band_mass'] for row in rows])
        axes[0].plot(time, kinetic - kinetic[0], color=color, label=title)
        axes[0].plot(time, kinetic + compression - kinetic[0], color=color, linestyle='--')
        axes[1].plot(time, exterior_rms, color=color, label=title)
        if variant == 'elementDisc':
            work = (
                ('pair_pressure', 'Fluid-pair pressure', '#315994'),
                ('pair_viscosity', 'Fluid-pair viscosity', '#357d65'),
                ('wall_pressure', 'Element pressure', '#ab4939'),
                ('wall_viscosity', 'Element viscosity', '#8663a5'),
                ('seam_reset', 'Freestream reset', '#737986'),
            )
            for key, name, line_color in work:
                axes[2].plot(time, np.cumsum([row.get(key, 0.) for row in rows]), color=line_color, label=name)

    for axis in axes:
        axis.grid(alpha=.23)
        axis.set_axisbelow(True)
        axis.axhline(0, color='#777777', linewidth=.6)
    axes[0].set_ylabel('Whole-fluid energy change')
    axes[0].set_title('Solid gives kinetic energy and dashed includes compression energy', loc='left', fontsize=10)
    axes[0].legend(frameon=False)
    axes[1].set_ylabel('Exterior-band RMS speed / U∞')
    axes[1].set_title('Fluid within one support of the outside of the disc', loc='left', fontsize=10)
    axes[2].set_ylabel('Cumulative kinetic work')
    axes[2].set_title('Element run', loc='left', fontsize=10)
    axes[2].legend(frameon=False, ncols=2, fontsize=8)
    axes[2].set_xlabel('Simulated time')
    figure.savefig(root / 'energy-budget.png', dpi=165)
    plt.close(figure)


def plot_speed(root):
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.3), sharex=True, sharey=True, layout='constrained')
    figure.suptitle('Speed near the cylinder on a shared colour scale', fontweight='bold')
    for index, (variant, title, _) in enumerate(VARIANTS):
        axes[index, 0].set_ylabel(f'{title}\ny / D')
        for axis, step in zip(axes[index], (700, 1400, 1993), strict=True):
            frame = torch.load(root / variant / f'energy-frame-{step:04d}.pt', weights_only=True)
            positions = frame['position'].numpy()
            speed = frame['velocity'].norm(dim=1).numpy()
            visible = ((positions[:, 0] >= -.95) & (positions[:, 0] <= 1.65)
                       & (np.abs(positions[:, 1]) <= 1.))
            positions, speed = positions[visible], speed[visible]
            scatter = axis.scatter(*positions.T, c=speed, s=4, linewidths=0, cmap='magma',
                                   norm=PowerNorm(.6, vmin=0., vmax=20.))
            axis.add_patch(Circle((0, 0), .5, fill=False, edgecolor='#1c3046', linewidth=1.2))
            axis.add_patch(Circle((0, 0), .625, fill=False, edgecolor='#526879',
                                  linewidth=.7, linestyle='--'))
            axis.set(aspect='equal', xlim=(-.95, 1.65), ylim=(-1., 1.))
            peak = speed.argmax()
            axis.scatter(*positions[peak], s=46, facecolors='none', edgecolors='#4be0ff', linewidths=1)
            axis.text(.97, .96, f'Peak {speed[peak]:.2f} U∞', transform=axis.transAxes,
                      ha='right', va='top', fontsize=8,
                      bbox=dict(facecolor='white', edgecolor='none', alpha=.91, pad=2.5))
            if index == 0:
                axis.set_title(f"t = {frame['time']:.3f}")
            else:
                axis.set_xlabel('x / D')
    figure.colorbar(scatter, ax=axes, shrink=.78, ticks=(0, 1, 3, 5, 10, 15, 20), label='Speed / U∞')
    figure.savefig(root / 'near-wall-speed.png', dpi=175)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    plot_budget(args.directory)
    plot_speed(args.directory)
