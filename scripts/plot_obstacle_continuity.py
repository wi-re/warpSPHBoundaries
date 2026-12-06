"""Render the continuity budgets and saved obstaclePair failure frames."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import CenteredNorm
from matplotlib.patches import Circle, Rectangle
import numpy as np
import torch
from warpSPH.cases import importCase
from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
from warpSPH.runner import RunConfiguration
from warpSPH.runner.media import encodeFrames
from warpSPHCore.math import periodic_positions


CASES = (('Two discs', 'default', 'elementDiscs'), ('Disc and square', 'circleBox', 'elementCircleBox'))
RATE_LABELS = ('Fluid pairs', 'Wall', 'Density diffusion', 'Total')
RATE_COLORS = ('#376599', '#c24e33', '#738c35', '#20272f')


def read_run(path):
    summary = json.loads((path / 'summary.json').read_text())
    rows = json.loads((path / 'trajectory.json').read_text())
    return summary, rows


def plot_crossing_budget(root):
    figure, axes = plt.subplots(3, 2, figsize=(11, 7.3), sharex=True, sharey='row', layout='constrained')
    for col, (title, sampled, element) in enumerate(CASES):
        summary, rows = read_run(root / element)
        _, baseline = read_run(root / sampled)
        uid = summary['continuityUIDs'][0]
        axes[0, col].set_title(f'{title} · particle {uid}')
        t = np.array([row['t'] for row in rows])
        b = np.array([row['t'] for row in baseline])
        start, end = .03, .115
        keep = (start <= t) & (t <= end)
        keep_baseline = (start <= b) & (b <= end)
        rates = np.array([row['trackedRates'][0] for row in rows])
        for i, (label, color) in enumerate(zip(RATE_LABELS, RATE_COLORS, strict=True)):
            axes[0, col].plot(t[keep], rates[keep, i], label=label, color=color, lw=1.5)
        for axis, key, scale in ((axes[1, col], 'trackedDensity', 100),
                                 (axes[2, col], 'trackedGap', 1 / summary['dx'])):
            origin = 1 if key == 'trackedDensity' else 0
            active_series = np.array([(row[key][0] - origin) * scale for row in rows])
            sampled_series = np.array([(row[key][0] - origin) * scale for row in baseline])
            axis.plot(t[keep], active_series[keep], color='#8c3329', lw=1.7, label='Element wall')
            axis.plot(b[keep_baseline], sampled_series[keep_baseline], color='#526b80', lw=1.5, label='Sampled wall')
        for axis in axes[:, col]:
            axis.axvline(summary['firstCrossing']['t'], color='#858b93', lw=1, ls='--')
            axis.axhline(0, color='#a5a9ae', lw=.7)
            axis.grid(alpha=.19)
            axis.set_xlim(start, end)
        axes[2, col].set_xlabel('Simulated time')
    for axis, label in zip(axes[:, 0], ('Midpoint density rate', 'Particle density change (%)',
                                       'Signed distance / Δx'), strict=True):
        axis.set_ylabel(label)
    axes[0, 0].legend(loc='upper left', ncols=2, fontsize=8)
    axes[1, 0].legend(loc='upper left', fontsize=8)
    figure.suptitle('Density balance at the first crossing · dashed line marks entry')
    figure.savefig(root / 'crossing-continuity.png', dpi=180)
    plt.close(figure)


def plot_mean_budget(root):
    figure, axes = plt.subplots(2, 2, figsize=(11, 5.8), sharex=True, sharey='row', layout='constrained')
    for col, (title, sampled, element) in enumerate(CASES):
        axes[0, col].set_title(title)
        for case, name, line in ((element, 'Elements', '-'), (sampled, 'Sampled', '--')):
            summary, rows = read_run(root / case)
            times = [row['t'] for row in rows]
            rate = np.array([row['continuityMean'] for row in rows])
            step = np.array([row['densityTimestep'] for row in rows])
            integrated = 100 * np.cumsum(rate * step[:, None], axis=0)
            observed = 100 * (np.array([row['meanDensity'] for row in rows]) - 1.0)
            axes[0, col].plot(times, observed, label=name, lw=1.7, ls=line,
                              color='#8c3329' if case == element else '#526b80')
            for i, (label, color) in enumerate(zip(RATE_LABELS[:3], RATE_COLORS[:3], strict=True)):
                axes[1, col].plot(times, integrated[:, i], label=label if case == element else None,
                                  color=color, lw=1.45, ls=line)
            axes[0, col].axvline(summary['firstCrossing']['t'], color='#858b93', lw=.8, ls=line, alpha=.65)
        for axis in axes[:, col]:
            axis.grid(alpha=.20)
        axes[1, col].set_xlabel('Simulated time')
    axes[0, 0].set_ylabel('Mean density change (%)')
    axes[1, 0].set_ylabel('Cumulative contribution (% of ρ₀)')
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    figure.suptitle('Mean density and integrated midpoint rates · solid elements, dashed sampled')
    figure.savefig(root / 'mean-continuity.png', dpi=180)
    plt.close(figure)


def movie(run_path, title, variant):
    summary, rows = read_run(run_path)
    case = importCase('obstaclePair')
    spec = RunConfiguration(case=case.name, variant=variant).resolve(case)
    geometry = obstacleGeometry(SimpleNamespace(spec=spec, param=spec.param))
    output = run_path / 'movie'
    output.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11.4, 6), layout='constrained', dpi=120)
    limits = (1, .56)
    foreground = []
    titles = ('Speed · full domain', 'Density relative to the fluid mean · close-up')
    for axis, limit, text in zip(axes, limits, titles, strict=True):
        axis.set(xlim=(-limit, limit), ylim=(-max(limit, .61), max(limit, .61)),
                 aspect='equal', title=text, xlabel='x', ylabel='y')
        for shape, size, (cx, cy) in geometry:
            patch = Circle((cx, cy), size) if shape == 'circle' else Rectangle(
                (cx - size, cy - size), 2 * size, 2 * size)
            patch.set(facecolor='#e8edf2', edgecolor='#172334', linewidth=1.1, zorder=2)
            axis.add_patch(patch)
        particles = axis.scatter([], [], c=[], s=2.2 if limit == 1 else 3.2, linewidths=0, zorder=1)
        particles.set_cmap('viridis' if limit == 1 else 'coolwarm')
        if limit == 1:
            particles.set_clim(0, 2.5)
        else:
            particles.set_norm(CenteredNorm(vcenter=0, halfrange=.05))
        figure.colorbar(particles, ax=axis, shrink=.60, extend='max' if limit == 1 else 'both')
        markers = axis.scatter([], [], color='#ff3153', edgecolors='white', linewidths=.35,
                               s=27, zorder=3)
        foreground.append((particles, markers))
    header = figure.suptitle('')
    by_step = {row['step']: row for row in rows}
    for ordinal, path in enumerate(sorted((run_path / 'frames').glob('*.pt'))):
        frame = torch.load(path, weights_only=True)
        row = by_step[frame['step']]
        positions = periodic_positions(frame['positions'], torch.ones(2, dtype=torch.bool),
                                       torch.full((2,), -1.), torch.ones(2)).numpy()
        displays = (frame['velocities'].norm(dim=1).numpy(), frame['densities'].numpy() - row['meanDensity'])
        inside = frame['inside'].numpy()
        for (particles, markers), field in zip(foreground, displays, strict=True):
            particles.set_offsets(positions)
            particles.set_array(field)
            markers.set_offsets(positions[inside])
        header.set_text(f"{title} · element walls, impulse off · t={row['t']:.4f}\n"
                        f"Red: {row['inside']} inside   |   deepest {max(0, -row['minGap'])/summary['dx']:.2f} Δx"
                        f"   |   mean density {row['meanDensity']:.4f}   |   peak speed {row['maxVelocity']:.2f}")
        figure.savefig(output / f'frame_{ordinal:06d}.png')
    plt.close(figure)
    encoded = encodeFrames(str(output), framerate=25, bitrate='4M', gif=False)
    return Path(encoded).replace(run_path / f'{variant}-failure.mp4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--movie', choices=tuple(case[2] for case in CASES))
    args = parser.parse_args()
    if args.movie:
        title, _, variant = next(values for values in CASES if values[2] == args.movie)
        print(movie(args.results / variant, title, variant))
    else:
        plot_crossing_budget(args.results)
        plot_mean_budget(args.results)
