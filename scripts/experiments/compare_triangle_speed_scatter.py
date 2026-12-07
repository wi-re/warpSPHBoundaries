"""Measure local speed variation in saved snapshots of the periodic triangle experiment."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def speed_scatter(snapshot, dx):
    # The triangle case has equal-mass particles. Average over particles so
    # that sparsely populated cells do not receive disproportionate weight.
    positions, speed = snapshot['x'], snapshot['speed']
    cells_per_axis = round(2 / (4 * dx))
    ij = ((positions + 1) / (4 * dx)).floor().long().remainder(cells_per_axis)
    cell = ij[:, 0] * cells_per_axis + ij[:, 1]
    counts = torch.bincount(cell)
    means = torch.bincount(cell, weights=speed) / counts.clamp_min(1)
    deviation2 = (speed - means[cell]).square()
    return dict(t=snapshot['t'], whole=deviation2.mean().sqrt().item(),
                outer=deviation2[positions[:, 1].abs() >= .5].mean().sqrt().item())


def compare(control, stabilized):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(9.2, 6.5),
                             layout='constrained')
    rows = {}
    for col, (direction, title) in enumerate((('forward', 'Tip first'), ('reversed', 'Flat face first'))):
        for wall, color in (('analytic', '#a64928'), ('sampled', '#096682')):
            paths = [root / direction / wall for root in (control, stabilized)]
            initial = [json.loads((path / 'summary.json').read_text())['initial'] for path in paths]
            for key in ('dx', 'dt', 'n', 'velocity_x', 'fluid_position_hash'):
                if initial[0][key] != initial[1][key]:
                    raise ValueError(f'Mismatched {key} in {direction}/{wall}')
            frames = [{f.stem: f for f in (path / 'frames').glob('*.pt')} for path in paths]
            keys = sorted(k for k in frames[0].keys() & frames[1].keys()
                          if all(int(k) % item['frame_stride'] == 0 for item in initial))
            if not keys:
                raise ValueError(f'No matched snapshots for {direction}/{wall}')
            for files, name, style in zip(frames, ('Pressure only', 'Stabilized'), ('--', '-')):
                samples = [speed_scatter(torch.load(files[k], map_location='cpu'), initial[0]['dx'])
                           for k in keys]
                rows[f'{direction}/{wall}/{name}'] = samples
                for ax, region in zip(axes[:, col], ('whole', 'outer')):
                    ax.plot([s['t'] for s in samples], [s[region] for s in samples],
                            color=color, ls=style, lw=1.5, label=f'{wall.title()}, {name.lower()}')
            if ([s['t'] for s in rows[f'{direction}/{wall}/Pressure only']]
                    != [s['t'] for s in rows[f'{direction}/{wall}/Stabilized']]):
                raise ValueError(f'Snapshot times differ in {direction}/{wall}')
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel('Time (s)')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel('Whole fluid (m/s)')
    axes[1, 0].set_ylabel('Outer half, |y| ≥ 0.5 m (m/s)')
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle('RMS speed variation within 4Δx × 4Δx cells')
    fig.savefig(stabilized / 'speed-scatter.png', dpi=160)
    plt.close(fig)
    (stabilized / 'speed-scatter.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pressure_only', type=Path)
    parser.add_argument('stabilized', type=Path)
    args = parser.parse_args()
    compare(args.pressure_only, args.stabilized)
