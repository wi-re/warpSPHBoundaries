"""Measure the local sampling behind the flat face from saved triangle particle centres."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

from plot_triangle_layers import face_coordinates


def rear_history(run):
    initial = json.loads((run / 'summary.json').read_text())['initial']
    vertices = np.asarray(initial['vertices'])
    stations = vertices[1] + np.linspace(.2, .8, 161)[:, None] * (vertices[2] - vertices[1])
    rows = []
    for path in sorted((run / 'frames').glob('*.pt')):
        if int(path.stem) % initial['frame_stride']:
            continue
        frame = torch.load(path, map_location='cpu')
        xy = frame['x'].numpy()
        _, gap, middle, _ = face_coordinates(xy, *vertices[1:], initial['dx'])
        exterior = gap[middle & (gap >= 0)]
        distances, _ = cKDTree(xy[gap >= 0]).query(stations)
        rows.append(dict(t=frame['t'], closest_dx=float(exterior.min()),
                         worst_face_clearance_dx=float(distances.max() / initial['dx']),
                         count_2dx=int((exterior < 2).sum())))
    return rows


def compare(output, runs, labels):
    histories = {label: rear_history(run) for run, label in zip(runs, labels, strict=True)}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'rear-spacing.json').write_text(json.dumps(histories, indent=2) + '\n')
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout='constrained')
    for label, rows in histories.items():
        times = [row['t'] for row in rows]
        for ax, key in zip(axes, ('worst_face_clearance_dx', 'count_2dx')):
            ax.plot(times, [row[key] for row in rows], label=label, lw=1.4)
    axes[0].set_ylabel('Largest distance to nearest\nexterior centre along face (Δx)')
    axes[1].set_ylabel('Centres within 2 Δx of face')
    axes[1].set_xlabel('Time (s)')
    axes[0].legend(ncols=2, fontsize=8)
    fig.suptitle('Fluid sampling behind the middle 60% of the flat triangle face')
    fig.savefig(output / 'rear-spacing.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--run', action='append', type=Path, required=True)
    parser.add_argument('--label', action='append', required=True)
    args = parser.parse_args()
    compare(args.output, args.run, args.label)
