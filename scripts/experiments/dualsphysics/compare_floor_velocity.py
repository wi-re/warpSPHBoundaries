"""Pair the periodic hydrostatic floor endpoint velocities by native fluid ID."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_static_cases import read_frame


def compare(warp, native, figure=None):
    summary = json.loads((warp/'summary.json').read_text())
    with (native/'RunPARTs.csv').open() as stream:
        frames = [row for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]
    frame = min(frames, key=lambda row: abs(float(row['TimeStep [s]']) - summary['end_time_s']))
    particles = read_frame(native, int(frame['Part']))
    initial = read_frame(native, 0)
    with np.load(warp/'endpoint.npz') as endpoint:
        order = np.argsort(endpoint['native_id'])
        np.testing.assert_array_equal(endpoint['native_id'][order], particles[:, 2])
        np.testing.assert_array_equal(initial[:, 2], particles[:, 2])
        difference = 1000*(endpoint['velocity_m_s'][order] - particles[:, 3:5])
    x, z = initial[:, :2].T
    support = summary['support_m']
    half_dp = summary['dp_m']/2
    seam = np.minimum(x - x.min(), x.max() - x) + half_dp < support
    bed = z - z.min() + half_dp < support
    surface = z.max() - z + half_dp < support
    upper_half = z > (z.min() + z.max())/2
    squared = difference**2
    if figure is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 3.1), layout='constrained')
        scatter = ax.scatter(x, z, c=np.sqrt(squared.sum(axis=1)), s=4, marker='s',
                             linewidths=0, cmap='magma', rasterized=True)
        fig.colorbar(scatter, ax=ax, label='Velocity difference (mm/s)')
        ax.set(aspect='equal', xlabel='Initial horizontal position (m)', ylabel='Initial height (m)',
               title=f"Periodic hydrostatic floor at 2 s: warpSPH {summary['scheme']} vs native DualSPHysics")
        fig.savefig(figure, dpi=180)
        plt.close(fig)
    regions = {}
    for label, mask in [('all', np.ones(len(x), dtype=bool)), ('seam', seam), ('away_from_seam', ~seam),
                        ('bed', bed), ('surface', surface), ('interior_depths', ~(bed | surface)),
                        ('upper_half', upper_half), ('lower_half', ~upper_half)]:
        mean = squared[mask].mean(axis=0)
        regions[label] = dict(particles=int(mask.sum()), rms_x_mm_s=float(np.sqrt(mean[0])),
                              rms_z_mm_s=float(np.sqrt(mean[1])), rms_vector_mm_s=float(np.sqrt(mean.sum())),
                              squared_error_fraction=float(squared[mask].sum()/squared.sum()))
    return dict(native_s=float(frame['TimeStep [s]']), warp_s=summary['end_time_s'],
                support_m=support, regions=regions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('warp_run', type=Path)
    parser.add_argument('native_run', type=Path)
    parser.add_argument('--figure', type=Path, help='Plot the paired velocity difference at release coordinates')
    args = parser.parse_args()
    print(json.dumps(compare(args.warp_run, args.native_run, args.figure), indent=2))
