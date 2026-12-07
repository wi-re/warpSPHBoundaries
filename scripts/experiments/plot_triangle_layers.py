"""Compare signed particle distances in the middle of each straight triangle face."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def face_coordinates(x, a, b, dx):
    edge = b - a
    length = np.linalg.norm(edge)
    tangent = edge / length
    normal = np.array([tangent[1], -tangent[0]])  # Authored vertices are CCW.
    along = (x - a) @ tangent
    strip = (along >= .2 * length) & (along < .8 * length)
    return along / dx, ((x - a) @ normal) / dx, strip, normal


def describe(along, gap):
    band = (gap >= -.5) & (gap <= .5)
    exterior = gap[gap > .5]
    record = dict(contact_count=int(band.sum()))
    if band.any() and len(exterior):
        record.update(contact_median_dx=float(np.median(gap[band])),
                      outermost_contact_dx=float(gap[band].max()),
                      nearest_exterior_dx=float(exterior.min()))
    if band.sum() > 1:
        record['median_tangent_spacing_dx'] = float(np.median(np.diff(np.sort(along[band]))))
    return record


def layer_motion(path, vertices, dx, dt):
    """Follow the same centres over each 25 ms interval from 0.5 to 1 s."""
    frames = path / 'frames'
    first = round(.5 / dt)
    previous = torch.load(frames / f'{first:05d}.pt', map_location='cpu')
    samples = {}
    for step in range(first + round(.025 / dt), round(1 / dt) + 1, round(.025 / dt)):
        current = torch.load(frames / f'{step:05d}.pt', map_location='cpu')
        if not torch.equal(previous['uid'], current['uid']):
            raise ValueError('Fluid row order changed between audit frames')
        for i, face in enumerate(('lower slope', 'flat face', 'upper slope')):
            a, b = vertices[i], vertices[(i + 1) % 3]
            _, gap, start, normal = face_coordinates(previous['x'].numpy(), a, b, dx)
            _, end_gap, end, _ = face_coordinates(current['x'].numpy(), a, b, dx)
            for band, low, high in (('contact', -.5, .35), ('next', .75, 1.5)):
                keep = start & end & (gap >= low) & (gap < high)

                def normal_increment(key):
                    delta = current[key][keep] - previous[key][keep]
                    return (delta.numpy() @ normal) / dx

                applied = normal_increment('applied_shift_total')
                integrated = end_gap[keep] - gap[keep] - applied
                values = np.column_stack((integrated, applied, normal_increment('raw_shift_total'),
                                          previous['rho'][keep].numpy()))
                samples.setdefault((face, band), []).append(values)
        previous = current
    result = {}
    for (face, band), blocks in samples.items():
        values = np.concatenate(blocks)
        result[f'{face}/{band}'] = dict(particle_intervals=len(values))
        if len(values):
            names = ('integrated_dx', 'applied_shift_dx', 'proposed_shift_dx', 'density')
            result[f'{face}/{band}'].update(zip(names, values.mean(axis=0).tolist()))
    return result


def compare(shifted, output, integrated=None):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for direction, title in (('forward', 'Tip first'), ('reversed', 'Flat face first')):
        fig, axes = plt.subplots(2, 3, figsize=(13, 4.6), layout='constrained',
                                 sharey=True, sharex='row')
        alternative = (('Analytic, integrated shift', integrated / direction) if integrated is not None
                       else ('Analytic, shifting off', output / direction / 'unshifted'))
        projected_label = 'Analytic, projected shift' if integrated is not None else 'Analytic, shifting on'
        cases = [(projected_label, shifted / direction / 'analytic'), alternative,
                 ('Sampled, shifting on', shifted / direction / 'sampled')]
        for col, (label, path) in enumerate(cases):
            summary = json.loads((path / 'summary.json').read_text())
            initial = summary['initial']
            if initial['diverged']:
                raise ValueError(f'Run diverged in {path}')
            if col == 0:
                reference = initial
                last = summary['final']['step']
            for key in ('dx', 'dt', 'fluid_position_hash', 'vertices', 'velocity_x'):
                if reference[key] != initial[key]:
                    raise ValueError(f'Mismatched {key} for {path}')
            if summary['final']['step'] != last or initial['dt'] <= 0:
                raise ValueError(f'Incompatible trajectory for {path}')
            vertices = np.asarray(initial['vertices'])
            records = {}
            for step in range(0, last + 1, round(1 / initial['dt'])):
                snap = torch.load(path / 'frames' / f'{step:05d}.pt', map_location='cpu')
                x = snap['x'].numpy()
                for i, face in enumerate(('lower slope', 'flat face', 'upper slope')):
                    along, gap, middle, _ = face_coordinates(x, vertices[i], vertices[(i + 1) % 3], initial['dx'])
                    along, gap = along[middle], gap[middle]
                    records.setdefault(face, []).append(dict(t=snap['t'], **describe(along, gap)))
                    if step == last and i < 2:
                        ax = axes[i, col]
                        visible = (gap >= -.5) & (gap <= 3)
                        ax.axhspan(-.5, 0., color='#e3e4e7')
                        ax.axhline(0., color='#31353b', lw=.8)
                        ax.scatter(along[visible], gap[visible], s=14,
                                   c=np.where(gap[visible] < 0, '#ad4927', '#146880'))
                        ax.set(ylim=(-.5, 3), xlabel='Along face (Δx)')
                        if col == 0:
                            ax.set_ylabel(f'{face.capitalize()}\nWall distance (Δx)')
            axes[0, col].set_title(label)
            report[f'{direction}/{label}'] = records
        fig.suptitle(f'{title} at {snap["t"]:.2f} s · middle 60% of each face')
        fig.savefig(output / f'{direction}-layers.png', dpi=160)
        plt.close(fig)
        if integrated is not None:
            continue
        replay = output / direction / 'layer-motion'
        audit = json.loads((replay / 'shift-audit.json').read_text())
        if len(audit) != round(1 / reference['dt']):
            raise ValueError('Missing accepted steps in the shift audit')
        report[f'{direction}/onset'] = {
            key: (max if key.startswith('max_') else sum)(row[key] for row in audit)
            for key in audit[0] if key != 't'
        }
        report[f'{direction}/layer motion'] = layer_motion(
            replay, np.asarray(reference['vertices']), reference['dx'], reference['dt'])
    (output / 'face-layers.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stabilized', type=Path)
    parser.add_argument('controls', type=Path)
    parser.add_argument('--integrated', type=Path, help='Compare the integrated-shift runs in the middle column.')
    args = parser.parse_args()
    compare(args.stabilized, args.controls, args.integrated)
