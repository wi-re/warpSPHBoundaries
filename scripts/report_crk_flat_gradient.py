"""Compare the flat replay with carried densities and material chord lengths.

    python scripts/report_crk_flat_gradient.py RECORDING REPLAY.csv > flat.json

Read the archived FP32 positions and densities at shared accepted clocks.
The chords are finite-spacing observations, not exact continuum gradients.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import h5py


def donor_channels(groups):
    """Check the gas and image decompositions separately before integration."""
    if not groups:
        raise ValueError('Empty flat replay')
    first = next(iter(groups.values()))[0]
    columns = []
    for kind in ('gas', 'image'):
        keys = [f'{kind}Depth{depth}' for depth in (0, 1, 2, 3, '4plus')]
        if not any(key in first for key in keys):
            continue
        field = f'midpoint{kind.capitalize()}Tangent'
        peak = residual = 0.0
        for rows in groups.values():
            for row in rows:
                total = float(row[field])
                parts = math.fsum(float(row[k]) for k in keys)
                if not math.isfinite(total) or not math.isfinite(parts):
                    raise ValueError(f'Nonfinite {kind} tangential strain')
                peak = max(peak, abs(total))
                residual = max(residual, abs(total-parts))
        if peak <= 0 or residual > 64 * 2**-23 * peak:
            raise ValueError(f'{kind} donor residual {residual} at scale {peak}')
        columns.extend(keys)
    if len(columns) not in (0, 10):
        raise ValueError('Incomplete donor split')
    return columns


def report(run, replay):
    groups = defaultdict(list)
    with replay.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['checkpointValid'] != 'True' or row['contactCountMatches'] != 'True':
                raise ValueError('The reflected replay failed its trajectory comparison')
            groups[int(row['uid'])].append(row)
    with (run / 'contact.csv').open(newline='') as stream:
        contact = list(csv.DictReader(stream))
    first = next(i for i, row in enumerate(contact) if int(row['n']))
    sources = donor_channels(groups)
    path, = run.glob('*/trajectory.h5')
    with h5py.File(path) as archive:
        spec = json.loads((path.parent / 'caseSpec.json').read_text())
        if (spec['caseName'] != 'sedovWalls' or spec['params']['wallRepresentation'] != 'reflected'
                or 'frameUIDs' in archive or spec['particleOrder'] != 'input'):
            raise ValueError('Expected fixed-order reflected Sedov archive')
        nx = spec['nx']
        dt = float(archive.attrs['original_dt'])
        saved = {int(key[6:])+1: key for key in archive['times']}
        index = {int(uid): i for i, uid in enumerate(archive['combinedUIDs'][:])}
        if len(groups) != 16 or len(index) != nx**2:
            raise ValueError('Expected four depths at four face centres in the gas-only lattice')
        initial = archive['combinedPositions']
        result = {}
        for uid, rows in groups.items():
            steps = [int(r['step']) for r in rows]
            if steps != list(range(steps[0], steps[-1]+1)):
                raise ValueError(f'Nonconsecutive replay for UID {uid}')
            row_at = dict(zip(steps, rows, strict=True))
            exports = sorted(saved.keys() & row_at.keys())
            if not exports or not exports[0] < first <= exports[-1]:
                raise ValueError('Include the first crossing in the replay window')
            face = rows[0]['face']
            depth = int(rows[0]['depth'])
            axis = int(face in ('left', 'right'))
            mid = index[uid]
            stride = nx if axis else 1
            left, right = mid-stride, mid+stride
            if (abs(float(initial[left, 1-axis])-float(initial[right, 1-axis])) > 1/nx
                    or abs(float(initial[right, axis])-float(initial[left, axis])-4/nx) > 1/nx):
                raise ValueError('The two initial neighbours must bracket the probe along the wall')
            channels = ('GasNormal', 'GasTangent', 'ImageNormal', 'ImageTangent')
            fields = ['midpoint'+name for name in channels] + sources
            totals = [0.0]*len(fields)
            records = []
            for step in range(exports[0], exports[-1]+1):
                row = row_at[step]
                if float(row['dt']) != dt or float(row['t']) != float(contact[step]['t']):
                    raise ValueError('Unmatched replay clock')
                if step > exports[0]:
                    for k, field in enumerate(fields):
                        # Compression is positive in convergence. For the
                        # donor split report expansion along the face as positive.
                        sign = -1 if k < len(channels) else 1
                        totals[k] += sign*0.5*dt*(float(row_at[step-1][field]) + float(row[field]))
                if step not in saved:
                    continue
                key = saved[step]
                if float(archive['times'][key][0]) != float(row['t']):
                    raise ValueError('Unmatched export clock')
                density = float(archive['densities'][key][mid])
                x = archive['positions'][key]
                a, b, c = x[left], x[mid], x[right]
                width = float(c[axis]) - float(a[axis])
                tilt = float(c[1-axis]) - float(a[1-axis])
                if not a[axis] < b[axis] < c[axis] or not math.isclose(
                        density, float(row['rhoEnd']), rel_tol=64 * 2**-23):
                    raise ValueError(f'Unmatched density or changed tangent order at {step}, UID {uid}')
                if not records:
                    rho0, width0 = density, width
                records.append(dict(step=step, t=float(row['t']), logDensity=math.log(density/rho0),
                                    compression=sum(totals[:4]), tangentStrain=-totals[1]-totals[3],
                                    logWidth=math.log(width/width0), angle=math.degrees(math.atan2(tilt, width)),
                                    **dict(zip((*channels, *sources), totals, strict=True))))
            result[uid] = dict(face=face, depth=depth, records=records)
    return dict(firstCrossing=first, probes=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('replay', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.replay), allow_nan=False))
