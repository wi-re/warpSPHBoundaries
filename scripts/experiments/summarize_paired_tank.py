"""Reduce accepted step histories and saved periodic particle spacings for the tank comparisons."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree


def spacing(mesh, initial):
    dx = initial['dx']
    width = 4 / dx
    x, z = np.asarray(mesh.points[:, :2], dtype=np.float64).T / dx
    z = z - initial['floor'] / dx
    wrapped = (x + width/2) % width
    wrapped[wrapped == width] = 0.
    search = np.column_stack((wrapped, z - z.min()))
    distances, neighbors = cKDTree(search, boxsize=[width, 0]).query(search, k=2)
    other = neighbors[:, 1]
    ids = np.arange(len(z))
    pair = (ids < other) & (other[other] == ids) & (distances[:, 1] < .5)
    side = initial.get('floor_square_side', 0.) / dx
    near_floor = (z >= 0) & (z < 2) & (np.abs(x) >= side / 2)
    penetration = np.minimum(side/2 - np.abs(x), side - z)
    inside = (z >= 0) & (penetration > 0)
    q01, median = np.quantile(distances[:, 1], [.01, .5])
    return dict(mutual_pairs=int(pair.sum()), floor_pairs=int((pair & near_floor & near_floor[other]).sum()),
                nearest_neighbor_q01_dx=float(q01), nearest_neighbor_median_dx=float(median),
                max_square_depth_dx=float(penetration[inside].max(initial=0.)))


def summarize(run):
    summary = json.loads((run/'summary.json').read_text())
    rows = json.loads((run/'trajectory.json').read_text())
    initial = summary['initial']
    frames = ET.parse(run/'particles/tank.pvd').findall('./Collection/DataSet')
    spacing_history = []
    for e in frames:
        mesh = pv.read(run/'particles'/e.get('file'))
        spacing_history.append(dict(t=float(e.get('timestep')), **spacing(mesh, initial)))
    out = dict(stop_reason=summary['stop_reason'])
    horizons = [2.]
    if rows[-1]['t'] > 2.001:
        horizons.append(6. if abs(rows[-1]['t'] - 6.) < .001 else round(rows[-1]['t'], 6))
    for end in horizons:
        cutoff = min(range(len(rows)), key=lambda i: abs(rows[i]['t']-end))
        r = rows[:cutoff+1]
        snapshots = [s for s in spacing_history if s['t'] <= r[-1]['t'] + .001]
        last = r[-1]
        error = last['pressure_rmse']
        peak_error = max(x['pressure_rmse'] for x in r)
        out[str(end)] = dict(t=last['t'], initial_rms=r[0]['rms_velocity'], final_rms=last['rms_velocity'],
                             peak=max(x['maxVelocity'] for x in r), floor_max=max(x['inside_floor'] for x in r),
                             square_max=max(x.get('inside_square',0) for x in r),
                             minimum_floor_gap_dx=min(x['floor_gap'] for x in r)/initial['dx'],
                             first_floor=next((x['t'] for x in r if x['inside_floor']), None),
                             first_square=next((x['t'] for x in r if x.get('inside_square')), None),
                             final_pressure_rmse=error if math.isfinite(error) else None,
                             max_pressure_rmse=peak_error if math.isfinite(peak_error) else None,
                             max_sampled_square_depth_dx=max(s['max_square_depth_dx'] for s in snapshots),
                             final_sampled_spacing=snapshots[-1],
                             max_sampled_pairs=max(s['mutual_pairs'] for s in snapshots),
                             max_sampled_floor_pairs=max(s['floor_pairs'] for s in snapshots))
    if (run/'power.json').exists():
        power=np.asarray(json.loads((run/'power.json').read_text()))
        out['sampled_pressure_work_relative_residual']=float(np.abs(power[:,1]).sum()/power[:,2].sum())
    return out


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    report={p.name:summarize(p) for p in args.runs}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
