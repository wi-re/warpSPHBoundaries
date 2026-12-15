"""Measure the native original-mDBC wake outputs used in the refit comparison."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_obstacle_wakes import centreline
from warpSPHCases.dualsphysics import part_rows
from plot_wake_loads import shedding, window_stats


# (First and last physical time for the published comparison, obstacle
# centre, channel width and height). x is in the native input coordinates.
WAKE_WINDOWS = {
    'circle-re20': (14, 20, 6, 16, 12),
    'circle-re40': (105, 150, 10, 30, 15),
    'circle-re100': (60, 120, 7.5, 22, 11),
    'circle-wide-re100': (45, 70, -6, 34, 20),
    'square-re100': (120, 160, 11, 34, 20),
}


def measure(case, root, bindir, compute_forces):
    start, end, cx, width, height = WAKE_WINDOWS[case]
    probes = root/'probes'
    probes.mkdir(exist_ok=True)
    data = root/'run/data'
    steps = part_rows(root)
    if float(steps[-1]['TimeStep [s]']) < end - 1e-5:
        raise ValueError(f'{root} does not cover the {start}–{end} s comparison')

    def extract(name, tool, *args):
        with (probes/f'{name}.log').open('w') as log:
            subprocess.run([tool, '-dirdata', data, '-threads:2', *args],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    for name, viscosity in [('total', '-viscoauto'), ('pressure', '-viscolam:0:1')]:
        extract(name, compute_forces, '-onlymk:10', viscosity, '-savecsv', root/f'forces-{name}')
    steady = case in ('circle-re20', 'circle-re40')
    begin = cx + (.62 if steady else 3.)
    points = f'ptels[x={begin}:0.02:{cx+3},y=0:1:0,z=0:1:0]'
    extract('centreline', bindir/'MeasureTool_linux64', f'-pointsdef:{points}',
            '-onlytype:-all,+fluid', '-kclimit:0', '-vars:-all,+vel,+kcorr', '-savecsv', probes/'centreline')
    left = -width/2 if case == 'circle-wide-re100' else 0
    extract('volume', bindir/'PartVTK_linux64', '-savestatscsv', probes/'channel',
            f'-onlypos:{left}:-0.1:{-height/2}:{left+width}:0.1:{height/2}',
            '-onlytype:-all,+fluid', '-vars:-all,+rhop,+vol')
    extract('obstacle-centres', bindir/'PartVTK_linux64', '-savecsv', probes/'obstacle-centres',
            f'-onlypos:{cx-.5}:-0.1:-0.5:{cx+.5}:0.1:0.5', '-onlytype:-all,+fluid', '-vars:-all,+idp')

    with (probes/'channel_stats.csv').open() as stream:
        for _ in range(3):
            next(stream)
        volumes = list(csv.DictReader(stream, delimiter=';'))
    area = [int(row['Count'])*float(row['Vol_mean [m^3]']) for row in volumes]
    force = {}
    for name in ('pressure', 'total'):
        force[name] = np.loadtxt(root/f'forces-{name}.csv', skiprows=1, delimiter=';', usecols=(1, 3, 5))
    p, t = force['pressure'], force['total']
    np.testing.assert_array_equal(p[:,0], t[:,0])
    at, au = np.loadtxt(root/'run/GaugesVel_Approach.csv', skiprows=1, delimiter=';', usecols=(0,1)).T
    # rho_ref = U = D = 1 in all five cases. Drag/lift coefficients = 2 * force per metre.
    result = {
        'mean_total_drag': float(window_stats(t[:,0], 2*t[:,1], start, end)['mean']),
        'mean_pressure_drag': float(window_stats(p[:,0], 2*p[:,1], start, end)['mean']),
        'mean_viscous_drag': float(window_stats(t[:,0], 2*(t[:,1]-p[:,1]), start, end)['mean']),
        'lift_rms': float(window_stats(t[:,0], 2*t[:,2], start, end)['rms']),
        'mean_approach_m_s': float(window_stats(at, au, start, end)['mean']),
        'initial_area_m2': area[0], 'final_area_m2': area[-1], 'area_change_percent': 100*(area[-1]/area[0]-1),
    }
    if steady:
        result['wake'] = centreline(probes, start, end, cx)[0]
    else:
        support = np.loadtxt(probes/'centreline_Kcorr.csv', skiprows=4, delimiter=';')
        late = (support[:,1] >= start-1e-6) & (support[:,1] <= end+.005)
        gt, gz = np.loadtxt(root/'run/GaugesForce_Cylinder.csv', skiprows=1, delimiter=';', usecols=(0,4)).T
        result.update(wake_late_samples=int(late.sum()),
                      wake_late_samples_with_neighbors=int((support[late,2] > 0).sum()),
                      wake_late_samples_Kcorr_gt_half=int((support[late,2] >= .5).sum()),
                      pressure_lift_frequency_diagnostic=shedding(gt, 2*gz, start))
    (root/'native-physics.json').write_text(json.dumps(result, indent=2)+'\n')

    events = []
    distinct = set()
    for row in steps:
        frame = int(row['Part'])
        with (probes/f'obstacle-centres_{frame:04d}.csv').open() as stream:
            for _ in range(3):
                next(stream)
            particles = list(csv.DictReader(stream, delimiter=';'))
        if not particles:
            continue
        x = np.array([float(site['Pos.x [m]']) - cx for site in particles])
        z = np.array([float(site['Pos.z [m]']) for site in particles])
        distance = np.maximum(abs(x), abs(z)) if case == 'square-re100' else np.hypot(x,z)
        gap = distance - .5
        inside, = np.where(gap < 0)
        if len(inside):
            distinct.update(int(particles[i]['Idp']) for i in inside)
            events.append([frame, float(row['TimeStep [s]']), len(inside), float(gap.min())])
    containment = dict(n_frames=len(steps), min_clearance_m=min((e[3] for e in events), default=0.),
                       max_centres_inside=max((e[2] for e in events), default=0), distinct_inside=len(distinct),
                       frames_with_penetration=len(events), crossings=events)
    (root/'native-containment.json').write_text(json.dumps(containment, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=WAKE_WINDOWS)
    parser.add_argument('root', type=Path)
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--compute-forces', type=Path, required=True)
    args = parser.parse_args()
    measure(args.case, args.root, args.bindir, args.compute_forces)
