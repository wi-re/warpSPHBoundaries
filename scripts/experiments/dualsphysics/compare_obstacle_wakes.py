"""Compare stock wake controls with published drag and wake measurements."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from compare_cylinder import table, window_stats
from plot_wake_loads import shedding
from run_obstacle_wakes import CASES


REFERENCES = {
    'circle-re20': dict(drag=2.045, pressure_drag=1.233, viscous_drag=.812, wake_length_D=.94),
    'circle-re40': dict(drag=1.522, pressure_drag=.998, viscous_drag=.524, wake_length_D=2.345),
    'circle-re100': dict(drag=1.315, pressure_drag=.979, viscous_drag=.336, strouhal=.165),
    'square-re100': dict(drag=1.460, pressure_drag=1.414, viscous_drag=.046, lift_std=.139,
                        strouhal=.146),
}


def extract(root, bindir, computeforces, width, height, centre, steady):
    probes = root / 'probes'
    probes.mkdir(exist_ok=True)
    data = root / 'run' / 'data'

    def run(name, tool, *args):
        with (probes / f'{name}.log').open('w') as log:
            subprocess.run([tool, '-dirdata', data, '-threads:2', *args],
                           check=True, stdout=log, stderr=subprocess.STDOUT)

    for name, viscosity in [('total', '-viscoauto'), ('pressure', '-viscolam:0:1')]:
        run(name, computeforces, '-onlymk:10', viscosity, '-savecsv', probes / name)
    run('volume', bindir / 'PartVTK_linux64', '-savestatscsv', probes / 'channel',
        f'-onlypos:0:-0.1:{-height/2}:{width}:0.1:{height/2}',
        '-onlytype:-all,+fluid', '-vars:-all,+rhop,+vol')
    run('clearance', bindir / 'PartVTK_linux64', '-savecsv', probes / 'fluid',
        f'-onlypos:{centre-.75}:-0.1:-1.5:{centre+3.5}:0.1:1.5',
        '-onlytype:-all,+fluid', '-vars:-all,+idp')
    if steady:
        run('centreline', bindir / 'MeasureTool_linux64',
            f'-pointsdef:ptels[x={centre+.62}:0.02:{centre+3},y=0:1:0,z=0:1:0]',
            '-onlytype:-all,+fluid', '-kclimit:0', '-vars:-all,+vel,+kcorr', '-savecsv', probes / 'centreline')


def centreline(probes, start, end, centre):
    path = probes / 'centreline_Vel.csv'
    with path.open() as stream:
        x = np.array(next(stream).rstrip().split(';')[2::3], dtype=float)
    values = np.loadtxt(path, delimiter=';', skiprows=2, usecols=(1, *range(2, 2+3*len(x), 3)))
    times, u = values[:, 0], values[:, 1:]
    kernel = np.loadtxt(probes/'centreline_Kcorr.csv', delimiter=';', skiprows=4)[:, 2:]
    if kernel.shape != u.shape:
        raise ValueError('Kernel and velocity sampling grids differ')
    late = (times >= start) & (times <= end)
    adequate = kernel[late] >= .5
    mean = np.array([window_stats(times, row, start, end)['mean'] for row in u.T])
    mean[~adequate.all(axis=0)] = np.nan
    negative = np.flatnonzero(mean < 0)
    wake_length = None
    if len(negative) and negative[-1]+1 < len(x) and mean[negative[-1]+1] > 0:
        i = negative[-1]
        wake_length = np.interp(0, mean[i:i+2], x[i:i+2]) - centre - .5
    result = dict(length_D=wake_length, nodes=len(x), late_frames=int(late.sum()),
                  frames_with_kernel_support=int(np.count_nonzero(adequate.any(axis=1))),
                  zero_kernel_samples=int(np.count_nonzero(kernel[late] == 0)),
                  frames_with_resolved_reverse_flow=int(np.count_nonzero(
                      ((u[late] < 0) & adequate).any(axis=1))),
                  interval_from_rear_D=[float(x[0]-centre-.5), float(x[-1]-centre-.5)])
    return result, x-centre-.5, kernel[late].max(axis=0)


def compare(root, case, centre):
    run, probes = root / 'run', root / 'probes'
    rows = [row for row in table(run / 'RunPARTs.csv') if row['Part'].isdigit()]
    times = np.array([float(row['TimeStep [s]']) for row in rows])
    square = case.startswith('square')
    steady = case in ('circle-re20', 'circle-re40')
    end = CASES[case][5]
    start = {'circle-re20': 14., 'circle-re40': 105., 'circle-re100': 60., 'square-re100': 120.}[case]
    reference = REFERENCES[case]
    if not times[-1] >= end-.00001:
        raise ValueError('Incomplete run')
    receipt = table(run/'Run.csv')[0]
    result = dict(window_s=(start, end), published=reference,
                  steps=int(receipt['Steps'].replace(',', '')),
                  excluded={name: sum(int(row[name].replace(',', '')) for row in rows)
                            for name in ('NpOutPos', 'NpOutRho', 'NpOutMov')})
    force = {}
    for name in ('total', 'pressure'):
        parts, times_force, fx, fz = np.loadtxt(probes / f'{name}.csv', delimiter=';',
                                               skiprows=1, usecols=(0, 1, 3, 5)).T
        np.testing.assert_array_equal(parts, np.arange(len(times)))
        np.testing.assert_allclose(times_force, times, atol=1e-6, rtol=0)
        force[name] = 2*np.column_stack((fx, fz))  # rho_ref=U=D=1, force per unit span.
    force['viscous'] = force['total'] - force['pressure']
    result['load_coefficients'] = {
        name: {axis: window_stats(times, coefficients[:, i], start, end)
               for i, axis in enumerate(('drag', 'lift'))} for name, coefficients in force.items()
    }
    gauge_t, gauge_x, gauge_z = np.loadtxt(run/'GaugesForce_Cylinder.csv', delimiter=';',
                                           skiprows=1, usecols=(0, 2, 4)).T
    aligned = [i for i, t in enumerate(times) if np.min(abs(gauge_t-t)) < 1e-6]
    result['pressure_gauge_comparison'] = {
        'matched_frames': len(aligned),
        'max_abs_drag_coefficient_difference': max(
            (abs(2*gauge_x[np.argmin(abs(gauge_t-times[i]))]-force['pressure'][i, 0])
             for i in aligned), default=None),
    }
    if not steady:
        result['shedding_pressure_lift'] = shedding(gauge_t, 2*gauge_z, start)
    approach_t, approach_u = np.loadtxt(run/'GaugesVel_Approach.csv', delimiter=';',
                                        skiprows=1, usecols=(0, 1)).T
    result['approach_u_m_s'] = window_stats(approach_t, approach_u, start, end)
    stats = table(probes/'channel_stats.csv', skip=3)
    if len(stats) != len(rows):
        raise ValueError('Missing volume records')
    radius = 2 * float(receipt['H'])
    clearance = []
    wake_probe_distances = []
    volume = []
    inside = []
    for i, row in enumerate(stats):
        x, z = np.loadtxt(probes/f'fluid_{i:04d}.csv', delimiter=';', skiprows=4,
                          usecols=(0, 2), ndmin=2).T
        if not len(x):
            raise ValueError(f'Missing near-body particles in frame {i}')
        distance = np.maximum(abs(x-centre), abs(z)) if square else np.hypot(x-centre, z)
        clearance.append(float(distance.min()-.5))
        wake_probe_distances.append(float(np.hypot(x-centre-3, z).min()))
        inside.append(int(np.count_nonzero(distance < .5)))
        volume.append(int(row['Count'])*float(row['Vol_mean [m^3]']))
    result.update(min_clearance_m=min(clearance), max_centres_inside_body=max(inside),
                  initial_interior_volume_m2=volume[0], final_interior_volume_m2=volume[-1],
                  min_interior_volume_m2=min(volume))
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), layout='constrained')
    axes[0].plot(times, force['total'][:, 0], label='Total')
    axes[0].plot(gauge_t, 2*gauge_x, label='Pressure', lw=.8)
    axes[0].axhline(reference['drag'], ls='--', color='black', label='Published total')
    axes[0].set(ylabel='Drag coefficient', xlabel='Time (s)')
    axes[0].axvspan(start, end, color='grey', alpha=.12)
    axes[0].legend()
    if not steady:
        wake_t, wake_v = np.loadtxt(run/'GaugesVel_Wake.csv', delimiter=';',
                                    skiprows=1, usecols=(0, 3)).T
        late_indices = (times >= start) & (times <= end + 1.e-2)
        occupied = np.array(wake_probe_distances)[late_indices] < radius
        result['wake_probe'] = {
            'occupied_late_frames': int(occupied.sum()),
            'late_frames': len(occupied),
            'final_min_distance_m': wake_probe_distances[-1],
            'kernel_radius_m': radius,
            'shedding_from_transverse_velocity': shedding(wake_t, wake_v, start)
            if occupied.all() else None,
        }
        axes[1].plot(gauge_t, 2*gauge_z, lw=.8)
        axes[1].set(xlabel='Time (s)', ylabel='Pressure lift coefficient')
    else:
        result['centreline'], xp, support = centreline(probes, start, end, centre)
        node_x = xp + centre + .5
        distances = np.hypot(node_x[:, None]-x, z).min(axis=1)
        result['centreline'].update(
            final_nearest_particle_min_m=float(distances.min()),
            final_nodes_with_fluid_inside_support=int(np.count_nonzero(distances < radius)),
            nominal_kernel_radius_m=radius)
        axes[1].plot(xp, support, label=f'Maximum kernel sum over {start:g}–{end:g} s')
        axes[1].axhline(.5, color='black', lw=.6, ls='--', label='Interpolation threshold')
        axes[1].set(xlabel='Distance from rear surface (D)', ylabel='Centreline kernel sum')
        axes[1].legend()
    axes[2].plot(times, np.array(volume)/volume[0])
    axes[2].set(xlabel='Time (s)', ylabel='Relative interior liquid area')
    fig.savefig(root/'wake.png', dpi=160)
    plt.close(fig)
    (root/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('root', type=Path)
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--computeforces', required=True, type=Path)
    args = parser.parse_args()
    steady = args.case in ('circle-re20', 'circle-re40')
    width, height, centre = CASES[args.case][:3]
    extract(args.root, args.bindir, args.computeforces, width, height, centre, steady)
    compare(args.root, args.case, centre)
