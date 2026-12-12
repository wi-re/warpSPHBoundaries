"""Measure Re=100 cylinder forces, wake frequency, liquid volume and penetration."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_wake_loads import shedding, window_stats


def table(path, skip=0):
    with path.open() as stream:
        for _ in range(skip):
            next(stream)
        return list(csv.DictReader(stream, delimiter=';'))


def extract(root, partvtk, computeforces):
    probes = root/'probes'
    probes.mkdir(exist_ok=True)
    data = root/'run'/'data'
    def run_tool(tool, args, name):
        with (probes/f'{name}.log').open('w') as log:
            subprocess.run([tool, '-dirdata', data, '-threads:2', *args], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    for name, viscosity in [('total', '-viscoauto'), ('pressure', '-viscolam:0:1')]:
        run_tool(computeforces, ['-onlymk:10', viscosity, '-savecsv', probes/name], name)
    run_tool(partvtk, ['-savecsv', probes/'fluid', '-onlypos:-6.75:-0.1:-0.75:-2.5:0.1:0.75',
                       '-onlytype:-all,+fluid', '-vars:-all,+idp'], 'clearance')
    run_tool(partvtk, ['-files:70', '-savecsv', probes/'field', '-onlypos:-17:-0.1:-10:17:0.1:10',
                       '-onlytype:-all,+fluid', '-vars:-all,+idp,+rhop'], 'field')
    run_tool(partvtk, ['-savestatscsv', probes/'channel', '-onlypos:-17:-0.1:-10:17:0.1:10',
                       '-onlytype:-all,+fluid', '-vars:-all,+rhop,+vol'], 'interior')


def compare(root):
    run, probes = root/'run', root/'probes'
    outputs = table(run/'RunPARTs.csv')
    outputs = [row for row in outputs if row['Part'].isdigit()]
    times = np.array([float(row['TimeStep [s]']) for row in outputs])
    if abs(times[-1]-70.) > .01 or len(times) != 71:
        raise ValueError('Expected the complete 70 s cylinder run at 1 s output intervals')
    gauge_t, gauge_x, gauge_z = np.loadtxt(run/'GaugesForce_Cylinder.csv', delimiter=';', skiprows=1,
                                           usecols=(0, 2, 4)).T
    wake_t, wake_v = np.loadtxt(run/'GaugesVel_Wake.csv', delimiter=';', skiprows=1, usecols=(0, 3)).T
    approach_t, approach_u = np.loadtxt(run/'GaugesVel_Approach.csv', delimiter=';', skiprows=1, usecols=(0, 1)).T
    scale = .5  # rho=1 kg/m3, U=1 m/s and D=1 m, per unit span
    forces = {}
    for component in ('pressure', 'total'):
        fp, t, n, fx, fz = np.loadtxt(probes/f'{component}.csv', delimiter=';', skiprows=1,
                                      usecols=(0, 1, 2, 3, 5)).T
        np.testing.assert_array_equal(fp, np.arange(len(times)))
        np.testing.assert_allclose(t, times, atol=1e-6, rtol=0)
        assert np.all(n == 208)
        forces[component] = np.column_stack((fx, fz))/scale
    forces['viscous'] = forces['total'] - forces['pressure']
    late = (45., min(70., gauge_t[-1], wake_t[-1], approach_t[-1]))
    windows = {name: {axis: window_stats(times, v[:, k], *late) for k, axis in enumerate(('drag','lift'))}
               for name, v in forces.items()}
    # The solver force gauge samples pressure on accepted states at 0.05 s intervals.
    # Compare the two implementations only when they both wrote the same step.
    common = [i for i, t in enumerate(times) if np.min(abs(gauge_t-t)) <= 1.e-6]
    ref = np.array([gauge_x[np.argmin(abs(gauge_t-times[i]))] for i in common])/scale
    mismatch = ref - forces['pressure'][common, 0]

    stats = table(probes/'channel_stats.csv', skip=3)
    assert len(stats) == len(times)
    clearance = []
    for i, row in enumerate(stats):
        assert int(row['Part']) == i
        x, z = np.loadtxt(probes/f'fluid_{i:04d}.csv', delimiter=';', skiprows=4, usecols=(0, 2)).T
        gap = np.hypot(x+6., z)-.5
        clearance.append((times[i], gap.min(), np.count_nonzero(gap < 0),
                          int(row['Count']), int(row['Count'])*float(row['Vol_mean [m^3]']),
                          np.count_nonzero(np.hypot(x+3., z) < .1875)))
    clear = np.asarray(clearance)
    assert clear[0, 1] > 0
    np.savetxt(probes/'containment.csv', clear, delimiter=',', comments='',
               header='time_s,min_clearance_m,fluid_centres_inside,interior_fluid_count,interior_volume_m2,wake_probe_neighbours')
    late_frames = clear[:, 0] >= late[0]
    empty = int(np.count_nonzero(clear[late_frames, 5] == 0))
    result = dict(window_s=late, occupied_late_wake_frames=int(late_frames.sum())-empty,
                  late_wake_frames=int(late_frames.sum()), force_coefficients_45_to_70=windows, pressure_drag_gauge_45_to_70=window_stats(
                  gauge_t, gauge_x/scale, *late), pressure_gauge_vs_postprocess=dict(
                  matched_frames=len(common), max_abs_drag_coefficient_difference=float(np.max(abs(mismatch)))),
                  shedding_from_pressure_lift=shedding(gauge_t, gauge_z/scale, late[0]),
                  shedding_from_wake_velocity=shedding(wake_t, wake_v, late[0]) if empty == 0 else None,
                  approach_streamwise_m_s=window_stats(approach_t, approach_u, *late),
                  minimum_clearance_m=clear[:, 1].min(), max_centres_in_cylinder=int(clear[:, 2].max()),
                  initial_interior_volume_m2=clear[0, 4], final_interior_volume_m2=clear[-1, 4],
                  simulation_exclusions={key:sum(int(row[key].replace(',', '')) for row in outputs)
                                         for key in ('NpOutPos','NpOutRho','NpOutMov')},
                  steps=sum(int(row['Steps'].replace(',', '')) for row in outputs))
    x, z, rho = np.loadtxt(probes/'field_0070.csv', delimiter=';', skiprows=4, usecols=(0, 2, 4)).T
    result['nearest_final_particle_to_wake_gauge_m'] = float(np.min(np.hypot(x+3., z)))
    xbins = np.linspace(-17, 17, 137)
    zbins = np.linspace(-10, 10, 81)
    # Sum reconstructed particle volume in quarter-diameter squares, per unit span.
    area, _, _ = np.histogram2d(x, z, (xbins, zbins), weights=.0625**2/rho)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), layout='constrained')
    field = ax.pcolormesh(xbins, zbins, area.T/.25**2, cmap='viridis', vmin=0, vmax=1.2)
    ax.add_patch(plt.Circle((-6, 0), .5, facecolor='white', edgecolor='black'))
    ax.plot(-3, 0, marker='+', color='red', label='Wake probe')
    ax.legend()
    ax.set(xlabel='Streamwise position (m)', ylabel='Transverse position (m)',
           title='Reconstructed fluid volume per bin at 70 s', aspect='equal')
    fig.colorbar(field, ax=ax, label='Fluid area / bin area')
    fig.savefig(root/'fluid-coverage.png', dpi=150)
    plt.close(fig)
    (root/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8,6.5), layout='constrained')
    axes[0].plot(times, forces['total'][:, 0], label='Total')
    axes[0].plot(gauge_t, gauge_x/scale, label='Pressure', lw=.7)
    axes[0].axhline(1.315, ls='--', color='black', label='Qu et al., total')
    axes[0].set_ylabel('Drag coefficient')
    axes[0].legend(ncols=3)
    axes[1].plot(gauge_t, gauge_z/scale, lw=.7)
    axes[1].set_ylabel('Pressure lift coefficient')
    axes[2].plot(wake_t, wake_v)
    axes[2].set(xlabel='Time (s)', ylabel='Wake transverse\nvelocity (m/s)')
    for ax in axes:
        ax.axvspan(*late, color='grey', alpha=.12)
    fig.savefig(root/'wake.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partvtk', required=True, type=Path)
    parser.add_argument('--computeforces', required=True, type=Path)
    args = parser.parse_args()
    extract(args.root, args.partvtk, args.computeforces)
    compare(args.root)
