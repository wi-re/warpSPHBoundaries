"""Compare the two Re=10 channel trajectories with the Maple-verified startup solution."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_channel_drag import load_run, mass_weighted_profile
from plot_poiseuille import startup


def dual_particles(path):
    with path.open() as stream:
        return [{key.split(' [')[0]: value for key, value in row.items() if key}
                for row in csv.DictReader(stream, delimiter=';')]


def dual_options(directory):
    return dict(line.strip().split('=', 1) for line in (directory / 'Run.out').read_text().splitlines()
                if '=' in line)


def check_initialization(dual, warp, run):
    """Check physical rows in the two coordinate charts, before either solver steps."""
    options = dual_options(dual)
    expected = {'Boundary': '"mDBC"', 'SlipMode': '"No-slip"', 'StepAlgorithm': '"Symplectic"',
                'Viscosity': '"Laminar"', 'DensityDiffusion': '"Molteni and Colagrossi 2009"',
                'Shifting': '"Full"' if run['shifting'] else '"None"',
                'No Penetration': {'finalize': 'True', 'off': 'False'}[run['contact']],
                'Kernel': {'Wendland2': '"Wendland"', 'CubicSpline': '"CubicSpline"'}[run['kernel']]}
    for key, value in expected.items():
        if options.get(key) != value:
            raise ValueError(f'DualSPHysics {key}={options.get(key)}, expected {value}')
    for key, value in [('FixedDt', run['initial_dt']), ('KernelSize', run['support']),
                       ('Cs0', run['c0']), ('Visco', run['drive_scale_nu']), ('Dp', run['dx']),
                       ('RhopZero', run['rest_density']), ('DensityDiffusionValue', .1), ('Gamma', 7.)]:
        np.testing.assert_allclose(float(options[key]), value, rtol=2e-7, atol=0, err_msg=key)
    if run['shifting']:
        np.testing.assert_equal(float(options['ShiftCoef']), -2.)
    manifest = json.loads((warp / 'resolvedConfiguration.json').read_text())
    scheme = manifest['solverConfig']
    for key, expected_value in [('densityDiffusionTerm', 'dualsphysicsDDT1'),
                                ('viscousTerm', 'dualsphysicsLaminar'), ('densityDelta', .1)]:
        np.testing.assert_equal(scheme['diffusionParams'][key], expected_value)
    np.testing.assert_equal(scheme['mdbcDensityScheme'], 'english2025')
    np.testing.assert_equal(scheme['mdbcNoPenShiftMode'], run['contact'])
    np.testing.assert_equal(scheme['shiftProperties']['active'], run['shifting'])
    np.testing.assert_equal(scheme['shiftProperties']['scheme'], 'dualsphysicsFull')
    np.testing.assert_equal(scheme['pressureForceTerm'], 'dualsphysicsCubic' if run['kernel'] == 'CubicSpline' else 'nonConservative')
    acceleration = np.fromstring(options['Gravity'].strip('()'), sep=',')
    np.testing.assert_allclose(acceleration, [run['body_acceleration'], 0., 0.], atol=0, rtol=2e-7)
    rows = dual_particles(dual / 'data/PartCsv_0000.csv')
    dual_types = np.array([int(row['Type']) for row in rows])
    positions = np.array([[float(row['Pos.x']), float(row['Pos.z'])] for row in rows])
    velocities = np.array([[float(row['Vel.x']), float(row['Vel.z'])] for row in rows])
    densities = np.array([float(row['Rho']) for row in rows])
    # Sorting by site avoids ordering differences from particle sorting and
    # roundoff in particles that belong to the same lattice column.
    def site_order(points):
        cells = np.rint(points / run['dx'] - .5).astype(int)
        if len(np.unique(cells, axis=0)) != len(points):
            raise ValueError('Duplicate initial lattice site')
        return np.lexsort((cells[:, 1], cells[:, 0]))

    receipt = {}
    with np.load(warp / 'initial.npz') as initial:
        chart = initial['positions'].astype(float) + [run['period'] / 2, run['gap'] / 2]
        np.testing.assert_array_equal(np.unique(dual_types), [0, 3])
        np.testing.assert_array_equal(np.unique(initial['kinds']), [0, 1])
        for label, wt, dt, mass in [('fluid', 0, 3, 'MassFluid'), ('wall', 1, 0, 'MassBound')]:
            w = np.flatnonzero(initial['kinds'] == wt)
            d = np.flatnonzero(dual_types == dt)
            w, d = w[site_order(chart[w])], d[site_order(positions[d])]
            # GenCase CSV prints single-precision coordinates. Allow one FP32
            # ulp at the channel length scale for translation and printing.
            np.testing.assert_allclose(chart[w], positions[d], rtol=0, atol=np.finfo('f4').eps * run['gap'])
            np.testing.assert_array_equal(initial['velocities'][w], velocities[d])
            np.testing.assert_array_equal(initial['densities'][w], densities[d])
            np.testing.assert_allclose(initial['masses'][w], float(options[mass]), rtol=2e-7, atol=0)
            np.testing.assert_allclose(initial['supports'][w], float(options['KernelSize']), rtol=2e-7, atol=0)
            receipt[label] = dict(particles=len(w), max_coordinate_difference_m=float(abs(chart[w] - positions[d]).max()))
    return receipt


def dual_profiles(directory):
    with (directory / 'RunPARTs.csv').open() as stream:
        outputs = list(csv.DictReader(stream, delimiter=';'))
    initial_ids = None
    for output in outputs:
        if not output['Part'].isdigit():
            continue
        part = int(output['Part'])
        path = directory / 'data' / f'PartCsv_{part:04d}.csv'
        particles = dual_particles(path)
        fluid = [p for p in particles if int(p['Type']) == 3]
        ids = sorted(int(p['Idp']) for p in fluid)
        if initial_ids is None:
            initial_ids = ids
        if len(ids) != len(set(ids)) or ids != initial_ids:
            raise ValueError(f'Fluid particle identities changed at DualSPHysics output {part}.')
        yield float(output['TimeStep [s]']), np.array([
            [float(p['Pos.z']), float(p['Vel.x']), float(p['Vel.z'])] for p in fluid])


def compare(dual, warp, output):
    run, history, profiles = load_run(warp.parent, warp.name)
    peak = run['body_acceleration'] * run['gap']**2 / (8 * run['drive_scale_nu'])
    output.mkdir(parents=True, exist_ok=True)
    if run.get('dualsphysics'):
        initial = check_initialization(dual, warp, run)
        (output / 'initialization.json').write_text(json.dumps(initial, indent=2) + '\n')
    metrics = []
    rows = []
    cross = {r['t']: r['rms_crossflow'] for r in history}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    ax_bulk, ax_error, ax_wall, ax_cross = axes.flat
    grid = np.linspace(0, 20, 101)
    ax_bulk.plot(grid, [startup(run, t)[1] for t in grid], color='black', label='Exact')
    dual_data = list(dual_profiles(dual))
    warp_data = []
    for profile in profiles:
        y, u, mass = np.asarray(profile['samples']).T
        if not np.all(mass == mass[0]):
            raise ValueError('This comparison requires the equal-mass channel lattice.')
        warp_data.append((profile['t'], np.column_stack((y + run['gap'] / 2, u))))
    for solver, data in [('DualSPHysics', dual_data), ('warpSPH', warp_data)]:
        if not data or data[0][0] != 0 or abs(data[-1][0] - 20) > .01:
            raise ValueError(f'{solver} trajectory must cover startup through 20 s.')
        for time, state in data:
            height, velocity = state[:, :2].T
            if len(height) != run['fluid_count'] or not np.isfinite(state).all():
                raise ValueError(f'{solver} has missing or nonfinite particles at {time}.')
            inside = (height >= 0) & (height < run['gap'])
            samples = np.column_stack((height[inside] - run['gap'] / 2, velocity[inside],
                                       np.ones(inside.sum())))
            y, u = mass_weighted_profile(run, {'samples': samples})
            unique_height, index = np.unique(height[inside], return_inverse=True)
            particle_exact = startup(run, time, unique_height)[0][index]
            exact, bulk, _ = startup(run, time, y)
            error = u - exact
            for h, v, e in zip(y, u, exact, strict=True):
                rows.append(dict(solver=solver, time_s=time, height_m=h, u_m_s=v, exact_m_s=e))
            metrics.append(dict(solver=solver, time_s=time, particles=len(height),
                                outside_particles=int((~inside).sum()), min_clearance_m=np.minimum(height, run['gap'] - height).min(),
                                occupied_rows=len(y), bulk_m_s=velocity.mean(),
                                rms_particle_error_over_peak=np.sqrt(np.mean((velocity[inside] - particle_exact)**2))/peak,
                                exact_bulk_m_s=bulk, rms_profile_error_over_peak=np.sqrt(np.mean(error**2))/peak,
                                bottom_row_m_s=u[0], bottom_row_exact_m_s=exact[0],
                                top_row_m_s=u[-1], top_row_exact_m_s=exact[-1],
                                rms_crossflow_m_s=(float(np.sqrt(np.mean(state[:, 2]**2)))
                                                   if solver == 'DualSPHysics' else cross[time])))
        selected = [r for r in metrics if r['solver'] == solver]
        ax_bulk.plot([r['time_s'] for r in selected], [r['bulk_m_s'] for r in selected],
                     'o' if solver == 'warpSPH' else '--', label=solver, markersize=4)
        ax_error.plot(1000 * error, y, label=solver)
        times = [r['time_s'] for r in selected]
        ax_wall.plot(times, [r['bottom_row_m_s'] - r['bottom_row_exact_m_s'] for r in selected],
                     'o' if solver == 'warpSPH' else '--', label=solver, markersize=4)
        if solver == 'warpSPH':
            ax_cross.semilogy([r['t'] for r in history[1:]], [r['rms_crossflow'] or np.nan for r in history[1:]],
                              label=solver, lw=.8)
        else:
            ax_cross.semilogy(times[1:], [r['rms_crossflow_m_s'] for r in selected[1:]], 'o--',
                              markersize=3, label=solver)
    ax_bulk.set(xlabel='Time (s)', ylabel='Bulk streamwise velocity (m/s)')
    ax_error.axvline(0, color='0.5', lw=.8)
    ax_error.set(xlabel='Streamwise velocity error at 20 s (mm/s)', ylabel='Height above floor (m)')
    ax_wall.set(xlabel='Time (s)', ylabel='Bottom-row streamwise velocity error (m/s)')
    ax_cross.set(xlabel='Time (s)', ylabel='RMS transverse velocity (m/s)')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(output / 'velocity.png', dpi=180)
    plt.close(fig)
    tables = [('profiles', rows), ('metrics', metrics)]
    if run.get('dualsphysics'):
        differences = []
        dual_by_time = dict(dual_data)
        nrows = round(run['gap'] / run['dx'])

        def bin_velocity(frame):
            height, velocity = frame[:, :2].T
            bins = np.floor(height / run['dx']).astype(int)
            inside = (bins >= 0) & (bins < nrows)
            count = np.bincount(bins[inside], minlength=nrows)
            total = np.bincount(bins[inside], weights=velocity[inside], minlength=nrows)
            return np.divide(total, count, where=count > 0, out=np.full(nrows, np.nan))

        for time, state in warp_data:
            if time not in dual_by_time:
                raise ValueError(f'Missing DualSPHysics output for matched fixed-step frame at {time} s')
            other = dual_by_time[time]
            warp_u, dual_u = bin_velocity(state), bin_velocity(other)
            common = np.isfinite(warp_u) & np.isfinite(dual_u)
            if not common.any():
                raise ValueError(f'The two channel profiles have no common occupied bins at {time} s')
            error = warp_u[common] - dual_u[common]
            differences.append(dict(time_s=time, bulk_difference_m_s=state[:, 1].mean()-other[:, 1].mean(),
                                    warp_occupied_rows=np.isfinite(warp_u).sum(), dual_occupied_rows=np.isfinite(dual_u).sum(),
                                    common_occupied_rows=common.sum(),
                                    rms_row_difference_m_s=np.sqrt(np.mean(error**2)),
                                    max_abs_row_difference_m_s=abs(error).max()))
        tables.append(('solver_difference', differences))
    for name, records in tables:
        with (output / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dual_run', type=Path)
    parser.add_argument('warp_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.dual_run, args.warp_run, args.output)
