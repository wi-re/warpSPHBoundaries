"""Compare the two Re=10 channel trajectories with the Maple-verified startup solution."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_channel_drag import load_run, mass_weighted_profile
from plot_poiseuille import startup


def dual_profiles(directory):
    with (directory / 'RunPARTs.csv').open() as stream:
        outputs = list(csv.DictReader(stream, delimiter=';'))
    initial_ids = None
    for output in outputs:
        if not output['Part'].isdigit():
            continue
        part = int(output['Part'])
        path = directory / 'data' / f'PartCsv_{part:04d}.csv'
        with path.open() as stream:
            rows = csv.DictReader(stream, delimiter=';')
            particles = [{key.split(' [')[0]: value for key, value in row.items() if key}
                         for row in rows]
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
    for name, records in [('profiles', rows), ('metrics', metrics)]:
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
