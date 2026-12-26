"""Assess accepted states from one or two probe_crkWallControl bowShock recordings.

    python scripts/report_crk_squeeze.py RUN [MATCHED_RUN] --output results/squeeze

Read the raw HDF5 export and the independent accepted-step contact log. The gas
EOS is evaluated on the saved density and specific internal energy. Pressure
probes use the case's radius in initial spacings, on the exterior of the disc
near its forward and rear points. Lateral speed is measured in the gas ahead
of the disc within one disc radius of its centreline, with positive values
pointing away from that centreline. The initially central gas in front of the
disc is also followed by UID to measure actual lateral displacement. All
observations use the recording cadence of their source.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from report_crk_live import planar_history


FACES = ('left', 'right', 'bottom', 'top')
STATE_FIELDS = ('positions', 'velocities', 'densities', 'internalEnergies')


def contacts(root, config):
    path = root / 'contact.csv'
    measured = config['spec']['params']['wallRepresentation'] == 'reflected'
    if measured:
        rows, _ = planar_history(root, config)
    else:
        with path.open(newline='') as stream:
            rows = [{key: float(value) for key, value in row.items() if value}
                    for row in csv.DictReader(stream)]
    fields = ('t', 'gap', 'n', 'uid', 'energy')
    if len(rows) != config['execution']['acceptedSteps'] + 1 or len(rows) < 2:
        raise ValueError(f'{path}: need the initial and accepted contact rows')
    data = {key: np.array([row[key] for row in rows]) for key in fields}
    if (any(not np.isfinite(data[key]).all() for key in fields) or data['t'][0] != 0
            or np.any(np.diff(data['t']) <= 0)):
        raise ValueError(f'{path}: expected finite, increasing accepted times starting at zero')
    if np.any((data['gap'] < 0) != (data['n'] > 0)):
        raise ValueError(f'{path}: penetration count and minimum gap disagree')
    data['energy_change'] = data['energy'] - data['energy'][0]
    data['work'] = data['momentum_error'] = None
    if measured:
        data['work'] = np.array([0.] + [row['disc_work'] for row in rows[1:]])
        data['momentum_error'] = np.array([0.] + [row['momentum_residual'] for row in rows[1:]])
    return data


def get_geometry(spec):
    params = spec['params']
    if (spec['dim'] != 2 or not spec['caseName'].endswith('bowShock') or spec['scheme'] != 'CRKSPH'
            or spec['integrationScheme'] != 'rungeKutta2' or spec['periodic']
            or params['wallRepresentation'] not in ('sampled', 'reflected')):
        raise ValueError('Expected a nonperiodic planar CRKSPH midpoint bowShock recording')
    length, height = spec['L'], params['height']
    dx = length / spec['nx']
    return SimpleNamespace(length=length, height=height, dx=dx, radius=params['radius'],
                           start=np.array([params['startX'], params['startY']]),
                           speed=params['mach'] * math.sqrt(params['gamma'] * params['p0'] / params['rho0']),
                           gamma=params['gamma'], p0=params['p0'], probe=params['probeRadius'] * dx,
                           wall=params['wallRepresentation'])


def measure_frame(t, centre, fields, g, mass, initial_y, cohort, disc_gap):
    pos, vel, density, internal = fields
    pressure = (g.gamma - 1) * density * internal
    rel = pos - centre
    x, y = pos.T
    faces = np.column_stack((x, g.length - x, y + g.height / 2, g.height / 2 - y))
    box_gap = faces.min(axis=1)
    gas = (disc_gap >= 0) & (box_gap >= 0)
    nose, rear = (np.linalg.norm(rel - np.array([sign * g.radius, 0]), axis=1) for sign in (1, -1))
    wide_rear = gas & (rear < 2 * g.probe)
    nose, rear = gas & (nose < g.probe), gas & (rear < g.probe)
    forward = gas & (x > centre[0] + g.radius) & (abs(rel[:, 1]) < g.radius)
    outward = vel[forward, 1] * np.sign(rel[forward, 1])
    def median(mask):
        return float(np.median(pressure[mask]) / g.p0) if mask.any() else None

    dy = y[cohort] - initial_y[cohort]
    side = abs(rel[cohort, 1]) >= g.radius
    return dict(t=t, box_gap=float(box_gap.min()), face_gaps=faces.min(axis=0).tolist(),
                box_count=int(np.count_nonzero(box_gap < 0)), right_gap=float(g.length - centre[0] - g.radius),
                front_pressure=median(nose), rear_pressure=median(rear), front_rows=int(nose.sum()),
                rear_rows=int(rear.sum()), wide_rear_pressure=median(wide_rear),
                wide_rear_rows=int(wide_rear.sum()), lateral_rows=int(forward.sum()),
                outward_v=float(np.average(outward, weights=mass[forward])) if len(outward) else None,
                cohort_lateral_rms=float(np.sqrt(np.average(dy**2, weights=mass[cohort]))),
                cohort_outside_mass_fraction=float(mass[cohort][side].sum() / mass[cohort].sum()),
                energy=float(mass @ (internal + (vel**2).sum(axis=1) / 2)),
                disc_min=float(disc_gap.min()))


def load_run(root):
    paths = list(root.glob('*/trajectory.h5'))
    if len(paths) != 1:
        raise ValueError(f'{root}: expected a single trajectory.h5 in the run directory')
    path = paths[0]
    resolved = json.loads((root / 'resolved.json').read_text())
    spec = resolved['spec']
    g = get_geometry(spec)
    accepted = contacts(root, resolved)
    with h5py.File(path, 'r') as archive:
        if archive.attrs.get('initialCompletedStep', 0) != 0:
            raise ValueError(f'{root}: need a trajectory starting with the original gas')
        gas = archive['combinedKinds'][:] == 0
        uid = archive['combinedUIDs'][:]
        mass = archive['combinedMasses'][:][gas].astype(np.float64)
        initial = tuple(archive[name][:][gas] for name in
                        ('combinedPositions', 'combinedVelocities', 'combinedDensities', 'combinedSupports'))
        start = initial[0]
        cohort = (start[:, 0] > g.start[0] + g.radius) & (abs(start[:, 1] - g.start[1]) < g.radius)
        if not np.any(cohort) or np.any(mass <= 0):
            raise ValueError(f'{root}: missing initially central gas ahead of the disc or invalid mass')
        keys = sorted(archive['times'], key=lambda key: int(key.split('_')[1]))
        if not keys:
            raise ValueError(f'{root}: no saved accepted frames')
        frames = []
        for key in keys:
            t = float(archive['times'][key][0])
            index = int(key.split('_')[1]) + 1
            if index >= len(accepted['t']) or t != accepted['t'][index]:
                raise ValueError(f'{path}: {key} does not match the accepted contact clock')
            if 'frameUIDs' in archive and not np.array_equal(archive['frameUIDs'][key][:], uid):
                raise ValueError(f'{path}: {key} does not use the archived UID order')
            centre = disc_centre(archive, key, t, g)
            fields = [archive[name][key][:][gas].astype(np.float64) for name in STATE_FIELDS]
            if any(not np.isfinite(field).all() for field in fields):
                raise ValueError(f'{path}: nonfinite gas state in {key}')
            if min(fields[2].min(), fields[3].min()) <= 0:
                raise ValueError(f'{path}: nonpositive gas density or internal energy in {key}')
            distances = np.linalg.norm(fields[0] - centre, axis=1) - g.radius
            frame = measure_frame(t, centre, fields, g, mass, start[:, 1], cohort, distances)
            tolerance = 4 * np.finfo(start.dtype).eps * g.length
            # The archived positions are exact inputs. The solver norm and this
            # FP64 diagnostic can round a centre on the physical surface differently.
            count = accepted['n'][index]
            if (abs(frame['disc_min'] - accepted['gap'][index]) > tolerance
                    or not (np.count_nonzero(distances < -tolerance) <= count
                            <= np.count_nonzero(distances < tolerance))):
                raise ValueError(f'{path}: disc clearance disagrees with contact.csv in {key}')
            if not math.isclose(frame['energy'], accepted['energy'][index], rel_tol=1e-12):
                raise ValueError(f'{path}: gas energy disagrees with contact.csv in {key}')
            frames.append(frame)
    return SimpleNamespace(root=root, path=path, spec=spec, g=g, accepted=accepted, frames=frames,
                           keys=keys, gas=gas, initial=(*initial, mass), cohort_count=int(cohort.sum()))


def disc_centre(archive, key, t, g):
    if g.wall == 'sampled':
        return (g.start + np.array([g.speed * t, 0])).astype(archive['combinedPositions'].dtype)
    return archive['rigidBodyTrajectories'][key].attrs['rigidBody_01_centerOfMass']


def check_match(a, b):
    case_params = ('height', 'startX', 'startY', 'radius', 'mach', 'gamma', 'rho0', 'p0', 'probeRadius')
    controls = ('nx', 'L', 'n_h', 'kernel', 'precision', 'supportMode', 'cflFactor', 'adaptiveDt', 'dt',
                'schemeOverrides')
    if (a.path.samefile(b.path) or any(a.spec[key] != b.spec[key] for key in controls)
            or any(a.spec['params'][key] != b.spec['params'][key] for key in case_params)
            or not all(np.array_equal(x, y) for x, y in zip(a.initial, b.initial))):
        raise ValueError('Comparison needs distinct runs with matched gas initial states and controls')


def summarize(run):
    c, frames, g = run.accepted, run.frames, run.g
    deepest = int(c['gap'].argmin())
    crossed = np.flatnonzero(c['n'] > 0)
    first = int(crossed[0]) if crossed.size else None
    outer = min(frames, key=lambda frame: frame['box_gap'])
    end = frames[-1]
    work = c['work']
    peak_v = max((f for f in frames if f['outward_v'] is not None),
                 key=lambda f: f['outward_v'], default=None)
    return dict(run=str(run.root), representation=g.wall, mach=run.spec['params']['mach'],
                initial_spacing=g.dx, disc_speed=g.speed, accepted_steps=len(c['t']) - 1,
                accepted_end_time=float(c['t'][-1]), saved_frames=len(frames), saved_end_time=end['t'],
                first_disc_crossing=(dict(t=float(c['t'][first]), uid=int(c['uid'][first]),
                                          gap=float(c['gap'][first]))
                                     if first is not None else None),
                minimum_disc_clearance=float(c['gap'][deepest]), minimum_disc_clearance_time=float(c['t'][deepest]),
                maximum_disc_count=int(c['n'].max()), accepted_states_with_disc_penetration=int(crossed.size),
                min_outer_clearance_saved=outer['box_gap'], min_outer_clearance_time_saved=outer['t'],
                min_outer_face_clearance_saved={name: min(frame['face_gaps'][i] for frame in frames)
                                                for i, name in enumerate(FACES)},
                max_outer_penetration_count_saved=max(frame['box_count'] for frame in frames),
                min_nose_to_right_wall_gap_saved=min(frame['right_gap'] for frame in frames),
                final_gas_energy_change=float(c['energy_change'][-1]),
                final_disc_work=float(work[-1]) if work is not None else None,
                final_energy_minus_work=float(c['energy_change'][-1] - work[-1]) if work is not None else None,
                max_abs_energy_minus_work=float(np.abs(c['energy_change'] - work).max()) if work is not None else None,
                max_momentum_residual=(float(c['momentum_error'].max())
                                       if c['momentum_error'] is not None else None),
                initial_forward_strip_particles=run.cohort_count,
                peak_forward_outward_speed=peak_v['outward_v'] if peak_v else None,
                peak_forward_outward_speed_time=peak_v['t'] if peak_v else None,
                final_frame=end)


def snapshot(run, index):
    g, key = run.g, run.keys[index]
    t = run.frames[index]['t']
    with h5py.File(run.path, 'r') as archive:
        pos, vel, rho, internal = [archive[name][key][:][run.gas] for name in STATE_FIELDS]
        centre = disc_centre(archive, key, t, g)
    return pos, vel, (g.gamma - 1) * rho * internal / g.p0, centre


def draw_snapshot(ax, run, index, state, pressure_limit, label):
    g, frame = run.g, run.frames[index]
    pos, vel, pressure, centre = state
    x, y = pos.T
    point = ax.scatter(x, y, c=pressure, s=4, linewidths=0, cmap='viridis',
                       vmin=pressure_limit[0], vmax=pressure_limit[1], rasterized=True)
    ax.add_patch(Rectangle((0, -g.height / 2), g.length, g.height, fill=False, lw=1.1, zorder=3))
    ax.add_patch(Circle(centre, g.radius, ec='black', fc='none', lw=1.3, zorder=3))
    # Plot averaged gas velocities in fixed spatial bins to avoid drawing one
    # overlapping arrow for every particle. All maps share the arrow scale.
    bin_width = max(6 * g.dx, g.length / 22)
    cells = np.floor(pos / bin_width).astype(int)
    _, group, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    means = [np.bincount(group, weights=value) / count for value in (*pos.T, *vel.T)]
    take = count >= 3
    scale = 15 * g.speed / g.length
    arrows = ax.quiver(*(value[take] for value in means), angles='xy', scale_units='xy', scale=scale,
                       color='white', edgecolor='black', linewidth=0.3, width=0.003, zorder=2)
    key = ax.quiverkey(arrows, 0.92, 0.87, g.speed / 2, f'{g.speed / 2:g} speed units', labelpos='W',
                       color='black', coordinates='axes', labelcolor='black', fontproperties={'size': 8})
    key.text.set_bbox(dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.2'))
    margin = 2 * g.dx
    ax.set(xlim=(-margin, g.length + margin), ylim=(-g.height / 2 - margin, g.height / 2 + margin),
           aspect='equal', xlabel='x (length units)', ylabel='y (length units)',
           title=f'{label}, t = {frame["t"]:.3f}   |   nose gap = {frame["right_gap"]/g.dx:.1f} Δx₀')
    return point


def plot(runs, path):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    clearance, energy, pressure, lateral, *maps = axes.flat
    labels = {r.root: r.g.wall.capitalize() for r in runs}
    if len(runs) == 2 and runs[0].g.wall == runs[1].g.wall:
        labels = {r.root: f'{r.g.wall.capitalize()} {name}' for r, name in zip(runs, ('A', 'B'))}
    specs = zip(runs, ('#165e9f', '#b85318'))
    for run, color in specs:
        g, c, frames = run.g, run.accepted, run.frames
        t = [frame['t'] for frame in frames]
        label = labels[run.root]
        def draw(ax, times, values, name, style='-'):
            ax.plot(times, values, style, lw=1.5, color=color, label=f'{label} · {name}')
        draw(clearance, c['t'], c['gap'] / g.dx, 'disc')
        draw(clearance, t, [f['box_gap'] / g.dx for f in frames], 'outer walls', '--')
        draw(energy, c['t'], c['energy_change'], 'gas energy change')
        if c['work'] is not None:
            draw(energy, c['t'], c['work'], 'work on gas', '--')
        draw(pressure, t, [f['front_pressure'] for f in frames], 'nose')
        draw(pressure, t, [f['rear_pressure'] for f in frames], 'rear', '--')
        draw(lateral, t, [f['outward_v'] / g.speed if f['outward_v'] is not None else np.nan
                          for f in frames], 'gas ahead of nose')
    bounds = [np.abs(run.accepted['energy_change'] - run.accepted['work']).max()
              for run in runs if run.accepted['work'] is not None]
    if bounds:
        energy.text(0.98, 0.06, f'Max |ΔE − work| = {max(bounds):.2g}', transform=energy.transAxes,
                    ha='right', fontsize=9)
    if len(runs) == 1:
        fraction = runs[0].frames[-1]['cohort_outside_mass_fraction']
        lateral.text(0.03, 0.83, f'{fraction:.1%} of the initially central gas mass ahead of the disc\n'
                                 'had moved beyond one radius from the centreline at the end.',
                     transform=lateral.transAxes, va='top', fontsize=8)
    clearance.axhline(0, color='0.5', lw=0.8)
    pressure.axhline(1, color='0.5', lw=0.8)
    lateral.axhline(0, color='0.5', lw=0.8)
    for ax, title, unit in zip((clearance, energy, pressure, lateral),
                               ('Minimum gas centre clearance', 'Gas energy and disc work',
                                'Pressure near the disc', 'Outward gas motion ahead of the disc'),
                               ('Signed gap / Δx₀', 'Energy per unit depth', 'Median pressure / p₀',
                                'Mass-weighted outward speed / disc speed')):
        ax.set(title=title, xlabel='Accepted time', ylabel=unit)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    common = min(run.frames[-1]['t'] for run in runs)
    targets = [(runs[0], common / 2), (runs[0], common)] if len(runs) == 1 else [(r, common) for r in runs]
    selected = [(r, max(i for i, frame in enumerate(r.frames) if frame['t'] <= t)) for r, t in targets]
    states = [snapshot(r, i) for r, i in selected]
    limits = min(1, *(float(s[2].min()) for s in states)), max(1, *(float(s[2].max()) for s in states))
    for ax, (r, i), state in zip(maps, selected, states):
        points = draw_snapshot(ax, r, i, state, limits, labels[r.root])
    fig.colorbar(points, ax=maps, location='bottom', shrink=0.48, pad=0.06, label='Pressure / p₀')
    fig.suptitle(f'Gas displaced by a translating disc  |  Mach {runs[0].spec["params"]["mach"]:g}',
                 fontsize=15, weight='bold')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('matched_run', type=Path, nargs='?')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    runs = [load_run(path) for path in (args.run, args.matched_run) if path is not None]
    if len(runs) == 2:
        check_match(*runs)
    args.output.mkdir(parents=True, exist_ok=True)
    report = [summarize(run) for run in runs]
    plot(runs, args.output / 'squeeze.png')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for result in report:
        frame = result['final_frame']
        print(f'{result["representation"]}: {result["accepted_steps"]} accepted steps to '
              f't={result["accepted_end_time"]:.5g}, minimum disc gap {result["minimum_disc_clearance"]:.5g}, '
              f'minimum saved outer gap {result["min_outer_clearance_saved"]:.5g}, '
              f'final saved nose and rear p/p0 {frame["front_pressure"]}, {frame["rear_pressure"]}.')
        print(f'  Gas ΔE {result["final_gas_energy_change"]:.5g}, disc work {result["final_disc_work"]}, '
              f'peak outward speed {result["peak_forward_outward_speed"]}, '
              f'initial forward-strip mass moved outside |y − y_c| < R '
              f'{frame["cohort_outside_mass_fraction"]:.1%}.')


if __name__ == '__main__':
    main()
