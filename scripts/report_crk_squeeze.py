"""Assess matched probe_crkWallControl bowShock recordings.

    python scripts/report_crk_squeeze.py RUN [MATCHED_RUN ...] --output results/squeeze

Read the raw HDF5 export and the independent accepted-step contact log. Use
the saved pressure-energy PESPH pressure or evaluate the ideal-gas EOS on
saved density and specific internal energy for the other schemes. Pressure
probes use the case's radius in initial spacings, on the exterior of the disc
near its forward and rear points. Lateral speed is measured in the gas ahead
of the disc within one disc radius of its centreline, with positive values
pointing away from that centreline. The initially central gas in front of the
disc is also followed by UID to measure actual lateral displacement. All
observations use the recording cadence of their source. MFV uses the accepted
mass of each finite-volume cell. Its UID cohort follows cells, and the final
mass carried by those cells can differ from their initial mass. Comparisons
of three or more runs report field diagnostics from the nearest saved frame
and cumulative work and impulse at the requested physical times.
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

from report_crk_live import (MESHLESS_INTEGRATORS, REFLECTED_MOVING_SCHEMES, planar_frame_mass,
                             planar_history, planar_mass_summary)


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
        for field in ('gas_impulse_disc_x', 'gas_impulse_box_x'):
            data[field] = np.array([0.] + [row[field] for row in rows[1:]])
        data['work'] = np.array([0.] + [row['disc_work'] for row in rows[1:]])
        data['momentum_error'] = np.array([0.] + [row['momentum_residual'] for row in rows[1:]])
    return data


def get_geometry(spec, integrator):
    params = spec['params']
    scheme = spec['scheme']
    wall = params['wallRepresentation']
    supported = ((wall == 'sampled' and scheme == 'CRKSPH')
                 or (wall == 'reflected' and scheme in REFLECTED_MOVING_SCHEMES))
    meshless = scheme in MESHLESS_INTEGRATORS
    if (spec['dim'] != 2 or not spec['caseName'].endswith('bowShock') or spec['periodic'] or not supported
            or integrator != MESHLESS_INTEGRATORS.get(scheme, 'Midpoint')
            or (not meshless and spec['integrationScheme'] != 'rungeKutta2')):
        raise ValueError('Expected a supported nonperiodic planar bowShock recording')
    length, height = spec['L'], params['height']
    dx = length / spec['nx']
    return SimpleNamespace(length=length, height=height, dx=dx, radius=params['radius'],
                           start=np.array([params['startX'], params['startY']]),
                           speed=params['mach'] * math.sqrt(params['gamma'] * params['p0'] / params['rho0']),
                           gamma=params['gamma'], p0=params['p0'], probe=params['probeRadius'] * dx,
                           scheme=scheme, wall=wall)


def read_pressure(archive, key, gas, g, density, internal):
    if g.scheme == 'PESPH':
        if 'pressures' not in archive or key not in archive['pressures']:
            raise ValueError(f'{archive.filename}: pressure-energy PESPH pressure missing in {key}')
        return archive['pressures'][key][gas].astype(np.float64)
    return (g.gamma - 1) * density * internal


def measure_frame(t, centre, fields, pressure, g, mass, initial_y, cohort, disc_gap):
    pos, vel, _, internal = fields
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
    wake = gas & (rel[:, 0] < -g.radius) & (rel[:, 0] > -2 * g.radius) & (abs(rel[:, 1]) < g.radius)
    wake_vx = float(np.average(vel[wake, 0], weights=mass[wake])) if wake.any() else None
    wake_reverse = float(np.average(vel[wake, 0] < 0, weights=mass[wake])) if wake.any() else None
    speeds = np.linalg.norm(vel, axis=1)
    kinetic = float(np.sum(mass * speeds**2) / 2)
    fast = int(np.argmax(speeds))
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
                wake_vx=wake_vx, wake_reverse_mass_fraction=wake_reverse, wake_rows=int(wake.sum()),
                kinetic_energy=kinetic, max_gas_speed=float(speeds[fast]),
                max_speed_offset_over_R=(rel[fast] / g.radius).tolist(),
                p95_row_speed=float(np.percentile(speeds, 95)),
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
    if resolved['case'] != 'bowShock':
        raise ValueError(f'{root}: expected the registered bowShock case')
    spec = resolved['spec']
    g = get_geometry(spec, resolved['integrator']['name'])
    accepted = contacts(root, resolved)
    with h5py.File(path, 'r') as archive:
        if archive.attrs.get('initialCompletedStep', 0) != 0:
            raise ValueError(f'{root}: need a trajectory starting with the original gas')
        gas = archive['combinedKinds'][:] == 0
        uid = archive['combinedUIDs'][:]
        initial_mass = archive['combinedMasses'][:][gas].astype(np.float64)
        initial = tuple(archive[name][:][gas] for name in
                        ('combinedPositions', 'combinedVelocities', 'combinedDensities', 'combinedSupports'))
        start = initial[0]
        cohort = (start[:, 0] > g.start[0] + g.radius) & (abs(start[:, 1] - g.start[1]) < g.radius)
        if not np.any(cohort) or not np.isfinite(initial_mass).all() or np.any(initial_mass <= 0):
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
            pressure = read_pressure(archive, key, gas, g, *fields[2:])
            if any(not np.isfinite(field).all() for field in (*fields, pressure)):
                raise ValueError(f'{path}: nonfinite gas state in {key}')
            if min(fields[2].min(), fields[3].min(), pressure.min()) <= 0:
                raise ValueError(f'{path}: nonpositive gas density, internal energy or pressure in {key}')
            distances = np.linalg.norm(fields[0] - centre, axis=1) - g.radius
            mass = (planar_frame_mass(archive, key, initial_mass, g.scheme)
                    if g.scheme in MESHLESS_INTEGRATORS else initial_mass)
            frame = measure_frame(t, centre, fields, pressure, g, mass, start[:, 1], cohort, distances)
            if g.scheme in MESHLESS_INTEGRATORS:
                frame.update(gas_mass=float(mass.sum()), min_gas_row_mass=float(mass.min()))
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
    return SimpleNamespace(root=root, path=path, spec=spec, solver=resolved['solverConfig'],
                           integrator=resolved['integrator']['name'], g=g, accepted=accepted, frames=frames,
                           keys=keys, gas=gas, initial=(*initial, initial_mass), cohort_count=int(cohort.sum()))


def disc_centre(archive, key, t, g):
    if g.wall == 'sampled':
        return (g.start + np.array([g.speed * t, 0])).astype(archive['combinedPositions'].dtype)
    return archive['rigidBodyTrajectories'][key].attrs['rigidBody_01_centerOfMass']


def check_match(a, b):
    case_params = ('height', 'startX', 'startY', 'radius', 'mach', 'gamma', 'rho0', 'p0', 'probeRadius')
    controls = ('nx', 'L', 'n_h', 'kernel', 'precision', 'supportMode', 'cflFactor', 'adaptiveDt', 'dt')
    if a.g.scheme == b.g.scheme:
        controls += ('schemeOverrides',)
    # Different thermodynamic or volume closures can give different initial
    # density/support diagnostics at identical prescribed positions, speeds and masses.
    closure = {'PESPH': 'pressure-volume', **dict.fromkeys(MESHLESS_INTEGRATORS, 'number-volume')}
    cross_closure = closure.get(a.g.scheme) != closure.get(b.g.scheme)
    initial_fields = (0, 1, 4) if cross_closure else range(5)
    if (a.path.samefile(b.path) or any(a.spec[key] != b.spec[key] for key in controls)
            or any(a.spec['params'][key] != b.spec['params'][key] for key in case_params)
            or not all(np.array_equal(a.initial[i], b.initial[i]) for i in initial_fields)):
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
    output = dict(run=str(run.root), scheme=g.scheme, representation=g.wall, mach=run.spec['params']['mach'],
                pressure_source='saved pressure-energy pressure' if g.scheme == 'PESPH' else 'ideal-gas EOS',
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
                initial_gas_energy=float(c['energy'][0]), final_gas_energy_change=float(c['energy_change'][-1]),
                final_disc_work=float(work[-1]) if work is not None else None,
                final_energy_minus_work=float(c['energy_change'][-1] - work[-1]) if work is not None else None,
                max_abs_energy_minus_work=float(np.abs(c['energy_change'] - work).max()) if work is not None else None,
                max_momentum_residual=(float(c['momentum_error'].max())
                                       if c['momentum_error'] is not None else None),
                initial_forward_strip_particles=run.cohort_count,
                peak_forward_outward_speed=peak_v['outward_v'] if peak_v else None,
                peak_forward_outward_speed_time=peak_v['t'] if peak_v else None,
                final_frame=end)
    if g.scheme in MESHLESS_INTEGRATORS:
        output.update(planar_mass_summary(run.initial[4], frames, g.scheme))
    return output


def snapshot(run, index):
    g, key = run.g, run.keys[index]
    t = run.frames[index]['t']
    with h5py.File(run.path, 'r') as archive:
        pos, vel, rho, internal = [archive[name][key][:][run.gas] for name in STATE_FIELDS]
        centre = disc_centre(archive, key, t, g)
        pressure = read_pressure(archive, key, run.gas, g, rho, internal)
    return pos, vel, pressure / g.p0, centre


def draw_snapshot(ax, run, index, state, pressure_limit, label, *, compact=False):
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
    title = f'{label}  |  t = {frame["t"]:.4f}'
    if not compact:
        title += f'  |  nose gap = {frame["right_gap"]/g.dx:.1f} Δx₀'
    ax.set(xlim=(-margin, g.length + margin), ylim=(-g.height / 2 - margin, g.height / 2 + margin),
           aspect='equal', xlabel='x (length units)', ylabel='y (length units)', title=title)
    return point


def plot(runs, path):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout='constrained')
    clearance, energy, pressure, lateral, *maps = axes.flat
    labels = {r.root: r.g.wall.capitalize() for r in runs}
    if len(runs) == 2:
        if runs[0].g.scheme != runs[1].g.scheme:
            labels = {r.root: r.g.scheme if runs[0].g.wall == runs[1].g.wall
                      else f'{r.g.wall.capitalize()} {r.g.scheme}' for r in runs}
        elif runs[0].g.wall == runs[1].g.wall:
            labels = {r.root: f'{r.g.wall.capitalize()} {name}' for r, name in zip(runs, ('A', 'B'), strict=True)}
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
    balances = [(labels[run.root], np.abs(run.accepted['energy_change'] - run.accepted['work']).max())
                for run in runs if run.accepted['work'] is not None]
    if balances:
        errors = '\n'.join(f'{label}  {value:.2g}' for label, value in balances)
        energy.text(0.98, 0.06, f'Max |ΔE − work|\n{errors}', transform=energy.transAxes,
                    ha='right', va='bottom', fontsize=9)
    if len(runs) == 1:
        fraction = runs[0].frames[-1]['cohort_outside_mass_fraction']
        if runs[0].g.scheme == 'MFV':
            message = (f'{fraction:.1%} of the final mass in initially central cells ahead of the disc\n'
                       'was beyond one radius from the centreline.')
        else:
            message = (f'{fraction:.1%} of the initially central gas mass ahead of the disc\n'
                       'had moved beyond one radius from the centreline at the end.')
        lateral.text(0.03, 0.83, message, transform=lateral.transAxes, va='top', fontsize=8)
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
    selected = [(r, min(range(len(r.frames)), key=lambda i: abs(r.frames[i]['t'] - t))) for r, t in targets]
    states = [snapshot(r, i) for r, i in selected]
    limits = min(1, *(float(s[2].min()) for s in states)), max(1, *(float(s[2].max()) for s in states))
    for ax, (r, i), state in zip(maps, selected, states):
        points = draw_snapshot(ax, r, i, state, limits, labels[r.root])
    fig.colorbar(points, ax=maps, location='bottom', shrink=0.48, pad=0.06, label='Pressure / p₀')
    fig.suptitle(f'Gas displaced by a translating disc  |  Mach {runs[0].spec["params"]["mach"]:g}',
                 fontsize=15, weight='bold')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def nearest_frame(run, time):
    return min(range(len(run.frames)), key=lambda index: abs(run.frames[index]['t'] - time))


def comparison_label(run):
    if run.g.scheme in MESHLESS_INTEGRATORS:
        return f'{run.g.scheme} O{run.solver["order"]}'
    return run.g.scheme


def matched_dynamics(runs, times, map_time, output):
    if any(run.g.wall != 'reflected' for run in runs):
        raise ValueError('Multi-scheme comparison requires measured reflected disc and box loads')
    labels = [comparison_label(run) for run in runs]
    if len(set(labels)) != len(labels):
        raise ValueError('Multi-scheme comparison needs distinct scheme and reconstruction labels')
    common = min(run.accepted['t'][-1] for run in runs)
    if times is None:
        times = [fraction * common for fraction in (0.25, 0.5, 0.75, 1.0)]
    map_time = times[-1] if map_time is None else map_time
    if any(not 0 < t <= common for t in (*times, map_time)):
        raise ValueError('A comparison time must be within every accepted trajectory')
    records = []
    for run, label in zip(runs, labels, strict=True):
        c = run.accepted
        data = []
        for time in times:
            f = run.frames[nearest_frame(run, time)]
            record = dict(requested_time=time, saved_time=f['t'], time_offset=f['t'] - time,
                          nose_gap_over_radius=f['right_gap'] / run.g.radius,
                          nose_pressure_over_p0=f['front_pressure'], rear_pressure_over_p0=f['rear_pressure'],
                          nose_rows=f['front_rows'], rear_rows=f['rear_rows'], wake_rows=f['wake_rows'],
                          outward_speed_over_U=f['outward_v'] / run.g.speed if f['outward_v'] is not None else None,
                          wake_streamwise_velocity_over_U=f['wake_vx'] / run.g.speed if f['wake_vx'] is not None else None,
                          wake_reverse_mass_fraction=f['wake_reverse_mass_fraction'],
                          kinetic_energy=f['kinetic_energy'], max_gas_speed_over_U=f['max_gas_speed'] / run.g.speed,
                          max_speed_offset_over_R=f['max_speed_offset_over_R'],
                          p95_row_speed_over_U=f['p95_row_speed'] / run.g.speed,
                          cohort_lateral_rms_over_R=f['cohort_lateral_rms'] / run.g.radius,
                          cohort_outside_mass_fraction=f['cohort_outside_mass_fraction'])
            for key in ('energy_change', 'work', 'gas_impulse_disc_x', 'gas_impulse_box_x'):
                record[key] = float(np.interp(time, c['t'], c[key]))
            data.append(record)
        reversal = next(([a['t'], b['t']] for a, b in zip(run.frames, run.frames[1:])
                         if a['wake_vx'] is not None and b['wake_vx'] is not None
                         and a['wake_vx'] > 0 >= b['wake_vx']), None)
        records.append(dict(label=label, source=str(run.root), integrator=run.integrator,
                            first_wake_reversal_bracket=reversal, records=data,
                            map_saved_time=run.frames[nearest_frame(run, map_time)]['t']))
    (output / 'matched.json').write_text(json.dumps(dict(map_time=map_time, runs=records), indent=2,
                                                     allow_nan=False) + '\n')

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    nose, rear, wake, lateral, impulse, work = axes.flat
    for i, (run, label) in enumerate(zip(runs, labels, strict=True)):
        c = run.accepted
        f = run.frames
        t = [frame['t'] for frame in f]
        color = plt.get_cmap('tab10')(i)
        style = '--' if run.g.scheme in MESHLESS_INTEGRATORS else '-'
        kw = dict(color=color, linestyle=style, linewidth=1.8, label=label)
        nose.plot(t, [row['front_pressure'] for row in f], **kw)
        rear.plot(t, [row['rear_pressure'] for row in f], **kw)
        wake.plot(t, [row['wake_vx'] / run.g.speed if row['wake_vx'] is not None else np.nan for row in f], **kw)
        lateral.plot(t, [row['outward_v'] / run.g.speed if row['outward_v'] is not None else np.nan for row in f], **kw)
        impulse.plot(c['t'], c['gas_impulse_disc_x'], **kw)
        impulse.plot(c['t'], c['gas_impulse_box_x'], **kw)
        work.plot(c['t'], c['work'], **kw)
    for ax, (title, ylabel) in zip(axes.flat, (
            ('Disc nose', 'Median pressure / p₀'), ('Disc rear', 'Median pressure / p₀'),
            ('Gas in the wake', 'Mean streamwise velocity / U'),
            ('Lateral motion ahead', 'Mean outward velocity / U'),
            ('Streamwise gas impulse from disc (+) and box (−)', 'Momentum per unit depth'),
            ('Disc work on the gas', 'Energy per unit depth')), strict=True):
        ax.set(title=title, xlabel='Time', ylabel=ylabel, xlim=(0, common))
        ax.grid(alpha=0.22)
    for ax, level in ((nose, 1), (rear, 1), (wake, 0), (lateral, 0)):
        ax.axhline(level, color='0.55', linewidth=0.7, zorder=0)
    fig.legend(*nose.get_legend_handles_labels(), loc='outside lower center', ncols=min(7, len(runs)))
    fig.suptitle(f'Mach {runs[0].spec["params"]["mach"]:g} reflected moving disc', fontsize=15, weight='bold')
    fig.savefig(output / 'dynamics.png', dpi=160)
    plt.close(fig)

    cols = min(len(runs), 4)
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 3.4 * rows), layout='constrained', squeeze=False)
    selected = [(r, nearest_frame(r, map_time)) for r in runs]
    states = [snapshot(r, i) for r, i in selected]
    limits = min(1, *(float(s[2].min()) for s in states)), max(1, *(float(s[2].max()) for s in states))
    for ax, (run, index), state, label in zip(axes.flat, selected, states, labels):
        points = draw_snapshot(ax, run, index, state, limits, label, compact=True)
    for ax in list(axes.flat)[len(runs):]:
        ax.remove()
    fig.colorbar(points, ax=list(axes.flat)[:len(runs)], location='bottom', fraction=0.05, label='Pressure / p₀')
    fig.suptitle(f'Gas pressure and velocity near t = {map_time:g}', fontsize=15, weight='bold')
    fig.savefig(output / 'fields.png', dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--times', type=float, nargs='+')
    parser.add_argument('--map-time', type=float)
    args = parser.parse_args()
    runs = [load_run(path) for path in args.runs]
    for run in runs[1:]:
        check_match(runs[0], run)
    args.output.mkdir(parents=True, exist_ok=True)
    report = [summarize(run) for run in runs]
    if len(runs) > 2 or args.times is not None or args.map_time is not None:
        matched_dynamics(runs, args.times, args.map_time, args.output)
    else:
        plot(runs, args.output / 'squeeze.png')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for result in report:
        frame = result['final_frame']
        print(f'{result["scheme"]} {result["representation"]}: {result["accepted_steps"]} accepted steps to '
              f't={result["accepted_end_time"]:.5g}, minimum disc gap {result["minimum_disc_clearance"]:.5g}, '
              f'minimum saved outer gap {result["min_outer_clearance_saved"]:.5g}, '
              f'final saved nose and rear p/p0 {frame["front_pressure"]}, {frame["rear_pressure"]}.')
        print(f'  Gas ΔE {result["final_gas_energy_change"]:.5g}, disc work {result["final_disc_work"]}, '
              f'peak outward speed {result["peak_forward_outward_speed"]}, '
              f'final mass outside |y − y_c| < R for initially selected rows '
              f'{frame["cohort_outside_mass_fraction"]:.1%}.')


if __name__ == '__main__':
    main()
