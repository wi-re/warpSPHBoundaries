"""Compare matched Sod obstacle impacts using saved states and accepted-step records.

Polygon runs admit sampled and reflected walls. Circle runs retain the
reflected-cylinder pressure and velocity report.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Polygon

from report_crk_live import MESHLESS_INTEGRATORS, planar_frame_mass
from report_crk_sod_cylinder import AMBIENT_PRESSURE, SHOCK_SPEED, STAR_PRESSURE, geometry, plt
from report_crk_sod_failure import frames
from report_reflected_sod_cylinder import MATCH, cylinder_input, gap_fields


def read_states(folder, config, accepted, times):
    """Use accepted gas rows, including MFV's saved cell mass and PESPH's pressure."""
    spec = config['spec']
    scheme = spec['scheme']
    polygon = spec['params'].get('obstacleShape') == 'polygon'
    gap_key, count_key = ('minObstacleGap', 'inObstacle') if polygon else ('minDiscGap', 'inCylinder')
    path, = folder.glob('*/trajectory.h5')
    accepted = {row['t']: row for row in accepted}
    with h5py.File(path) as archive:
        gas = archive['combinedKinds'][:] == 0
        uids = archive['combinedUIDs'][:]
        initial_mass = archive['combinedMasses'][gas].astype(np.float64)
        initial = [archive[name][gas] for name in ('combinedPositions', 'combinedVelocities', 'combinedMasses',
                                                  'combinedDensities', 'combinedSupports')]
        if not gas.any() or not np.isfinite(initial_mass).all() or (initial_mass <= 0).any():
            raise ValueError(f'Invalid initial gas mass in {path}')
        saved = frames(archive)
        if times is not None and (min(times) < saved[0][0] or max(times) > saved[-1][0]):
            raise ValueError(f'{path} ends at {saved[-1][0]:.6g}')
        if times is None:
            requests = [(time, time, key) for time, key in saved]
        else:
            requests = [(requested, *min(saved, key=lambda frame: abs(frame[0] - requested)))
                        for requested in times]
        states = []
        for requested, t, key in requests:
            if t not in accepted:
                raise ValueError(f'{path}: {key} is missing from the accepted clock')
            if 'frameUIDs' in archive and not np.array_equal(archive['frameUIDs'][key][:], uids):
                raise ValueError(f'{path}: inconsistent gas identities in {key}')
            x, v, rho, u = (archive[name][key][gas].astype(np.float64)
                            for name in ('positions', 'velocities', 'densities', 'internalEnergies'))
            support = archive['supports'][key][gas].astype(np.float64)
            p = (archive['pressures'][key][gas].astype(np.float64) if scheme == 'PESPH' else
                 (spec['params']['gamma'] - 1) * rho * u)
            if (not all(np.isfinite(field).all() for field in (x, v, p, rho, u, support))
                    or min(p.min(), rho.min(), u.min(), support.min()) <= 0):
                raise ValueError(f'{path}: invalid gas state in {key}')
            mass = (planar_frame_mass(archive, key, initial_mass, scheme)
                    if scheme in MESHLESS_INTEGRATORS else initial_mass)
            states.append(dict(requested_time=requested, time=t, x=x, v=v, rho=rho, p=p, mass=mass,
                               support=support, u=u,
                               obstacle_count=int(accepted[t][count_key]),
                               obstacle_gap=accepted[t][gap_key], box_count=int(accepted[t]['outsideBox'])))
    return states, initial


def pressure_crossings(x, p, strip, edges, incident, compressed, *, reflected=False):
    """Interpolate leading pressure crossings of the binned median profile."""
    centres = (edges[:-1] + edges[1:]) / 2
    values = []
    for low, high in zip(edges, edges[1:]):
        rows = strip & (x >= low) & (x < high)
        values.append(np.median(p[rows]) if rows.any() else np.nan)
    values = np.array(values)
    crossings = []
    for level in incident + np.array([.1, .5, .9]) * (compressed - incident):
        if reflected:
            brackets = np.flatnonzero((values[:-1] < level) & (values[1:] >= level))
        else:
            brackets = np.flatnonzero((values[:-1] >= level) & (values[1:] < level))
        if not brackets.size:
            crossings.append(None)
            continue
        i = brackets[0] if reflected else brackets[-1]
        fraction = (level - values[i]) / (values[i + 1] - values[i])
        crossings.append(float(centres[i] + fraction * (centres[i + 1] - centres[i])))
    lo, mid, hi = crossings
    width = None
    if all(value is not None for value in crossings) and min(lo, hi) <= mid <= max(lo, hi):
        width = abs(lo - hi)
    return dict(x10=lo, x50=mid, x90=hi, width_10_90=width)


def shock_width(x, y, p, gas, centre, radius, dx, ordinate, *, bin_shift=0.):
    edges = centre + bin_shift + np.arange(-4 * radius, 4 * radius + dx / 2, dx)
    strip = gas & (abs(y - ordinate) < 2 * dx)
    return dict(y=ordinate, **pressure_crossings(x, p, strip, edges, AMBIENT_PRESSURE, STAR_PRESSURE))


def measure(state, spec):
    length, dx, _, centre, radius, _ = geometry(spec)
    pos, velocity, pressure, mass = (state[key] for key in ('x', 'v', 'p', 'mass'))
    x, y = pos.T
    vx, vy = velocity.T
    r = x - centre
    gaps, _ = gap_fields(pos, length, centre, radius)
    gas = (gaps['disc'] >= 0) & (gaps['box'] >= 0)
    probes = {
        'nose': np.hypot(r + radius, y) < 4 * dx,
        'shoulders': (abs(r) < radius / 2) & (gaps['disc'] < 4 * dx),
        'rear': np.hypot(r - radius, y) < 4 * dx,
        'wake': (r > radius) & (r < 2 * radius) & (abs(y) < radius / 2),
        'downstream_bypass': (r > radius) & (r < 2 * radius) & (abs(y) > radius) & (abs(y) < 2 * radius),
    }
    observed = {}
    for name, mask in probes.items():
        take = gas & mask
        observed[name] = dict(rows=int(take.sum()))
        if take.any():
            weights = mass[take]
            observed[name].update(p=float(np.median(pressure[take])),
                                  rho=float(np.median(state['rho'][take])),
                                  vx=float(np.average(vx[take], weights=weights)),
                                  outward_vy=float(np.average(vy[take] * np.sign(y[take]), weights=weights)),
                                  postshock_pressure_mass_fraction=float(np.average(
                                      pressure[take] > (AMBIENT_PRESSURE + STAR_PRESSURE) / 2, weights=weights)))
    ordinates = [direction * ratio * radius for ratio in (1.5, 2., 2.5) for direction in (-1, 1)]
    branches = [shock_width(x, y, pressure, gas, centre, radius, dx, ordinate) for ordinate in ordinates]
    shifted = [shock_width(x, y, pressure, gas, centre, radius, dx, ordinate, bin_shift=dx / 2)
               for ordinate in ordinates]
    centreline = gas & (abs(y) < 2 * dx)
    nose_pressure = observed['nose'].get('p')
    reflected = []
    if nose_pressure is not None and nose_pressure > STAR_PRESSURE:
        for shift in (0., dx / 2):
            edges = centre + shift + np.arange(-3 * radius, -radius + dx / 2, dx)
            reflected.append(pressure_crossings(x, pressure, centreline, edges, STAR_PRESSURE,
                                                 nose_pressure, reflected=True))
    return dict(requested_time=state['requested_time'], saved_time=state['time'],
                disc_count=state['obstacle_count'], box_count=state['box_count'], probes=observed,
                branches=branches, half_bin_shift_branches=shifted, reflected_centreline=reflected)


def polygon_outline(spec):
    _, _, _, centre, radius, _ = geometry(spec)
    return np.asarray(spec['params']['obstacleVertices']) * radius + (centre, 0)


def polygon_metrics(state, spec, outline):
    """Use fixed spatial windows on each side of the outline's extent."""
    _, dx, _, _, radius, _ = geometry(spec)
    x, y = state['x'].T
    left, bottom = outline.min(axis=0)
    right, top = outline.max(axis=0)
    nose_y = outline[outline[:, 0] == left, 1].mean()
    middle_y = (bottom + top) / 2
    windows = {
        'upstream_nose': (left - 4 * dx < x) & (x < left) & (abs(y - nose_y) < 2 * dx),
        'wake': (right < x) & (x < right + radius) & (abs(y - middle_y) < radius / 2),
        'lower_bypass': (left < x) & (x < right) & (bottom - radius / 2 < y) & (y < bottom),
        'upper_bypass': (left < x) & (x < right) & (top < y) & (y < top + radius / 2),
    }
    probes = {}
    for name, window in windows.items():
        probes[name] = dict(rows=int(window.sum()))
        if window.any():
            probes[name].update(p=float(np.median(state['p'][window])), rho=float(np.median(state['rho'][window])))
    return dict(requested_time=state['requested_time'], saved_time=state['time'],
                obstacle_count=state['obstacle_count'], min_obstacle_gap=state['obstacle_gap'],
                box_count=state['box_count'], probes=probes)


def view_limits(centre, radius, outline):
    if outline is None:
        return (centre - 2.4 * radius, centre + 2.2 * radius), (-2.2 * radius, 2.2 * radius)
    left, bottom = outline.min(axis=0)
    right, top = outline.max(axis=0)
    return (left - 1.4 * radius, right + 1.2 * radius), (bottom - 1.2 * radius, top + 1.2 * radius)


def crop(state, centre, radius, outline=None):
    x, y = state['x'].T
    (left, right), (bottom, top) = view_limits(centre, radius, outline)
    region = (left < x) & (x < right) & (bottom < y) & (y < top)
    if outline is None:
        region &= np.hypot(x - centre, y) >= radius
    return region


def maps(runs, time_index, spec, field, limits, output, *, outline=None):
    """Use identical physical crops and color scales across runs."""
    _, _, _, centre, radius, _ = geometry(spec)
    xlim, ylim = view_limits(centre, radius, outline)
    multi = outline is not None and len(runs) > 4
    cols = 4 if multi or (outline is None and len(runs) > 2) else min(len(runs), 2)
    rows = (len(runs) + cols - 1) // cols
    width = 3.7 if multi else 4.8
    size = (13.4, 2.8 * rows) if outline is None and cols == 4 else (width * cols, 4.35 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=size, layout='constrained', squeeze=False,
                             sharex=multi, sharey=multi)
    colour = {'p': 'viridis', 'rho': 'magma', 'vx': 'RdBu_r'}[field]
    scale = dict(norm=LogNorm(*limits)) if field == 'rho' else dict(vmin=limits[0], vmax=limits[1])
    for ax, (label, states) in zip(axes.flat, runs):
        state = states[time_index]
        x, y = state['x'].T
        mask = crop(state, centre, radius, outline)
        values = state['v'][:, 0] if field == 'vx' else state[field]
        if not mask.any():
            raise ValueError(f'Empty obstacle crop for {label}')
        dots = ax.scatter(x[mask], y[mask], c=values[mask], s=4.5 if outline is None else 9, linewidths=0,
                          cmap=colour, rasterized=True, **scale)
        if outline is None:
            ax.add_patch(Circle((centre, 0), radius, facecolor='white', edgecolor='0.2', lw=1))
        else:
            ax.add_patch(Polygon(outline, closed=True, facecolor='none', edgecolor='0.15', lw=1.45))
        ax.set(aspect='equal', xlim=xlim, ylim=ylim)
        if multi:
            ax.set_title(f'{label}\nt = {state["time"]:.4f}', fontsize=11)
        else:
            ax.set(xlabel='x (length units)', ylabel='y (length units)', title=f'{label}  |  t = {state["time"]:.4f}')
    for ax in list(axes.flat)[len(runs):]:
        ax.remove()
    if multi:
        for index, ax in enumerate(list(axes.flat)[:len(runs)]):
            if index + cols >= len(runs):
                ax.tick_params(labelbottom=True)
                ax.set_xlabel('x (length units)')
        fig.supylabel('y (length units)', fontsize=11)
    label = {'p': 'Pressure', 'rho': 'Density (log scale)', 'vx': 'Streamwise gas velocity'}[field]
    bar = fig.colorbar(dots, ax=list(axes.flat)[:len(runs)], location='bottom', label=label,
                       shrink=.72, pad=.025, extend='max' if outline is not None else 'neither')
    if field == 'rho':
        ticks = [value for value in (.125, .25, .5, 1.) if limits[0] <= value <= limits[1]]
        bar.set_ticks(ticks, labels=[f'{value:g}' for value in ticks])
        bar.minorticks_off()
    obstacle = 'cylinder' if outline is None else 'polygon'
    requested = runs[0][1][time_index]['requested_time']
    fig.suptitle(f'{label} near the {obstacle} at t = {requested:g}', fontsize=15)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def polygon_accepted(accepted, dx):
    for row in accepted:
        if any(count < 0 or not count.is_integer() for count in (row['inObstacle'], row['outsideBox'])) or (
            (row['minObstacleGap'] < 0) != (row['inObstacle'] > 0)
        ):
            raise ValueError(f'Inconsistent accepted wall diagnostics at t = {row["t"]:g}')
    worst = min(accepted, key=lambda row: row['minObstacleGap'])
    result = dict(last_accepted_time=accepted[-1]['t'], min_obstacle_gap=worst['minObstacleGap'],
                  worst_obstacle_gap_time=worst['t'], min_obstacle_gap_dx=worst['minObstacleGap'] / dx,
                  peak_absolute_relative_energy_change=max(abs(row['energyChange']) for row in accepted))
    for label, key in (('obstacle', 'inObstacle'), ('outer_box', 'outsideBox')):
        first = next((i for i, row in enumerate(accepted) if row[key] > 0), None)
        result[label] = dict(first_observed=accepted[first]['t'] if first is not None else None,
                             previous_accepted=accepted[first - 1]['t'] if first else None,
                             peak=int(max(row[key] for row in accepted)), final=int(accepted[-1][key]))
    return result


def startup_field(values, reference):
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Invalid archived initial density or support')
    difference = values.astype(np.float64) - reference
    return dict(minimum=float(values.min()), maximum=float(values.max()),
                changed_rows=int(np.count_nonzero(difference)),
                rms_difference=float(np.sqrt(np.mean(difference**2))),
                maximum_absolute_difference=float(np.max(np.abs(difference))))


def write_polygon_summary(rows, spec, outline, times, output):
    _, dx, diaphragm, _, _, _ = geometry(spec)
    arrival = (outline[:, 0].min() - diaphragm) / SHOCK_SPEED

    def value(number, digits='.5g'):
        return '—' if number is None else format(number, digits)

    lines = [
        '# Sod shock on a polygon',
        '',
        f'Nominal spacing Δx is {dx:g}. The exact planar Sod shock reaches the upstream tip at '
        f'**t = {arrival:.5f}** with postshock pressure **{STAR_PRESSURE:.6f}**. '
        'These are incident-wave references before the interaction.',
        '',
        'Counts and gaps come from the accepted-step diagnostic. The first observed negative gap '
        'bounds the crossing with the preceding accepted time and does not resolve trial stages.',
        '',
        '| Run | Last accepted t | First inside obstacle t | Peak inside | Min. obstacle gap / Δx | '
        'First outside box t | Peak outside | Peak abs. energy drift (ppm) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        accepted = row['accepted']
        obstacle, box = accepted['obstacle'], accepted['outer_box']
        values = (accepted['last_accepted_time'], obstacle['first_observed'], obstacle['peak'],
                  accepted['min_obstacle_gap_dx'], box['first_observed'], box['peak'],
                  1e6 * accepted['peak_absolute_relative_energy_change'])
        lines.append(f"| {row['label']} | " + ' | '.join(map(value, values)) + ' |')
    initial_ref = rows[0]['initialization']
    lines += [
        '',
        '## Archived initial gas fields',
        '',
        f"Positions, masses and velocities match exactly across all {initial_ref['gas_rows']:,} gas rows. "
        'Every included sampled/reflected pair of the same scheme and order is checked for exact matches '
        'in archived densities and support radii. Cross-scheme density and support differences include scheme initialization '
        f"and are measured row by row against **{initial_ref['reference_label']}**.",
        '',
        '| Run | Density range | Rows with Δρ | Max abs. Δρ | Support range | Rows with ΔH | Max abs. ΔH |',
        '| --- | --- | ---: | ---: | --- | ---: | ---: |',
    ]
    for row in rows:
        columns = [row['label']]
        for field in ('density', 'support'):
            stats = row['initialization'][field]
            columns += [f"{value(stats['minimum'])}–{value(stats['maximum'])}",
                        str(stats['changed_rows']), value(stats['maximum_absolute_difference'])]
        lines.append('| ' + ' | '.join(columns) + ' |')
    lines += [
        '',
        'The upstream nose window spans four Δx ahead of the upstream tip and two Δx on either side '
        'of its ordinate. The wake window spans one obstacle radius past the rear, with half a radius '
        'on either side of the vertical midpoint. The upper and lower bypass windows flank the '
        'polygon’s bounding box. Window medians are local measurements.',
        '',
        'Each field uses a shared scale across runs and times. Density uses a logarithmic color scale. '
        'Color scales cap the upper tail '
        'at the pooled 99.5th percentile or the incident reference scale, whichever is higher.',
    ]
    for i, t in enumerate(times):
        lines += [
            '',
            f'## Snapshot near t = {t:g}',
            '',
            f'[Pressure](pressure-{t:g}.png) · [Density](density-{t:g}.png)',
            '',
            '| Run | Saved t | Nose p | Nose ρ | Nose rows | Wake p | Wake ρ | Wake rows |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for row in rows:
            frame = row['frames'][i]
            nose, wake = (frame['probes'][key] for key in ('upstream_nose', 'wake'))
            values = (frame['saved_time'], nose.get('p'), nose.get('rho'), nose['rows'],
                      wake.get('p'), wake.get('rho'), wake['rows'])
            lines.append(f"| {row['label']} | " + ' | '.join(map(value, values)) + ' |')
    (output / 'impact.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--labels', nargs='+', help='Unique titles for matched runs of the same solver')
    parser.add_argument('--times', type=float, nargs='+', default=(.36, .45))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error('Give one label per run')
    trusted = []
    rows = []
    startup = []
    schemes = {}
    reference = initial_ref = outline = None
    for index, folder in enumerate(args.runs):
        config, accepted = cylinder_input(folder, include_polygons=True)
        spec = config['spec']
        polygon = spec['params'].get('obstacleShape') == 'polygon'
        controls = {key: spec[key] for key in MATCH}
        if polygon:
            controls['params'] = {k: v for k, v in spec['params'].items() if k != 'wallRepresentation'}
        else:
            # Earlier circular runs predate the shape selector. Vertices
            # have no meaning for the circle, whose geometry is fixed by L.
            controls['params'] = {k: v for k, v in spec['params'].items()
                                  if k not in ('obstacleShape', 'obstacleVertices')}
        controls['shape'] = spec['params'].get('obstacleShape', 'circle')
        if reference is None:
            reference = controls
        elif controls != reference:
            raise ValueError(f'{folder} differs from the first run in matched controls')
        states, initial = read_states(folder, config, accepted, args.times)
        matched_initial = initial[:3] if polygon else initial
        if initial_ref is None:
            initial_ref = matched_initial
        elif any(not np.array_equal(a, b) for a, b in zip(matched_initial, initial_ref, strict=True)):
            raise ValueError(f'{folder} has different initial gas positions, velocities or masses'
                             if polygon else f'{folder} has different initial gas rows')
        scheme = spec['scheme']
        solver = config['solverConfig']
        label = f'{scheme} O{solver["order"]}' if scheme in MESHLESS_INTEGRATORS else scheme
        if polygon or args.labels:
            wall = spec['params']['wallRepresentation']
            fields = initial[3:]
            if scheme == 'CRKSPH' and solver['crkReflectGas'] != (wall == 'reflected'):
                raise ValueError(f'{folder} has inconsistent CRK wall settings')
            same_scheme_controls = (config['integrator'], {k: v for k, v in solver.items() if k != 'crkReflectGas'})
            if label in schemes:
                previous_controls, previous_fields = schemes[label]
                if same_scheme_controls != previous_controls or any(
                    not np.array_equal(a, b) for a, b in zip(fields, previous_fields, strict=True)
                ):
                    raise ValueError(f'{folder} has different same-scheme settings, initial density or support')
            else:
                schemes[label] = same_scheme_controls, fields
            label = args.labels[index] if args.labels else f'{label} · {wall}'
            if polygon:
                outline = polygon_outline(spec)
                startup.append((label, fields))
        if any(name == label for name, _ in trusted):
            raise ValueError(f'Duplicate comparison label {label}')
        trusted.append((label, states))
        row = dict(run=str(folder), label=label)
        if outline is not None:
            row['accepted'] = polygon_accepted(accepted, spec['L'] / spec['nx'])
            row['frames'] = [polygon_metrics(state, spec, outline) for state in states]
        else:
            row['frames'] = [measure(state, spec) for state in states]
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    _, _, _, centre, radius, _ = geometry(spec)
    cropped = [(state, crop(state, centre, radius, outline)) for _, states in trusted for state in states]
    if outline is not None:
        ref_label, (ref_density, ref_support) = next(
            (record for record in startup if record[0] == 'CRKSPH · reflected'), startup[0])
        for row, (_, (density, support)) in zip(rows, startup, strict=True):
            row['initialization'] = dict(reference_label=ref_label, gas_rows=len(density),
                                         density=startup_field(density, ref_density),
                                         support=startup_field(support, ref_support))
        for field, name, initial_ambient, reference_high in (
            ('p', 'pressure', AMBIENT_PRESSURE, STAR_PRESSURE),
            ('rho', 'density', .125, 1.),
        ):
            values = np.concatenate([state[field][mask] for state, mask in cropped])
            limits = min(float(values.min()), initial_ambient), max(float(np.quantile(values, .995)), reference_high)
            for i, time in enumerate(args.times):
                maps(trusted, i, spec, field, limits, args.output / f'{name}-{time:g}.png', outline=outline)
        write_polygon_summary(rows, spec, outline, args.times, args.output)
    else:
        pressure = [state['p'][mask] for state, mask in cropped if mask.any()]
        pressure_limits = min(float(p.min()) for p in pressure), max(float(p.max()) for p in pressure)
        velocity_limit = max(float(abs(state['v'][mask, 0]).max()) for state, mask in cropped if mask.any())
        for i, time in enumerate(args.times):
            maps(trusted, i, spec, 'p', pressure_limits, args.output / f'pressure-{time:.2f}.png')
            maps(trusted, i, spec, 'vx', (-velocity_limit, velocity_limit), args.output / f'velocity-{time:.2f}.png')
    (args.output / 'impact.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
