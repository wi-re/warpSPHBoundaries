"""Compare matched saved states after the reflected Sod-cylinder interaction."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from matplotlib.patches import Circle

from report_crk_live import MESHLESS_INTEGRATORS, planar_frame_mass
from report_crk_sod_cylinder import AMBIENT_PRESSURE, STAR_PRESSURE, geometry, plt
from report_crk_sod_failure import frames
from report_reflected_sod_cylinder import MATCH, cylinder_input, gap_fields


def read_states(folder, config, accepted, times):
    """Use accepted gas rows, including MFV's saved cell mass and PESPH's pressure."""
    spec = config['spec']
    scheme = spec['scheme']
    path, = folder.glob('*/trajectory.h5')
    accepted = {row['t']: row for row in accepted}
    with h5py.File(path) as archive:
        gas = archive['combinedKinds'][:] == 0
        uids = archive['combinedUIDs'][:]
        initial_mass = archive['combinedMasses'][gas].astype(np.float64)
        initial = [archive[name][gas] for name in ('combinedPositions', 'combinedVelocities', 'combinedMasses')]
        if not gas.any() or not np.isfinite(initial_mass).all() or (initial_mass <= 0).any():
            raise ValueError(f'Invalid initial gas mass in {path}')
        saved = frames(archive)
        if min(times) < saved[0][0] or max(times) > saved[-1][0]:
            raise ValueError(f'{path} ends at {saved[-1][0]:.6g}')
        states = []
        for requested in times:
            t, key = min(saved, key=lambda frame: abs(frame[0] - requested))
            if t not in accepted:
                raise ValueError(f'{path}: {key} is missing from the accepted clock')
            if 'frameUIDs' in archive and not np.array_equal(archive['frameUIDs'][key][:], uids):
                raise ValueError(f'{path}: inconsistent gas identities in {key}')
            x, v, rho, u = (archive[name][key][gas].astype(np.float64)
                            for name in ('positions', 'velocities', 'densities', 'internalEnergies'))
            p = (archive['pressures'][key][gas].astype(np.float64) if scheme == 'PESPH' else
                 (spec['params']['gamma'] - 1) * rho * u)
            if (not all(np.isfinite(field).all() for field in (x, v, p, rho, u))
                    or min(p.min(), rho.min(), u.min()) <= 0):
                raise ValueError(f'{path}: invalid gas state in {key}')
            mass = (planar_frame_mass(archive, key, initial_mass, scheme)
                    if scheme in MESHLESS_INTEGRATORS else initial_mass)
            states.append(dict(requested_time=requested, time=t, x=x, v=v, rho=rho, p=p, mass=mass,
                               disc_count=int(accepted[t]['inCylinder']), box_count=int(accepted[t]['outsideBox'])))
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
                disc_count=state['disc_count'], box_count=state['box_count'], probes=observed,
                branches=branches, half_bin_shift_branches=shifted, reflected_centreline=reflected)


def crop(state, centre, radius):
    x, y = state['x'].T
    return ((centre - 2.4 * radius < x) & (x < centre + 2.2 * radius) & (abs(y) < 2.2 * radius)
            & (np.hypot(x - centre, y) >= radius))


def maps(runs, time_index, spec, field, limits, output):
    """Use identical physical crops and color scales across runs."""
    _, _, _, centre, radius, _ = geometry(spec)
    rows = (len(runs) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(13.4, 2.8 * rows), layout='constrained', squeeze=False)
    colour = 'viridis' if field == 'p' else 'RdBu_r'
    for ax, (label, states) in zip(axes.flat, runs):
        state = states[time_index]
        x, y = state['x'].T
        mask = crop(state, centre, radius)
        values = state['p'] if field == 'p' else state['v'][:, 0]
        if not mask.any():
            raise ValueError(f'Empty near-cylinder crop for {label}')
        dots = ax.scatter(x[mask], y[mask], c=values[mask], s=4.5, linewidths=0, cmap=colour,
                          vmin=limits[0], vmax=limits[1], rasterized=True)
        ax.add_patch(Circle((centre, 0), radius, facecolor='white', edgecolor='0.2', lw=1))
        ax.set(aspect='equal', xlim=(centre - 2.4 * radius, centre + 2.2 * radius),
               ylim=(-2.2 * radius, 2.2 * radius),
               xlabel='x (length units)', ylabel='y (length units)', title=f'{label}  |  t = {state["time"]:.4f}')
    for ax in list(axes.flat)[len(runs):]:
        ax.remove()
    label = 'Pressure' if field == 'p' else 'Streamwise gas velocity'
    fig.colorbar(dots, ax=list(axes.flat)[:len(runs)], location='bottom', label=label, shrink=.72, pad=.025)
    fig.suptitle(f'{label} near the cylinder at t = {runs[0][1][time_index]["requested_time"]:.2f}', fontsize=15)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--times', type=float, nargs='+', default=(.36, .45))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    trusted = []
    rows = []
    reference = initial_ref = None
    for folder in args.runs:
        config, accepted = cylinder_input(folder)
        spec = config['spec']
        if reference is not None and any(spec[k] != reference[k] for k in MATCH):
            raise ValueError(f'{folder} differs from the first run in matched controls')
        states, initial = read_states(folder, config, accepted, args.times)
        if initial_ref is not None and any(not np.array_equal(a, b) for a, b in zip(initial, initial_ref, strict=True)):
            raise ValueError(f'{folder} has different initial gas rows')
        reference, initial_ref = spec, initial
        scheme = spec['scheme']
        label = f'{scheme} O{config["solverConfig"]["order"]}' if scheme in MESHLESS_INTEGRATORS else scheme
        if any(name == label for name, _ in trusted):
            raise ValueError(f'Duplicate comparison label {label}')
        trusted.append((label, states))
        rows.append(dict(run=str(folder), label=label, frames=[measure(state, spec) for state in states]))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'impact.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    _, _, _, centre, radius, _ = geometry(reference)
    cropped = [(state, crop(state, centre, radius)) for _, states in trusted for state in states]
    pressure = [state['p'][mask] for state, mask in cropped if mask.any()]
    pressure_limits = min(float(p.min()) for p in pressure), max(float(p.max()) for p in pressure)
    velocity_limit = max(float(abs(state['v'][mask, 0]).max()) for state, mask in cropped if mask.any())
    for i, time in enumerate(args.times):
        maps(trusted, i, reference, 'p', pressure_limits, args.output / f'pressure-{time:.2f}.png')
        maps(trusted, i, reference, 'vx', (-velocity_limit, velocity_limit), args.output / f'velocity-{time:.2f}.png')


if __name__ == '__main__':
    main()
