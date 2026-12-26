"""Compare dense cylinderCompression trajectories to Maple 127.

Run probe_crkWallControl.py with --store --storeMode trajectory --exportInterval 1e-8.
Provide sampled and reflected export roots, followed by --output RESULTS.
For matched reflected runs use --schemes RUN RUN ... --output RESULTS.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt

from report_crk_live import MESHLESS_INTEGRATORS, accepted_frames


def measure(folder, wall):
    cfg = json.loads((folder / 'resolved.json').read_text())
    s = cfg['spec']
    p = s['params']
    meshless = s['scheme'] in MESHLESS_INTEGRATORS
    if (meshless and wall != 'reflected') or s['scheme'] not in (
            'CRKSPH', 'CompSPH', 'Monaghan', 'PESPH', 'GSPH', *MESHLESS_INTEGRATORS) or (
            cfg['case'], s['dim'], p['wallRepresentation'], cfg['integrator']['name']) != (
            'cylinderCompression', 1, wall, MESHLESS_INTEGRATORS.get(s['scheme'], 'Midpoint')):
        raise ValueError('Expected a supported cylinderCompression integrator with ' + wall + ' walls')
    u, g, p0, rho0 = (p[name] for name in ('pistonSpeed', 'gamma', 'p0', 'rho0'))
    dx = s['L'] / s['nx']
    n = s['nx'] - 2 * p['wallLayers']
    right = n * dx / 2
    offset = p['wallLayers'] if wall == 'sampled' else 0
    gas = slice(offset, offset + n)
    (path,) = folder.glob('*/trajectory.h5')
    rows = []
    t, left, work = 0., -right, 0.
    with h5py.File(path) as f:
        keys, first_mass = accepted_frames(folder, f, s)
        initial = [f[name][gas].tolist() for name in
                   ('combinedPositions', 'combinedVelocities', 'combinedMasses', 'combinedDensities')]
        mass = initial[2]
        if (f.attrs['time'] != 0 or f.attrs['initialCompletedStep'] != 0 or len(keys) != cfg['execution']['acceptedSteps']
                or len(first_mass) != n or min(mass) <= 0 or f['combinedKinds'][gas].tolist() != [0]*n):
            raise ValueError('Inconsistent initial gas or incomplete trajectory')
        x, v = ([a[0] for a in column] for column in initial[:2])
        if any(not math.isclose(xi, (i + 0.5)*dx - right, abs_tol=1e-6*s['L'])
               or not math.isclose(vi, u*(right-xi)/(2*right), abs_tol=1e-6*u)
               for i, (xi, vi) in enumerate(zip(x, v, strict=True))):
            raise ValueError('Initial lattice or velocity differs from affine flow')
        # Equal mass gives rho_V = m_i n_i = rho_sum for the initial PE
        # pressure match. Using rho0 instead would charge its startup offset
        # to the piston. Other schemes initialize u at the prescribed rho0.
        if s['scheme'] == 'PESPH' and len(set(mass)) != 1:
            raise ValueError('PESPH startup reconstruction requires the uniform gas column')
        rho_init = initial[3] if s['scheme'] == 'PESPH' else [rho0]*n
        energy0 = math.fsum(m*(p0/(ri*(g-1)) + 0.5*vi**2)
                            for m, vi, ri in zip(mass, v, rho_init, strict=True))
        for key in keys:
            prev = t
            t = float(f['times'][key][0])
            dt = t-prev
            data = f['frameData'][key]
            current_mass = data['gasMass'][:].tolist()
            if (dt <= 0 or len(current_mass) != n or any(not math.isfinite(m) or m <= 0 for m in current_mass)
                    or (s['scheme'] != 'MFV' and current_mass != mass) or u*t >= 2*right):
                raise ValueError(f'Invalid time, gas roster or chamber length at {key}')
            mid_gap = None
            if not meshless:
                mid = [xi+0.5*dt*vi for xi, vi in zip(x, v, strict=True)]
                mid_gap = min(min(mid) - left - 0.5*dt*u, right - max(mid))
            left, end = map(float, data['facePositions'][:])
            x, v = (f[name][key][gas, 0].tolist() for name in ('positions', 'velocities'))
            rho, e = (f[name][key][gas].tolist() for name in ('densities', 'internalEnergies'))
            if min(rho) <= 0 or min(e) <= 0 or not all(map(math.isfinite, x+v+rho+e+[left, end, t])):
                raise ValueError(f'Invalid gas state at {key}')
            ratio = 2*right / (2*right-u*t)
            p_exact = p0*ratio**g
            w_exact = p0*(2*right)*math.expm1((g-1)*math.log(ratio))/(g-1)
            pressure = (f['pressures'][key][gas].tolist() if s['scheme'] == 'PESPH' else
                        [(g-1)*r*ei for r, ei in zip(rho, e, strict=True)])
            if len(pressure) != n or any(not math.isfinite(pi) or pi <= 0 for pi in pressure):
                raise ValueError(f'Invalid gas pressure at {key}')
            d_energy = math.fsum(m*(ei+0.5*vi**2) for m, vi, ei in zip(current_mass, v, e, strict=True))-energy0
            if wall == 'reflected':
                load = data['weightedReaction' if meshless else 'lastStageReaction']
                work -= dt*u*float(load[0])
            # Specific entropy relative to uniform isentropic flow, in units of c_v.
            # PE-SPH exports mass density separately from its EOS density.
            entropy = [math.log(pi/p0) - g*math.log(pi/((g-1)*ei*rho0))
                       for pi, ei in zip(pressure, e, strict=True)]
            errors = [100*(pi/p_exact-1) for pi in pressure]
            rows.append(dict(t=t, ratio=ratio, exact_p=p_exact, mean_p=math.fsum(pressure)/n,
                             min_pressure=min(pressure), min_density=min(rho), min_internal_energy=min(e),
                             mean_entropy_over_cv=math.fsum(m*ds for m, ds in zip(current_mass, entropy, strict=True))
                             / math.fsum(current_mass),
                             mass_drift=math.fsum(current_mass)/math.fsum(mass)-1,
                             max_mass_change=max(abs(mi/m-1) for mi, m in zip(current_mass, mass, strict=True)),
                             rms_p_pct=math.sqrt(math.fsum(z*z for z in errors)/n),
                             rms_rho_pct=100*math.sqrt(math.fsum((r/(rho0*ratio)-1)**2 for r in rho)/n),
                             max_p_pct=max(map(abs, errors)), exact_work=w_exact, energy_gain=d_energy,
                             work_error_pct=100*(d_energy/w_exact-1),
                             energy_minus_measured_work=d_energy-work if wall == 'reflected' else None,
                             gap_in_current_dx=min(min(x)-left, end-max(x))*ratio/dx,
                             midpoint_gap_estimate=mid_gap, face_error=max(abs(left+right-u*t), abs(end-right))))
    if t < s['tLimit']:
        raise ValueError('Incomplete stroke')
    report = dict(last=rows[-1], steps=len(rows), min_gap_cells=min(r['gap_in_current_dx'] for r in rows),
                  min_predicted_midpoint_gap=None if meshless else min(r['midpoint_gap_estimate'] for r in rows),
                  peak_mass_drift=max(abs(r['mass_drift']) for r in rows),
                  peak_row_mass_change=max(r['max_mass_change'] for r in rows),
                  min_pressure=min(r['min_pressure'] for r in rows),
                  min_density=min(r['min_density'] for r in rows),
                  min_internal_energy=min(r['min_internal_energy'] for r in rows),
                  max_face_error=max(r['face_error'] for r in rows),
                  peak_rms_p_pct=max(r['rms_p_pct'] for r in rows),
                  peak_energy_residual=max(abs(r['energy_minus_measured_work']) for r in rows)
                  if wall == 'reflected' else None)
    if meshless:
        report['order'] = cfg['solverConfig']['order']
    return SimpleNamespace(initial=initial, rows=rows, profile=errors, report=report,
                           controls=(s['scheme'], g, u, rho0, p0, dx, s['tLimit'], s['precision'], s['kernel'],
                                     s['supportMode'], s['n_h'], s['cflFactor']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--schemes', action='store_true', help='Compare reflected runs of different schemes')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.schemes:
        colors = dict(CompSPH='#0072b2', Monaghan='#d55e00', PESPH='#009e73', GSPH='#9d5590', CRKSPH='#333333',
                      MFM='#006d77', MFV='#c23b22')
        runs = [measure(folder, 'reflected') for folder in args.roots]
        series = [(run, colors[run.controls[0]], run.controls[0]) for run in runs]
        if len(runs) < 2 or len(set(run.controls[0] for run in runs)) != len(runs):
            parser.error('Supply at least two distinct reflected schemes')
        # PESPH solves its pressure-volume constraint at startup before export.
        if any(run.initial[:3] != runs[0].initial[:3] or run.controls[1:] != runs[0].controls[1:]
               for run in runs[1:]):
            raise ValueError('Initial positions, velocities, masses or case controls differ')
    else:
        if len(args.roots) != 2:
            parser.error('Supply sampled and reflected runs, or use --schemes')
        a, b = (measure(folder, wall) for folder, wall in zip(args.roots, ('sampled', 'reflected')))
        if a.initial != b.initial or a.controls != b.controls:
            raise ValueError('Gas initial states or solver controls differ')
        series = [(a, '#006b7e', 'Sampled'), (b, '#b34b19', 'Reflected')]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {name if args.schemes else name.lower(): run.report for run, _, name in series}
    (args.output/'compression.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained')
    pressure, rms, profile, work = axs.flat
    for run, color, name in series:
        x = [r['ratio'] for r in run.rows]
        for ax, field in ((pressure, 'mean_p'), (rms, 'rms_p_pct')):
            ax.plot(x, [r[field] for r in run.rows], color=color, lw=2.6, label=name)
        profile.plot(range(1, len(run.profile)+1), run.profile, lw=2, color=color, label=name)
    pressure.plot(x, [r['exact_p'] for r in run.rows], 'k--', lw=1.4, label='Exact')
    for run, color, _ in series:
        work.plot([r['ratio'] for r in run.rows],
                  [100*(r['energy_gain']-r['exact_work'])/run.rows[-1]['exact_work'] for r in run.rows],
                  lw=2, color=color)
    pressure.legend(frameon=False, ncol=2, loc='upper left')
    for ax, title, units in zip(axs.flat, ('Mean gas pressure', 'Pressure error across the gas',
                                          'Pressure at the end of the stroke', 'Gas energy gain minus exact work'),
                                ('Pressure', 'RMS error (%)', 'Local error (%)', '% of full stroke work')):
        ax.set_title(title, loc='left', weight='bold')
        ax.set_ylabel(units)
        ax.set_xlabel('Initial gas row from piston' if ax is profile else 'Compression ratio')
        ax.grid(alpha=.22)
    fig.savefig(args.output/'compression.png', dpi=155)


if __name__ == '__main__':
    main()
