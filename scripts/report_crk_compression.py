"""Compare dense cylinderCompression trajectories to Maple 127.

Run probe_crkWallControl.py with --store --storeMode trajectory --exportInterval 1e-8.
Provide sampled and reflected export roots, followed by --output RESULTS.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt

from report_crk_live import accepted_frames


def measure(folder, wall):
    cfg = json.loads((folder / 'resolved.json').read_text())
    s = cfg['spec']
    p = s['params']
    if (cfg['case'], s['dim'], s['scheme'], p['wallRepresentation'], cfg['integrator']['name']) != (
            'cylinderCompression', 1, 'CRKSPH', wall, 'Midpoint'):
        raise ValueError('Expected a midpoint CRKSPH cylinderCompression run with ' + wall + ' walls')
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
        keys, mass = accepted_frames(folder, f, s)
        initial = [f[name][gas].tolist() for name in
                   ('combinedPositions', 'combinedVelocities', 'combinedMasses', 'combinedDensities')]
        if (f.attrs['time'] != 0 or f.attrs['initialCompletedStep'] != 0 or len(keys) != cfg['execution']['acceptedSteps']
                or mass != initial[2] or min(mass) <= 0 or f['combinedKinds'][gas].tolist() != [0]*n):
            raise ValueError('Inconsistent initial gas or incomplete trajectory')
        x, v = ([a[0] for a in column] for column in initial[:2])
        if any(not math.isclose(xi, (i + 0.5)*dx - right, abs_tol=1e-6*s['L'])
               or not math.isclose(vi, u*(right-xi)/(2*right), abs_tol=1e-6*u)
               for i, (xi, vi) in enumerate(zip(x, v, strict=True))):
            raise ValueError('Initial lattice or velocity differs from affine flow')
        energy0 = sum(m*(p0/(rho0*(g-1)) + 0.5*vi**2) for m, vi in zip(mass, v, strict=True))
        for key in keys:
            prev = t
            t = float(f['times'][key][0])
            dt = t-prev
            data = f['frameData'][key]
            if dt <= 0 or data['gasMass'][:].tolist() != mass or u*t >= 2*right:
                raise ValueError(f'Invalid time, gas roster or chamber length at {key}')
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
            pressure = [(g-1)*r*ei for r, ei in zip(rho, e, strict=True)]
            d_energy = math.fsum(m*(ei+0.5*vi**2) for m, vi, ei in zip(mass, v, e, strict=True))-energy0
            if wall == 'reflected':
                work -= dt*u*float(data['lastStageReaction'][0])
            errors = [100*(pi/p_exact-1) for pi in pressure]
            rows.append(dict(t=t, ratio=ratio, exact_p=p_exact, mean_p=math.fsum(pressure)/n,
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
                  min_predicted_midpoint_gap=min(r['midpoint_gap_estimate'] for r in rows),
                  max_face_error=max(r['face_error'] for r in rows),
                  peak_rms_p_pct=max(r['rms_p_pct'] for r in rows),
                  peak_energy_residual=max(abs(r['energy_minus_measured_work']) for r in rows)
                  if wall == 'reflected' else None)
    return SimpleNamespace(initial=initial, rows=rows, profile=errors, report=report,
                           controls=(g, u, rho0, p0, dx, s['tLimit'], s['precision'], s['kernel'],
                                     s['supportMode'], s['n_h'], s['cflFactor']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sampled', type=Path)
    parser.add_argument('reflected', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    a, b = measure(args.sampled, 'sampled'), measure(args.reflected, 'reflected')
    if a.initial != b.initial or a.controls != b.controls:
        raise ValueError('Gas initial states or solver controls differ')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'compression.json').write_text(json.dumps(
        dict(sampled=a.report, reflected=b.report), indent=2, allow_nan=False)+'\n')
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained')
    pressure, rms, profile, work = axs.flat
    for run, color, name in ((a, '#006b7e', 'Sampled'), (b, '#b34b19', 'Reflected')):
        x = [r['ratio'] for r in run.rows]
        for ax, field in ((pressure, 'mean_p'), (rms, 'rms_p_pct')):
            ax.plot(x, [r[field] for r in run.rows], color=color, lw=2.6, label=name)
        profile.plot(range(1, len(run.profile)+1), run.profile, lw=2, color=color, label=name)
    pressure.plot(x, [r['exact_p'] for r in b.rows], 'k--', lw=1.4, label='Exact')
    for run, color in ((a, '#006b7e'), (b, '#b34b19')):
        work.plot([r['ratio'] for r in run.rows],
                  [100*(r['energy_gain']-r['exact_work'])/run.rows[-1]['exact_work'] for r in run.rows],
                  lw=2, color=color)
    pressure.legend(frameon=False)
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
