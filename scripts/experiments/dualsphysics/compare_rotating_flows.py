"""Compare DualSPHysics rotating flows with their exact incompressible solutions."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import j1, jvp, y1, yvp

from warpSPHCases.dualsphysics import frames, save_csv


A, B, NU = .20, .50, .0185


def modes(count):
    roots = []
    def characteristic(k):
        return j1(k*B)*y1(k*A) - y1(k*B)*j1(k*A)

    step = np.pi/(4*(B-A))
    left = step / 2
    while len(roots) < count:
        right = left + step
        if characteristic(left)*characteristic(right) < 0:
            roots.append(brentq(characteristic, left, right, xtol=1.e-12))
        left = right
    k = np.asarray(roots)
    ja, ya = j1(k*A), y1(k*A)
    def derivative(r):
        return k*(jvp(1, k*r)*ya - yvp(1, k*r)*ja)

    da, db = derivative(A), derivative(B)
    amplitudes = -2*A**2*da/(B**2*db**2-A**2*da**2)
    return k, ja, ya, amplitudes


def couette_exact(radius, time, spectrum):
    if time == 0.:
        return np.zeros_like(radius)
    k, ja, ya, amplitude = spectrum
    ks = k[:, None]*radius[None, :]
    phi = j1(ks)*ya[:, None] - y1(ks)*ja[:, None]
    steady = A**2*B**2/(B**2-A**2)*(1/radius-radius/B**2)
    return steady + (amplitude*np.exp(-NU*time*k*k)) @ phi


def green_velocity(x, z):
    theta, eta = np.pi*x, np.pi*z
    return np.cos(theta)*np.sin(eta), -np.sin(theta)*np.cos(eta)


def summarize_green(x, z, u, w, rho, dp, sound):
    theta, eta = np.pi*x, np.pi*z
    u_exact, w_exact = green_velocity(x, z)
    p_exact = -.25 * (np.cos(2*theta)+np.cos(2*eta))
    d = .5-np.maximum(np.abs(x), np.abs(z))
    boundary = d < 4*dp
    p = sound**2/7*(rho**7-1)
    raw = p-p_exact
    residual = raw-raw.mean()
    speed_error = np.hypot(u-u_exact, w-w_exact)
    return dict(wall_velocity_mae_m_s=float(speed_error[boundary].mean()),
                bulk_velocity_mae_m_s=float(speed_error[~boundary].mean()),
                wall_pressure_mae_Pa=float(np.abs(residual[boundary]).mean()),
                bulk_pressure_mae_Pa=float(np.abs(residual[~boundary]).mean()),
                mean_pressure_offset_Pa=float(raw.mean()),
                kinetic_energy_per_span_J_m=.5*dp**2*float(np.sum(u*u+w*w)),
                particles_outside=int(np.count_nonzero(d < 0.)),
                maximum_penetration_m=float(max(0, -d.min())))


def summarize_periodic(x, z, u, w, rho, time, spec):
    theta, eta = x+np.pi/2, z+np.pi/2
    decay = np.exp(-2*spec['kinematic_viscosity_m2_s']*time)
    u_exact = decay*np.cos(theta)*np.sin(eta)
    w_exact = -decay*np.sin(theta)*np.cos(eta)
    p_exact = -.25*decay**2*(np.cos(2*theta)+np.cos(2*eta))
    p = spec['sound_speed_m_s']**2/7*(rho**7-1)
    raw = p-p_exact
    dp = spec['spacing_m']
    return dict(velocity_mae_m_s=float(np.hypot(u-u_exact, w-w_exact).mean()),
                pressure_mae_Pa=float(np.abs(raw-raw.mean()).mean()),
                mean_pressure_offset_Pa=float(raw.mean()),
                volume_relative_error=float(dp**2*np.sum(1/rho)/spec['length_m']**2-1),
                kinetic_energy_per_span_J_m=.5*dp**2*float(np.sum(u*u+w*w)),
                exact_kinetic_energy_per_span_J_m=spec['length_m']**2/4*float(decay**2))


def compare(root):
    spec = json.loads((root/'spec.json').read_text())
    case = spec['case']
    green = case == 'green'
    periodic = case == 'periodic'
    spectrum = modes(35) if case == 'couette' else None
    dp = spec['spacing_m']
    rows, profiles = [], {}
    targets = [1., 2., 5., 10., 25.]
    bins = np.linspace(A, B, 13)
    for time, values, counts in frames(root):
        x, z, ids, u, w, rho = values.T
        count = counts['NpSave'] if periodic else counts['NpfSim']
        assert len(ids) == int(count.replace(',', ''))
        assert len(np.unique(ids)) == len(ids) and np.isfinite(values).all()
        extra = {}
        if green:
            extra = summarize_green(x, z, u, w, rho, dp, spec['sound_speed_m_s'])
        elif periodic:
            extra = summarize_periodic(x, z, u, w, rho, time, spec)
        else:
            r = np.hypot(x, z)
            dr = np.minimum(r-A, B-r)
            radial = (x*u+z*w)/r
            tangential = (-z*u+x*w)/r
            inside = dr >= 0
            exact = couette_exact(r[inside], time, spectrum)
            extra = dict(tangential_mae_m_s=float(np.abs(tangential[inside]-exact).mean()),
                         rms_radial_m_s=float(np.sqrt(np.mean(radial**2))),
                         max_abs_radial_m_s=float(np.max(np.abs(radial))),
                         particles_outside=int(np.count_nonzero(~inside)),
                         maximum_penetration_m=float(max(0, -dr.min())))
            if targets and time >= targets[0]:
                target = targets.pop(0)
                slot = np.searchsorted(bins, r[inside], side='right')-1
                profiles[target] = [
                    dict(r_m=float(r[inside][slot == i].mean()), computed_m_s=float(tangential[inside][slot == i].mean()),
                         reference_m_s=float(exact[slot == i].mean()))
                    for i in range(len(bins)-1) if np.any(slot == i)]
        rows.append(dict(time_s=time, fluid_particles=len(ids),
                         excluded_position=int(counts['NpOutPos'].replace(',', '')),
                         excluded_density=int(counts['NpOutRho'].replace(',', '')), **extra))
    assert rows[-1]['time_s'] >= spec['duration_s']
    assert rows[0]['fluid_particles']-rows[-1]['fluid_particles'] == sum(
        r['excluded_position']+r['excluded_density'] for r in rows)
    if green:
        assert rows[0]['wall_velocity_mae_m_s'] < 1.e-7 and rows[0]['bulk_velocity_mae_m_s'] < 1.e-7
        assert abs(rows[0]['kinetic_energy_per_span_J_m']-.25) < 1.e-7
        assert rows[0]['wall_pressure_mae_Pa'] < 5.e-5 and rows[0]['bulk_pressure_mae_Pa'] < 5.e-5
    summary = dict(initial=rows[0], final=rows[-1])
    if periodic:
        assert rows[0]['velocity_mae_m_s'] < 1.e-7
        fit = [r for r in rows if r['time_s'] >= .25]
        rate = -np.polyfit([r['time_s'] for r in fit],
                           np.log([r['kinetic_energy_per_span_J_m'] for r in fit]), 1)[0]
        summary.update(fitted_kinematic_viscosity_m2_s=float(rate/4), fit_start_s=fit[0]['time_s'])
    else:
        summary.update(deepest_penetration_m=max(r['maximum_penetration_m'] for r in rows),
                       most_outside=max(r['particles_outside'] for r in rows), profiles=profiles)
    save_csv(root/'accuracy-history.csv', rows)
    (root/'accuracy.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot(root, rows, profiles, case)


def plot(root, rows, profiles, case):
    time = [r['time_s'] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    if case == 'green':
        a, b = axes
        a.plot(time, [r['wall_velocity_mae_m_s'] for r in rows], label='Within one support of wall')
        a.plot(time, [r['bulk_velocity_mae_m_s'] for r in rows], label='Interior')
        a.set(xlabel='Time (s)', ylabel='Velocity error, mean vector norm (m/s)')
        b.plot(time, [4*r['kinetic_energy_per_span_J_m'] for r in rows], label='DualSPHysics')
        b.axhline(1., color='.3', linestyle='--', label='Euler')
        b.set(xlabel='Time (s)', ylabel='Kinetic energy / exact')
        a.legend(frameon=False)
        b.legend(frameon=False)
    elif case == 'periodic':
        a, b = axes
        a.plot(time, [r['kinetic_energy_per_span_J_m'] for r in rows], label='DualSPHysics')
        a.plot(time, [r['exact_kinetic_energy_per_span_J_m'] for r in rows], 'k--', label='Analytic decay')
        a.set(xlabel='Time (s)', ylabel='Kinetic energy per unit span (J/m)')
        b.plot(time, [r['velocity_mae_m_s'] for r in rows], color='#205c85')
        b.set(xlabel='Time (s)', ylabel='Velocity error, mean vector norm (m/s)')
        a.legend(frameon=False)
    else:
        a, b = axes
        for t in [1., 2., 5., 25.]:
            rows_t = profiles[t]
            r = [r['r_m'] for r in rows_t]
            line, = a.plot(r, [r['computed_m_s'] for r in rows_t], 'o-', markersize=3, label=f'{t:g} s')
            a.plot(r, [r['reference_m_s'] for r in rows_t], '--', color=line.get_color())
        a.set(xlabel='Radius (m)', ylabel='Azimuthal velocity (m/s)')
        a.legend(frameon=False, title='Dashed · exact')
        b.plot(time, [r['rms_radial_m_s'] for r in rows], label='RMS radial velocity')
        b.plot(time, [r['tangential_mae_m_s'] for r in rows], label='Azimuthal MAE')
        b.set(xlabel='Time (s)', ylabel='Velocity error (m/s)')
        b.legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(root/'accuracy.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    compare(parser.parse_args().run)
