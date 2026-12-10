"""Compare the Re=10 channel benchmark with the no-slip startup solution."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from plot_channel_drag import LABELS, load_run, mass_weighted_profile


def startup(run, time, heights=()):
    """Evaluate the sine expansion verified in maple/75_poiseuille_startup.mpl."""
    if time == 0:
        return np.zeros(len(heights)), 0., 0.
    with mp.workdps(30):
        gap = mp.mpf(run['gap'])
        nu = mp.mpf(run['drive_scale_nu'])
        acceleration = mp.mpf(run['body_acceleration'])
        density = mp.mpf(run['rest_density'])
        rate = nu * (mp.pi / gap)**2 * time
        # Beyond this index the heat exponent is at least 48. The algebraic
        # coefficients decay too, so the neglected tail is below plot accuracy.
        limit = int(mp.ceil(mp.sqrt(48 / rate)))
        modes = [(n, 4 * acceleration * gap**2 / (nu * (mp.pi * n)**3) * mp.exp(-rate * n**2))
                 for n in range(1, limit + 1, 2)]
        velocity = np.array([float(acceleration * y * (gap - y) / (2 * nu)
                                   - mp.fsum(c * mp.sin(n * mp.pi * y / gap) for n, c in modes))
                             for y in heights])
        bulk = acceleration * gap**2 / (12 * nu) - mp.fsum(2 * c / (n * mp.pi) for n, c in modes)
        shear = density * acceleration * gap / 2 - density * nu * mp.fsum(
            n * mp.pi / gap * c for n, c in modes)
        return velocity, float(bulk), float(shear)


def row_drift(initial, profile, run):
    """RMS wall-normal displacement relative to each particle's initial row."""
    initial_order = np.argsort(initial['uids'])
    order = np.argsort(profile['uids'])
    if not np.array_equal(np.asarray(initial['uids'])[initial_order], np.asarray(profile['uids'])[order]):
        raise ValueError('Poiseuille drift measurement requires the same fluid particles')
    y0 = np.asarray(initial['samples'])[initial_order, 0]
    y = np.asarray(profile['samples'])[order, 0]
    dx = run['dx']
    row = np.floor((y0 + run['gap'] / 2) / dx).astype(int)
    displacement = y - y0
    counts = np.bincount(row)
    row_mean = np.bincount(row, weights=displacement) / counts
    drift = (displacement - row_mean[row]) / dx
    wall_band = run['gap'] / 2 - np.abs(y0) <= run['support']
    centre = np.abs(y0) < run['gap'] / 4
    row_rms = np.sqrt(np.bincount(row, weights=drift**2) / counts)
    return dict(within_initial_row_drift_rms_dx=float(np.sqrt(np.mean(drift**2))),
                wall_band_initial_row_drift_rms_dx=float(np.sqrt(np.mean(drift[wall_band]**2))),
                central_half_initial_row_drift_rms_dx=float(np.sqrt(np.mean(drift[centre]**2))),
                initial_row_drift_rms_dx=row_rms.tolist())


def compare(root, models):
    runs = {model: load_run(root, model) for model in models}
    base, _, _ = runs[models[0]]
    for model, (run, _, _) in runs.items():
        for key in ('fluid_initial_sha256', 'gap', 'period', 'drive', 'drive_scale_nu', 'eos'):
            if run[key] != base[key]:
                raise ValueError(f'{model} changes Poiseuille input {key}')

    gap, nu, drive = base['gap'], base['drive_scale_nu'], base['body_acceleration']
    peak = drive * gap**2 / (8 * nu)
    finish = max(rows[-1]['t'] for _, rows, _ in runs.values())
    time_grid = np.linspace(0., finish, 220)
    theory = np.array([startup(base, time)[1:] for time in time_grid])
    heights = np.linspace(0., gap, 150)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    bulk_ax, shear_ax, profile_ax, crossflow_ax = axes.flat
    drift_fig, drift_axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout='constrained')
    bulk_ax.plot(time_grid, theory[:, 0], 'k--', lw=1.2, label='No-slip reference')
    shear_ax.plot(time_grid, theory[:, 1], 'k--', lw=1.2)
    profile_ax.plot(startup(base, finish, heights)[0], heights, 'k--', lw=1.2)
    metrics = {}
    for model, (run, rows, profiles) in runs.items():
        time, bulk, transverse = np.array([(r['t'], r['bulk_speed'], r['rms_crossflow']) for r in rows]).T
        wall = LABELS.get(run['model'], run['model'])
        shift = 'shift on' if run['shifting'] else 'shift off'
        if run['shifting'] and run.get('shift_corrections'):
            shift = 'corrected shift'
        label = f'{wall}, {shift}'
        signal, = bulk_ax.plot(time, bulk, label=label)
        color = signal.get_color()
        force = [(r['force_time'], r['viscous_drag']) for r in rows if 'force_time' in r]
        force_time, wall_drag = np.asarray(force).T
        shear_ax.plot(force_time, wall_drag / (2 * run['period']), color=color)
        for key, style, band_label in (('rms_crossflow', '-', 'All fluid'),
                                       ('rms_crossflow_wall_band', '--', 'Within one support of a wall'),
                                       ('rms_crossflow_central_half', ':', 'Central half')):
            crossflow = np.array([r[key] for r in rows])
            crossflow_ax.semilogy(time, np.where(crossflow > 0, crossflow, np.nan), style, color=color,
                                  label=band_label if model == models[0] else None)
        mean_y, mean_u = mass_weighted_profile(run, profiles[-1])
        profile_ax.plot(mean_u, mean_y, 'o', ms=3, color=color)

        profile_metrics = []
        for profile in profiles:
            mean_y, mean_u = mass_weighted_profile(run, profile)
            time_profile = profile['t']
            exact, exact_bulk, _ = startup(run, time_profile, mean_y)
            profile_metrics.append(dict(
                time=time_profile, reference_bulk_speed=exact_bulk,
                bulk_speed=float(profile.get('bulk_speed', bulk[-1])),
                profile_rmse_over_peak=float(np.sqrt(np.mean((mean_u - exact)**2)) / peak),
                **row_drift(profiles[0], profile, run),
            ))
        for axis, index in zip(drift_axes, (max(len(profiles) - 2, 0), -1), strict=True):
            profile = profile_metrics[index]
            drift = np.array(profile['initial_row_drift_rms_dx'])
            row_heights = (np.arange(len(drift)) + .5) * run['dx']
            axis.scatter(row_heights, drift, s=12, color=color, label=f"{label} ({profile['time']:.2f} s)")
        metrics[model] = dict(
            profiles=profile_metrics, reynolds=peak * gap / nu, fluid_count=run['fluid_count'],
            peak_crossflow_rms=float(transverse.max()),
            final_viscous_shear=float(wall_drag[-1] / (2 * run['period'])),
            steps=run['steps'], wall_seconds=run['wall_seconds'],
            mean_step_ms=float(np.mean([row['stepTime_ms'] for row in rows[1:]])),
        )

    bulk_ax.set(xlabel='Time (s)', ylabel='Bulk streamwise speed (m/s)')
    shear_ax.set(xlabel='Time (s)', ylabel='Mean viscous wall shear (Pa)')
    profile_ax.set(xlabel='Final streamwise velocity (m/s)', ylabel='Height above floor (m)', ylim=(0., gap))
    crossflow_ax.set(xlabel='Time (s)', ylabel='Transverse velocity RMS (m/s)')
    bulk_ax.legend(frameon=False)
    crossflow_ax.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(root / 'poiseuille-re10.png', dpi=200)
    plt.close(fig)
    for axis in drift_axes:
        axis.set_yscale('symlog', linthresh=1e-5)
        axis.set(xlabel='Initial height above floor (m)', xlim=(0., gap), ylim=(0., None))
        axis.legend(frameon=False)
        axis.grid(alpha=.2)
    drift_axes[0].set_ylabel('Within-row displacement RMS (Δx)')
    drift_fig.savefig(root / 'poiseuille-row-drift.png', dpi=200)
    plt.close(drift_fig)
    (root / 'comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--models', nargs='+', default=['sampled'])
    args = parser.parse_args()
    compare(args.root, args.models)
