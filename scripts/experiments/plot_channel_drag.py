"""Plot periodic-channel wall shear, bulk speed and particle velocity profiles."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LABELS = {'scalar': 'Analytic · scalar mirror', 'projected': 'Analytic · projected affine',
          'sampled': 'Sampled · no-slip'}


def load_run(root, model):
    path = root / model
    summary = json.loads((path / 'summary.json').read_text())
    rows = json.loads((path / 'trajectory.json').read_text())
    profile, = json.loads((path / 'profiles.json').read_text())
    return summary, rows, profile


def plot_comparison(root, models):
    runs = {model: load_run(root, model) for model in models}
    base, _, _ = runs[models[0]]
    for run, _, _ in runs.values():
        for key in ('fluid_initial_sha256', 'drive', 'period', 'gap'):
            if run[key] != base[key]:
                raise ValueError(f'{run["model"]} changes the channel input {key}')

    fig, (drag_ax, speed_ax, profile_ax) = plt.subplots(1, 3, figsize=(13.5, 4.2), layout='constrained')
    wall_length = 2 * base['period']
    balance_stress = base['drive'] / wall_length
    drag_ax.axhline(1e3 * balance_stress, color='0.35', ls='--', lw=1.2, label='Steady force balance')
    metrics = {}
    for model, (run, rows, profile) in runs.items():
        t = np.array([row['t'] for row in rows])
        bulk = np.array([row['bulk_speed'] for row in rows])
        measured = np.array([i for i, row in enumerate(rows) if 'force_time' in row])
        force_time = np.array([rows[i]['force_time'] for i in measured])
        pressure = np.array([rows[i]['pressure_drag'] for i in measured])
        viscous = np.array([rows[i]['viscous_drag'] for i in measured])
        initial_pressure, initial_viscous = np.sum(run['initial_wall_drag'], axis=0)
        signal, = drag_ax.plot(np.r_[0., force_time], 1e3 * np.r_[initial_viscous, viscous] / wall_length,
                               label=LABELS[model], lw=2.)
        color = signal.get_color()
        speed_ax.plot(t, bulk, color=color, lw=2.)

        y, velocity, mass = np.asarray(profile['samples']).T
        eta = y / run['gap'] + .5
        nrows = round(run['gap'] / run['dx'])
        bins = np.clip(np.floor(eta * nrows).astype(int), 0, nrows - 1)
        mass_in_bin = np.bincount(bins, weights=mass, minlength=nrows)
        occupied = mass_in_bin > 0
        mean_y = np.bincount(bins, weights=mass * eta, minlength=nrows)[occupied] / mass_in_bin[occupied]
        mean_u = np.bincount(bins, weights=mass * velocity, minlength=nrows)[occupied] / mass_in_bin[occupied]
        profile_ax.plot(mean_u, mean_y, 'o-', color=color, ms=3.5, lw=1.5)

        force_from_momentum = run['drive'] - run['fluid_mass'] * np.diff(bulk) / np.diff(t)
        residual = force_from_momentum[measured - 1] - (pressure + viscous)
        tail = force_time >= t[-1] - .5
        bulk_tail = t >= t[-1] - .5
        tail_speed, tail_time = bulk[bulk_tail], t[bulk_tail]
        stage_speed = np.r_[bulk[0], np.interp(force_time, t, bulk)]
        stage_drag = np.r_[initial_viscous, viscous]
        drag_at_shared_speed = {}
        for shared_speed in (.35, .40):
            crossings = np.flatnonzero(stage_speed >= shared_speed)
            value = None
            if len(crossings) and crossings[0] > 0:
                i = crossings[0]
                value = np.interp(shared_speed, stage_speed[i - 1:i + 1], stage_drag[i - 1:i + 1])
            drag_at_shared_speed[f'{shared_speed:.2f}'] = value
        metrics[model] = dict(
            initial_pressure_drag=initial_pressure, initial_viscous_drag=initial_viscous,
            viscous_drag_at_bulk_speed=drag_at_shared_speed,
            mean_viscous_drag_last_half_second=viscous[tail].mean(),
            peak_abs_pressure_drag=np.abs(pressure).max(), final_speed=bulk[-1], final_time=t[-1],
            mean_speed_in_outermost_rows=np.mean(mean_u[[0, -1]]),
            mean_acceleration_last_half_second=(tail_speed[-1] - tail_speed[0]) / (tail_time[-1] - tail_time[0]),
            momentum_residual_rms_over_drive=np.sqrt(np.mean(residual**2)) / run['drive'],
            max_crossflow=max(row['rms_crossflow'] for row in rows),
            min_wall_gap_dx=(run['gap'] / 2 - max(row['max_abs_y'] for row in rows)) / run['dx'],
            steps=run['steps'], wall_seconds=run['wall_seconds'],
            mean_step_ms=np.mean([row['stepTime_ms'] for row in rows[1:]]),
        )

    for ax in (drag_ax, speed_ax, profile_ax):
        ax.grid(alpha=.2)
    drag_ax.set(xlabel='Time (s)', ylabel='Mean viscous wall shear (mPa)')
    drag_ax.legend(loc='best', fontsize=8, frameon=False)
    speed_ax.set(xlabel='Time (s)', ylabel='Bulk streamwise velocity (m/s)')
    profile_ax.set(xlabel='Final streamwise velocity (m/s)', ylabel='Height across channel / gap', ylim=(0., 1.))
    fig.savefig(root / 'channel-drag.png', dpi=200)
    (root / 'comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--models', choices=tuple(LABELS), nargs='+', default=tuple(LABELS))
    args = parser.parse_args()
    plot_comparison(args.root, args.models)
