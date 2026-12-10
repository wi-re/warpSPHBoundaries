"""Plot periodic-channel wall shear, bulk speed and particle velocity profiles."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LABELS = {'scalar': 'Analytic · scalar mirror', 'projected': 'Analytic · projected affine',
          'sampled': 'Sampled · no-slip'}
SHARED_SPEEDS = (.35, .40)
WALL_DISTANCES_MM = (2, 4, 8)


def load_run(root, model):
    path = root / model
    summary = json.loads((path / 'summary.json').read_text())
    rows = json.loads((path / 'trajectory.json').read_text())
    profiles = json.loads((path / 'profiles.json').read_text())
    return summary, rows, profiles


def mass_weighted_profile(run, profile, *, fold=False):
    y, velocity, mass = np.asarray(profile['samples']).T
    gap = run['gap']
    coordinate = gap / 2 - np.abs(y) if fold else gap / 2 + y
    nrows = round((gap / 2 if fold else gap) / run['dx'])
    bins = np.clip(np.floor(coordinate / run['dx']).astype(int), 0, nrows - 1)
    mass_in_bin = np.bincount(bins, weights=mass, minlength=nrows)
    occupied = mass_in_bin > 0
    mean_y = np.bincount(bins, weights=mass * coordinate, minlength=nrows)[occupied] / mass_in_bin[occupied]
    mean_u = np.bincount(bins, weights=mass * velocity, minlength=nrows)[occupied] / mass_in_bin[occupied]
    return mean_y, mean_u


def compare_near_wall(root, runs, colors, coarse):
    base, _, base_profiles = next(iter(runs.values()))
    wall_view = base['gap'] / 6
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout='constrained')
    metrics = {}
    for model, (run, rows, profiles) in runs.items():
        by_speed = {profile.get('reference_speed'): profile for profile in profiles}
        metrics[model] = {}
        for ax, speed in zip(axes, (*SHARED_SPEEDS, None), strict=True):
            profile = by_speed.get(speed)
            if profile is None:
                continue
            distance, velocity = mass_weighted_profile(run, profile, fold=True)
            label = LABELS[model] if speed == SHARED_SPEEDS[0] else None
            shown = distance <= wall_view + run['dx']
            ax.plot(1e3 * distance[shown], velocity[shown], 'o-', color=colors[model], ms=3.5, label=label)
            velocities = np.interp(np.asarray(WALL_DISTANCES_MM) * 1e-3, distance, velocity,
                                   left=np.nan, right=np.nan)
            key = f'bulk_{speed:.2f}' if speed is not None else 'final'
            metrics[model][key] = dict(
                time=profile['t'], bulk_speed=profile.get('bulk_speed', rows[-1]['bulk_speed']),
                first_band_distance_mm=1e3 * distance[0], first_band_speed_m_s=velocity[0],
                velocity_m_s_by_distance_mm={str(d): float(v) if np.isfinite(v) else None
                                             for d, v in zip(WALL_DISTANCES_MM, velocities, strict=True)},
            )

        if coarse is not None:
            prior, _, prior_profiles = load_run(coarse, model)
            for key in ('gap', 'period', 'body_acceleration', 'drive_scale_nu'):
                if not np.isclose(run[key], prior[key]):
                    raise ValueError(f'{model} changes {key} between resolutions')
            if not np.isclose(profiles[-1]['t'], prior_profiles[-1]['t'], atol=prior['initial_dt']):
                raise ValueError(f'{model} final profiles use different times')
            distance, velocity = mass_weighted_profile(prior, prior_profiles[-1], fold=True)
            shown = distance <= wall_view + prior['dx']
            axes[-1].plot(1e3 * distance[shown], velocity[shown], '--', color=colors[model], lw=1.3)

    for ax, speed in zip(axes[:-1], SHARED_SPEEDS, strict=True):
        ax.set_title(f'Bulk speed {speed:.2f} m/s')
    axes[-1].set_title(f'Final profiles at {base_profiles[-1]["t"]:.2f} s')
    if coarse is not None:
        axes[-1].plot([], [], 'k--', lw=1.3, label='Coarser lattice')
        axes[-1].legend(loc='lower right', frameon=False)
    for ax in axes:
        ax.set(xlabel='Distance from wall (mm)', xlim=(0., 1e3 * wall_view))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean streamwise velocity (m/s)')
    axes[0].set_ylim(bottom=0.)
    axes[0].legend(loc='lower right', fontsize=8, frameon=False)
    fig.savefig(root / 'near-wall-profiles.png', dpi=200)
    plt.close(fig)
    return metrics


def stability_diagnostics(root, runs, colors, coarse):
    """Expose departures from one-dimensional channel flow in saved data."""
    fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 6), sharey='row',
                             squeeze=False, layout='constrained')
    metrics = {}
    for column, (model, (run, rows, profiles)) in enumerate(runs.items()):
        history_ax, profile_ax = axes[:, column]
        color = colors[model]
        time = np.array([row['t'] for row in rows])
        crossflow = np.array([row['rms_crossflow'] for row in rows])
        history_ax.semilogy(time, np.where(crossflow > 0, 1e3 * crossflow, np.nan), color=color)
        if coarse is not None:
            _, prior_rows, _ = load_run(coarse, model)
            values = np.array([row['rms_crossflow'] for row in prior_rows])
            history_ax.semilogy([row['t'] for row in prior_rows],
                                np.where(values > 0, 1e3 * values, np.nan), '--', color=color)
        history_ax.axhline(1., color='0.45', lw=.8, ls=':')
        crossed = np.flatnonzero(crossflow >= 1e-3)
        metrics[model] = dict(
            crossflow_rms_at_end=crossflow[-1], peak_crossflow_rms=crossflow.max(),
            first_time_crossflow_rms_above_1_mm_s=time[crossed[0]] if crossed.size else None,
            snapshots=[],
        )

        # Interpolate each wall-normal mean separately over the full gap, so
        # shear across a bin and top–bottom asymmetry do not inflate the scatter.
        gap = run['gap']
        for profile in profiles:
            y, velocity, mass = np.asarray(profile['samples']).T
            height = y + gap / 2
            mean_y, mean_u = mass_weighted_profile(run, profile)
            residual = velocity - np.interp(height, mean_y, mean_u)
            core = np.abs(y) <= gap / 4
            weights = mass[core]
            core_residual = residual[core]
            metrics[model]['snapshots'].append(dict(
                t=profile['t'], bulk_speed=profile.get('bulk_speed', rows[-1]['bulk_speed']),
                core_streamwise_residual_rms=np.sqrt(np.average(core_residual**2, weights=weights)),
                max_abs_core_streamwise_residual=np.max(np.abs(core_residual)),
                core_mass_fraction_with_abs_residual_over_10_mm_s=np.average(
                    np.abs(core_residual) > .01, weights=weights),
            ))
        profile_ax.axvspan(.25, .75, color='0.9', zorder=0)
        profile_ax.axhline(0., color='0.45', lw=.8)
        profile_ax.scatter(height / gap, 1e3 * residual, color=color, s=4, alpha=.4, linewidths=0)
        history_ax.set(title=LABELS[model], xlabel='Time (s)', ylim=(1e-3, None))
        profile_ax.set(xlabel='Height across channel / gap', xlim=(0., 1.))
        history_ax.grid(alpha=.2)
        profile_ax.grid(alpha=.2)

    axes[0, 0].set_ylabel('Crossflow RMS (mm/s)')
    axes[1, 0].set_ylabel('Final streamwise residual (mm/s)')
    if coarse is not None:
        axes[0, 0].plot([], [], '-', color='0.25', label='Finer lattice')
        axes[0, 0].plot([], [], '--', color='0.25', label='Coarser lattice')
        axes[0, 0].legend(loc='lower right', frameon=False, fontsize=8)
    fig.savefig(root / 'channel-stability.png', dpi=200)
    plt.close(fig)
    return metrics


def compare_shifting(baseline, control, model):
    if model == 'sampled':
        raise ValueError('The contact comparison uses the analytic wall impulse')
    shifted, shifted_rows, _ = load_run(baseline, model)
    unshifted, unshifted_rows, _ = load_run(control, model)
    for key in ('fluid_initial_sha256', 'drive', 'period', 'gap', 'alpha'):
        if shifted[key] != unshifted[key]:
            raise ValueError(f'{model} changes {key} in the shifting control')
    if not shifted.get('shifting', True) or unshifted['shifting']:
        raise ValueError('The shifting control requires a shifted baseline and an unshifted run')

    end = min(shifted_rows[-1]['t'], unshifted_rows[-1]['t'])
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout='constrained')
    crossflow_ax, band_ax, gap_ax = axes
    metrics = {}
    for key, label, run, history in (('shifted', 'Shifting on', shifted, shifted_rows),
                                     ('unshifted', 'Shifting off', unshifted, unshifted_rows)):
        rows = [row for row in history if row['t'] <= end]
        time = np.array([row['t'] for row in rows])
        crossflow = 1e3 * np.array([row['rms_crossflow'] for row in rows])
        gap_dx = (run['gap'] / 2 - np.array([row['max_abs_y'] for row in rows])) / run['dx']
        signal, = crossflow_ax.semilogy(time, np.where(crossflow > 0, crossflow, np.nan), label=label)
        gap_ax.plot(time, gap_dx, color=signal.get_color())
        # The analytic impulse in warpSPH/modules/mdbc/elementWall.py can
        # only act below this gap, evaluated after shifting.
        contact = np.flatnonzero(gap_dx < .25)
        onset = np.flatnonzero(crossflow >= 1.)
        metrics[key] = dict(
            first_eligible_contact_time=time[contact[0]] if contact.size else None,
            crossflow_crossing_time=time[onset[0]] if onset.size else None,
            bulk_speed_at_crossing=rows[onset[0]]['bulk_speed'] if onset.size else None,
            minimum_gap_before_crossing_dx=gap_dx[:onset[0] + 1].min() if onset.size else None,
            crossflow_mm_s_at_end=crossflow[-1], time_at_end=time[-1],
        )
        if key == 'unshifted':
            for label, field in (('Within one support of a wall', 'rms_crossflow_wall_band'),
                                 ('Central half', 'rms_crossflow_central_half')):
                values = 1e3 * np.array([row[field] for row in rows])
                band_ax.semilogy(time, np.where(values > 0, values, np.nan), label=label)
                crossed = np.flatnonzero(values >= 1.)
                metrics[key][field + '_crossing_time'] = time[crossed[0]] if crossed.size else None

    for ax in (crossflow_ax, band_ax):
        ax.axhline(1., color='0.45', lw=.8, ls=':')
        ax.set(ylabel='Crossflow RMS (mm/s)', ylim=(1e-3, None))
        ax.legend(loc='lower right', frameon=False, fontsize=8)
    band_ax.set_title('Shifting off')
    gap_ax.axhline(.25, color='0.45', lw=.8, ls=':', label='Impulse threshold')
    gap_ax.set(ylabel='Minimum wall gap / particle spacing')
    gap_ax.legend(loc='lower left', frameon=False, fontsize=8)
    for ax in axes:
        ax.set(xlabel='Time (s)', xlim=(0., end))
        ax.grid(alpha=.2)
    fig.savefig(control / 'shift-control.png', dpi=200)
    plt.close(fig)
    (control / 'shift-control.json').write_text(json.dumps(metrics, indent=2) + '\n')


def summarize_transverse_work(root, model):
    _, history, _ = load_run(root, model)
    parts = {'fluid_pressure': 'Fluid pressure', 'wall_pressure': 'Wall pressure',
             'fluid_viscosity': 'Fluid viscosity', 'wall_viscosity': 'Wall viscosity'}
    onset = next(i for i, row in enumerate(history) if row['rms_crossflow_wall_band'] >= 1e-3)
    # The last crossing out of the low-amplitude range before the sustained rise.
    i = next(i for i in range(onset - 1, -1, -1) if history[i]['rms_crossflow_wall_band'] < 1e-4)
    start = history[i + 1]['t']
    rows = [row for row in history if row['t'] >= start and 'wall_band_power_total' in row]
    time = np.array([row['t'] for row in rows])
    data = {key: np.array([row[f'wall_band_power_{key}'] for row in rows]) for key in parts}
    total = np.array([row['wall_band_power_total'] for row in rows])

    def cumulative(power):
        return np.r_[0., np.cumsum(.5 * (power[1:] + power[:-1]) * np.diff(time))]

    work = {key: cumulative(values) for key, values in data.items()}
    total_work = cumulative(total)
    residual = total - sum(data.values())
    energy_change = .5 * (rows[-1]['rms_crossflow_wall_band']**2 - rows[0]['rms_crossflow_wall_band']**2)
    metrics = dict(start_time=time[0], end_time=time[-1],
                   work_per_mass={key: values[-1] for key, values in work.items()},
                   net_work_per_mass=total_work[-1],
                   measured_band_energy_change_per_mass=energy_change,
                   relative_work_residual=cumulative(np.abs(residual))[-1] / cumulative(np.abs(total))[-1])
    (root / 'transverse-work.json').write_text(json.dumps(metrics, indent=2) + '\n')

    fig, (ax, net_ax) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for key, values in work.items():
        ax.plot(time, 1e6 * values, label=parts[key])
    net_ax.plot(time, 1e6 * (work['fluid_pressure'] + work['wall_pressure']), label='Net pressure')
    net_ax.plot(time, 1e6 * (work['fluid_viscosity'] + work['wall_viscosity']), label='Net viscosity')
    net_ax.plot(time, 1e6 * total_work, 'k--', label='Measured total')
    ax.set_title('Fluid and wall contributions')
    net_ax.set_title('Net work by term')
    for panel in (ax, net_ax):
        panel.set(xlabel='Time (s)', ylabel='Transverse work per unit mass (µJ/kg)')
        panel.grid(alpha=.2)
        panel.legend(frameon=False, fontsize=8)
    fig.savefig(root / 'transverse-work.png', dpi=200)
    plt.close(fig)


def plot_comparison(root, models, coarse):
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
    colors = {}
    for model, (run, rows, profiles) in runs.items():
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
        colors[model] = color
        speed_ax.plot(t, bulk, color=color, lw=2.)

        mean_y, mean_u = mass_weighted_profile(run, profiles[-1])
        profile_ax.plot(mean_u, mean_y / run['gap'], 'o-', color=color, ms=3.5, lw=1.5)

        force_from_momentum = run['drive'] - run['fluid_mass'] * np.diff(bulk) / np.diff(t)
        residual = force_from_momentum[measured - 1] - (pressure + viscous)
        tail = force_time >= t[-1] - .5
        bulk_tail = t >= t[-1] - .5
        tail_speed, tail_time = bulk[bulk_tail], t[bulk_tail]
        stage_speed = np.r_[bulk[0], np.interp(force_time, t, bulk)]
        stage_drag = np.r_[initial_viscous, viscous]
        drag_at_shared_speed = {}
        for shared_speed in SHARED_SPEEDS:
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
    plt.close(fig)
    if all(all(s in {p.get('reference_speed') for p in profiles} for s in SHARED_SPEEDS)
           for _, _, profiles in runs.values()):
        near_wall = compare_near_wall(root, runs, colors, coarse)
        for model in models:
            metrics[model]['near_wall'] = near_wall[model]
    stability = stability_diagnostics(root, runs, colors, coarse)
    for model in models:
        metrics[model]['stability'] = stability[model]
    (root / 'comparison.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--models', choices=tuple(LABELS), nargs='+', default=tuple(LABELS))
    parser.add_argument('--coarse', type=Path, help='Directory of coarser runs for the final profile comparison')
    parser.add_argument('--unshifted', type=Path, help='Compare one model with a run at the same resolution, shifting off')
    parser.add_argument('--transverse-work', action='store_true', help='Summarize the transverse work audit in the run')
    args = parser.parse_args()
    if args.transverse_work:
        if len(args.models) != 1 or args.unshifted is not None:
            parser.error('--transverse-work requires exactly one audited run')
        summarize_transverse_work(args.root, args.models[0])
    elif args.unshifted is not None:
        if len(args.models) != 1:
            parser.error('--unshifted requires exactly one model')
        compare_shifting(args.root, args.unshifted, args.models[0])
    else:
        plot_comparison(args.root, args.models, args.coarse)
