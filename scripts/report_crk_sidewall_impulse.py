"""Summarize the reflected Sod wedge's measured CRKSPH midpoint impulse."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import h5py
import numpy as np

from probe_crk_sidewalls import CROSSING_UIDS, UIDS
from report_crk_sod_failure import frames
from report_crk_sod_cylinder import geometry, plt
from report_reflected_sod_cylinder import load_accepted


def audit_history(folder):
    with (folder / 'sidewall-stages.csv').open(newline='') as stream:
        samples = [
            dict(sample=row['sample'], **{name: float(value) for name, value in row.items()
                                        if name != 'sample' and value != ''})
            for row in csv.DictReader(stream)
        ]
    with (folder / 'sidewall-closure.csv').open(newline='') as stream:
        closure = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(stream)]
    accepted = load_accepted(folder / 'accepted.csv')
    if [row['t'] for row in closure] != [row['t'] for row in accepted[1:]]:
        raise ValueError('Instrumented closure times differ from accepted.csv')
    by_uid = {uid: [] for uid in UIDS}
    for sample in samples:
        by_uid[int(sample['uid'])].append(sample)
    return by_uid, closure, accepted


def compare_reference(reference, accepted, by_uid):
    baseline = load_accepted(reference / 'accepted.csv')
    shared = min(len(accepted), len(baseline))
    identical = sum(a == b for a, b in zip(accepted[:shared], baseline[:shared], strict=True))
    run_times = {uid: {row['t']: row for row in history if row['sample'] == 'accepted'}
                 for uid, history in by_uid.items()}
    path, = reference.glob('*/trajectory.h5')
    maxima = dict.fromkeys(('x', 'y', 'vx', 'vy', 'rho', 'u', 'H'), 0.)
    compared = 0
    with h5py.File(path) as archive:
        uids = archive['combinedUIDs'][:]
        ids = {uid: int(np.flatnonzero(uids == uid).item()) for uid in UIDS}
        for t, key in frames(archive):
            if t not in run_times[UIDS[0]]:
                continue
            if 'frameUIDs' in archive and not np.array_equal(uids, archive['frameUIDs'][key][:]):
                raise ValueError(f'{path} has different UIDs at {t:.9g}')
            for uid, i in ids.items():
                x, y = archive['positions'][key][i]
                vx, vy = archive['velocities'][key][i]
                archived = dict(x=x, y=y, vx=vx, vy=vy, rho=archive['densities'][key][i],
                                u=archive['internalEnergies'][key][i], H=archive['supports'][key][i])
                for name, value in archived.items():
                    diff = abs(run_times[uid][t][name] - value)
                    maxima[name] = max(maxima[name], diff)
            compared += 1
    return identical, shared, compared, maxima


def integrate(history):
    first, *samples = history
    if first['sample'] != 'initial' or first['t'] != 0 or first['gap'] <= 0:
        raise ValueError('The tracked row must start on the gas side')
    # Contributions to outward velocity and displacement from each sampled
    # force. The midpoint velocity carries prior impulses plus half a base kick.
    gv = wv = gy = wy = 0.
    trajectory = []
    open_stages = {}
    sign = first['normal_y']
    v0 = sign * first['vy']
    for row in samples:
        if row['sample'] in ('base', 'midpoint'):
            open_stages[row['sample']] = row
        if row['sample'] != 'accepted':
            continue
        if set(open_stages) != {'base', 'midpoint'} or any(
            item['end_t'] != row['t'] or item['attempt'] != row['attempt'] for item in open_stages.values()
        ):
            raise ValueError('An accepted update is missing its production stages')
        base, mid = open_stages.pop('base'), open_stages.pop('midpoint')
        dt = row['dt']
        gy += dt * gv + sign * .5 * dt**2 * base['gas_ay']
        wy += dt * wv + sign * .5 * dt**2 * base['wall_ay']
        gv += sign * dt * mid['gas_ay']
        wv += sign * dt * mid['wall_ay']
        actual_v = sign * row['vy']
        actual_y = first['gap'] - row['gap']
        trajectory.append(dict(row=row, base=base, mid=mid, gv=gv, wv=wv, gy=gy, wy=wy,
                               v=actual_v, y=actual_y, v_error=actual_v - (v0 + gv + wv),
                               y_error=actual_y - (v0 * row['t'] + gy + wy)))
    if not trajectory or open_stages:
        raise ValueError('Expected complete accepted midpoint observations')
    return trajectory


def check_saved_reconstruction(histories, trajectories, dtype):
    """Check that exported states preserve the recorded scalar arithmetic."""
    def values(row, names):
        return np.array([row[name] for name in names.split()], dtype=dtype)

    def exact(observed, predicted, label, row):
        if not np.array_equal(observed, predicted):
            raise ValueError(f'{label} did not reproduce recorded FP values for UID {row["uid"]:g} '
                             f'at t={row["t"]:.9g}')

    half = dtype.type(.5)
    for uid, history in histories.items():
        for stage in history:
            if stage['sample'] in ('initial', 'accepted'):
                continue
            gas = values(stage, 'gas_ax gas_ay')
            wall = values(stage, 'wall_ax wall_ay')
            exact(values(stage, 'ax ay'), gas + wall, 'Acceleration split', stage)
            exact(values(stage, 'dxdt dydt'), values(stage, 'vx vy'), 'Position rate', stage)
        prior = history[0]
        for step in trajectories[uid]:
            base, midpoint, end = (step[key] for key in ('base', 'mid', 'row'))
            dt = dtype.type(end['dt'])
            for row, time_weight, stage in ((midpoint, half, base), (end, dtype.type(1), midpoint)):
                width = dt * time_weight
                exact(values(row, 't'), values(prior, 't') + width, 'Clock', row)
                exact(values(row, 'x y'), values(prior, 'x y') + width * values(stage, 'vx vy'),
                      'Position update', row)
                exact(values(row, 'vx vy'), values(prior, 'vx vy') + width * values(stage, 'ax ay'),
                      'Velocity update', row)
            prior = end


def plot_history(folder, histories, trajectories):
    """Show both the last inward kick before contact and the later recovery."""
    spec = json.loads((folder / 'resolved.json').read_text())['spec']
    dx = geometry(spec)[1]
    uid = CROSSING_UIDS[0]
    start = histories[uid][0]
    sign = start['normal_y']
    peers = [other for other in UIDS if other != uid and histories[other][0]['normal_y'] == sign]
    trace = trajectories[uid]
    times = np.array([0.] + [s['row']['t'] for s in trace])
    gaps = np.array([start['gap']] + [s['row']['gap'] for s in trace]) / dx
    exits = np.flatnonzero(gaps < 0)
    if not len(exits):
        return
    first = times[exits[0]]
    mid = [s['mid'] for s in trace]
    tm = [s['t'] for s in mid]
    ink, blue, red = '#17283a', '#007b83', '#b54619'
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), layout='constrained', sharex='col')
    (force, gap), (speed, pressure) = axes
    for ax in axes.flat:
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.axvline(first, color=red, lw=1.5, ls='--')
        ax.tick_params(labelsize=11)
    force.set_xlim(0, min(2 * first, times[-1]))
    gap.set_xlim(0, times[-1])
    for ax in (speed, gap, force):
        ax.axhline(0, color=ink, lw=.9)
    force.plot(tm, [sign * s['ay'] for s in mid], 'o-', color=ink, lw=2, ms=5)
    force.set_title('Net acceleration toward the wall', loc='left', weight='bold')
    speed.plot(times, [sign * start['vy']] + [s['v'] for s in trace], 'o-', color=blue, lw=2, ms=5)
    speed.set_title('Velocity toward the wall', loc='left', weight='bold')
    gap.plot(times, gaps, color=ink, lw=2.4)
    gap.fill_between(times, gaps, 0, where=gaps < 0, interpolate=True, color=red, alpha=.14)
    gap.set_title('Centre clearance in initial particle spacings', loc='left', weight='bold')
    gap.text(.5, .78, 'Gas', transform=gap.transAxes, color=ink, ha='center', fontsize=12)
    gap.text(.45, .30, 'Outside the box', transform=gap.transAxes, color=red, ha='center', fontsize=12)
    pressure.plot(tm, [s['p'] for s in mid], color=ink, lw=2.2, label=f'Particle {uid}')
    pressure.plot(tm, [median(trajectories[j][k]['mid']['p'] for j in peers) for k in range(len(mid))],
                  color=blue, lw=2.2, label='Three inward peers, median')
    pressure.set_title('Pressure used in the midpoint force', loc='left', weight='bold')
    pressure.legend(loc='lower right', frameon=False, fontsize=10)
    speed.set_xlabel('Time near first exit', fontsize=11)
    pressure.set_xlabel('Time through re-entry', fontsize=11)
    fig.suptitle(f'CRKSPH wedge  /  Lower wall, particle {uid}     ·     Dashed line marks first accepted exit',
                 fontsize=15, weight='bold', color=ink)
    fig.savefig(folder / 'sidewall-history.png', dpi=145)
    plt.close(fig)


def write_report(folder, reference):
    histories, closure, accepted = audit_history(folder)
    trajectories = {uid: integrate(rows) for uid, rows in histories.items()}
    precision = json.loads((folder / 'resolved.json').read_text())['spec']['precision']
    check_saved_reconstruction(histories, trajectories, np.dtype(precision))
    plot_history(folder, histories, trajectories)
    identical, expected, matching_frames, archive_error = compare_reference(reference, accepted, histories)
    if matching_frames:
        error = ', '.join(f'{name}={value:.3g}' for name, value in archive_error.items())
        archive_text = f'{matching_frames} matching saved times had maximum tracked-field differences {error}.'
    else:
        archive_text = 'The archives had no identical saved clocks for a field-by-field comparison.'
    checks = ', '.join(f'{name}={max(row[name] for row in closure):.3g}'
                       for name in ('force_base', 'force_mid', 'trial_x', 'trial_v', 'accepted_x', 'accepted_v'))
    lines = [
        '# Reflected CRKSPH wedge crossing impulse',
        '',
        f'{identical} of {expected} mutually available accepted-clock records match the original archive '
        f'exactly, including t=0. {archive_text}',
        '',
        'The probe records actual gas pressure plus viscosity acceleration, wall traction, and total '
        'acceleration. Outward velocity and acceleration are positive along the fixed top or bottom normal. '
        'Gap is positive on the gas side. Stage pressure is the pressure used in the RHS. Accepted pressure '
        'uses the ideal-gas EOS on the archived endpoint fields.',
        '',
        f'The production midpoint stages use c=(0, ½), a₁₀=½ and b=(0, 1). Checked '
        f'{len(closure)} accepted steps. Maximum absolute residuals in case units were {checks}. '
        f'{int(sum(row["attempts"] - 1 for row in closure))} discarded attempts were observed.',
        '',
        f'A separate {precision} reconstruction from the exported columns reproduced each recorded '
        'acceleration sum and position derivative exactly. It also reproduced the predictor and accepted '
        'clocks, positions and velocities for all eight tracked UIDs exactly.',
        '',
        '## Crossing observations',
        '',
        '| UID | First negative attempted midpoint t | Midpoint gap | Attempt | Prior accepted t | '
        'First negative accepted t | Accepted gap | First later nonnegative accepted t |',
        '| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    onset = {}
    for uid in CROSSING_UIDS:
        history = histories[uid]
        trial = next((row for row in history if row['sample'] in ('midpoint', 'retry_midpoint')
                      and row['gap'] < 0), None)
        trace = trajectories[uid]
        first = next((i for i, item in enumerate(trace) if item['row']['gap'] < 0), None)
        recovered = (next((item['row']['t'] for item in trace[first+1:] if item['row']['gap'] >= 0), None)
                     if first is not None else None)
        prior_t = trace[first - 1]['row']['t'] if first else 0.
        total = trace[first]['row'] if first is not None else None
        cells = (uid, trial['t'] if trial else None, trial['gap'] if trial else None,
                 trial['sample'] if trial else None, prior_t if total else None,
                 total['t'] if total else None, total['gap'] if total else None, recovered)
        lines.append('| ' + ' | '.join(fmt(cell) for cell in cells) + ' |')
        if first is not None:
            onset[uid] = first

    lines += [
        '',
        '## Stage pressure and acceleration at first accepted crossing',
        '',
        'Peer medians use the three fixed inward rows starting at the same x in each half of the channel.',
        '',
        '| UID | Step | Stage t | Gap | p / peer p | Outward v / peer v | '
        'Gas a / peer gas a | Wall a / peer wall a | Total a / peer total a |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for uid, first in onset.items():
        sign = histories[uid][0]['normal_y']
        peers = [peer for peer in UIDS if peer != uid and histories[peer][0]['normal_y'] == sign]
        for index, step_label in ((first - 1, 'prior'), (first, 'crossing'), (first + 1, 'next')):
            if index < 0 or index >= len(trajectories[uid]):
                continue
            for stage in ('base', 'mid'):
                row = trajectories[uid][index][stage]
                cells = [uid, f'{step_label} {stage}', row['t'], row['gap']]
                for name, direction in (('p', 1), ('vy', sign), ('gas_ay', sign), ('wall_ay', sign), ('ay', sign)):
                    other = median(trajectories[peer][index][stage][name] for peer in peers)
                    cells.append(f'{fmt(direction * row[name])} / {fmt(direction * other)}')
                lines.append('| ' + ' | '.join(fmt(cell) for cell in cells) + ' |')

    lines += [
        '',
        '## Integrated contributions',
        '',
        'The accepted specific impulse is Δt times midpoint acceleration. For each force the '
        'accepted displacement increment is Δt times that force’s previously accumulated velocity '
        'plus ½Δt² times its base acceleration. The prior velocity alone advances the attempted '
        'midpoint position. The registered gas starts at rest. Accumulated budgets can differ from the '
        'rounding of the individual accepted updates.',
        '',
        '| At first accepted exit of | Row | t | Measured outward v | Gas Δv | Wall Δv | '
        'Measured displacement | Gas displacement | Wall displacement |',
        '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for uid, first in onset.items():
        sign = histories[uid][0]['normal_y']
        peers = [peer for peer in UIDS if peer != uid and histories[peer][0]['normal_y'] == sign]
        tracked = trajectories[uid][first]
        for label, ensemble in ((str(uid), [tracked]), ('inward peers, component medians',
                                [trajectories[peer][first] for peer in peers])):
            cells = [uid, label, tracked['row']['t']]
            cells.extend(median(row[name] for row in ensemble) for name in ('v', 'gv', 'wv', 'y', 'gy', 'wy'))
            lines.append('| ' + ' | '.join(fmt(cell) for cell in cells) + ' |')
    max_v = max(abs(row['v_error']) for trajectory in trajectories.values() for row in trajectory)
    max_y = max(abs(row['y_error']) for trajectory in trajectories.values() for row in trajectory)
    lines += ['', f'Maximum accumulated residual over the eight UIDs was {max_v:.3g} in normal velocity '
                   f'and {max_y:.3g} in normal displacement.', '',
              '[Raw stage states](sidewall-stages.csv) · [Step closure](sidewall-closure.csv)', '']
    path = folder / 'sidewall-impulse.md'
    path.write_text('\n'.join(lines))
    return path


def fmt(value):
    if value is None:
        return '—'
    return format(value, '.6g') if isinstance(value, (int, float)) else value


def check_matched_volume_inputs(baseline, changed):
    """Admit two runs with the same registered case, settings and archived initial gas."""
    before, after = (json.loads((run / 'resolved.json').read_text()) for run in (baseline, changed))
    for item in ('case', 'integrator', 'solverConfig', 'surfaceDetection'):
        if before[item] != after[item]:
            raise ValueError(f'Matched-volume inputs differ in {item}')
    for section, exclusions in (('spec', {'exportRoot', 'tLimit', 'nSteps'}), ('simulationConfig', {'dt'})):
        a, b = before[section], after[section]
        differences = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)} - exclusions
        if differences:
            raise ValueError(f'Matched-volume inputs differ in {section}: {", ".join(sorted(differences))}')
    for package in ('warpSPHCore', 'warpSPHIntegrators'):
        if before['versions'][package] != after['versions'][package]:
            raise ValueError(f'Matched-volume inputs differ in {package} provenance')
    if before['execution']['selected'] != after['execution']['selected']:
        raise ValueError('Matched-volume runs used different execution routes')
    base_path, = baseline.glob('*/trajectory.h5')
    new_path, = changed.glob('*/trajectory.h5')
    with h5py.File(base_path) as a, h5py.File(new_path) as b:
        fields = {key for key in a if key.startswith('combined')}
        if fields != {key for key in b if key.startswith('combined')} or not {
            'combinedPositions', 'combinedVelocities', 'combinedMasses', 'combinedDensities',
            'combinedSupports', 'combinedUIDs', 'combinedKinds',
        } <= fields:
            raise ValueError('Matched-volume archives have different initial fields')
        for key in fields:
            if a[key].dtype != b[key].dtype or not np.array_equal(a[key][:], b[key][:]):
                raise ValueError(f'Matched-volume archives differ in initial {key}')
        gas_count = int(np.count_nonzero(a['combinedKinds'][:] == 0))
    return before, after, gas_count


def bracket(trace, anchor, sample):
    """Return the observations bounding the anchor or a single exact hit."""
    at_or_before = [step for step in trace if step[sample]['t'] <= anchor]
    at_or_after = [step for step in trace if step[sample]['t'] >= anchor]
    if not at_or_before or not at_or_after:
        raise ValueError(f'The {sample} observations do not bracket t={anchor:.9g}')
    left, right = at_or_before[-1], at_or_after[0]
    return (left,) if left is right else (left, right)


def plot_matched_volume(output, runs, dx, anchor, horizon):
    uid = CROSSING_UIDS[0]
    fig, axes = plt.subplots(4, 2, figsize=(10.4, 8.8), sharex=True, sharey='row', layout='constrained')
    main, inward, wall = '#17283a', '#007b83', '#b54619'
    plot_limit = min(2 * anchor, horizon)
    for col, (label, histories, traces, _) in enumerate(runs):
        initial = histories[uid][0]
        sign = initial['normal_y']
        peers = [p for p in UIDS if p != uid and histories[p][0]['normal_y'] == sign]
        gap_ax, speed_ax, pressure_ax, impulse_ax = axes[:, col]
        gap_ax.set_title(label, weight='bold', loc='left')
        trace = traces[uid]
        last = min((i for i, item in enumerate(trace) if item['row']['t'] >= plot_limit), default=len(trace)-1)
        time = [0., *(step['row']['t'] for step in trace[:last+1])]
        midpoint_time = [step['mid']['t'] for step in trace[:last+1]]
        for ax in axes[:, col]:
            ax.axvline(anchor, color='0.45', ls='--', lw=1.)
            ax.grid(axis='y', alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
        for ax in (gap_ax, speed_ax, impulse_ax):
            ax.axhline(0, color='0.75', lw=.7)
        for ax, name, convert, source in (
            (gap_ax, 'gap', 1/dx, 'row'), (speed_ax, 'vy', sign, 'row'), (pressure_ax, 'p', 1., 'mid'),
        ):
            values = [trace[i][source][name] * convert for i in range(last+1)]
            controls = [median(traces[p][i][source][name] * convert for p in peers) for i in range(last+1)]
            if source == 'row':
                values.insert(0, initial[name] * convert)
                controls.insert(0, median(histories[p][0][name] * convert for p in peers))
            clock = time if source == 'row' else midpoint_time
            ax.plot(clock, values, 'o-', color=main, ms=3.2, lw=1.35, label=f'Particle {uid}')
            ax.plot(clock, controls, '.:', color=inward, ms=4, lw=1.35, label='Three inward peers, median')
        for field, color, description in (('gv', main, 'Gas'), ('wv', wall, 'Wall')):
            impulse_ax.plot(time, [0., *(step[field] for step in trace[:last+1])],
                            'o-', color=color, ms=3.2, lw=1.35, label=description)
            impulse_ax.plot(time, [0., *(median(traces[p][i][field] for p in peers) for i in range(last+1))],
                            '.:', color=color, alpha=.65, ms=4, lw=1.35)
        impulse_ax.set_xlabel('Time')
    for ax, label in zip(axes[:, 0],
                         ('Signed clearance / Δx', 'Outward velocity', 'Midpoint pressure', 'Specific impulse'),
                         strict=True):
        ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8, frameon=False, loc='best')
    axes[3, 0].legend(fontsize=8, frameon=False, loc='best')
    axes[-1, 0].set_xlim(0., plot_limit)
    fig.suptitle('CRKSPH wedge at the lower wall', weight='bold')
    fig.savefig(output, dpi=160)
    plt.close(fig)


def write_matched_volume_report(changed, baseline):
    reference, experiment, count = check_matched_volume_inputs(baseline, changed)
    dx = geometry(reference['spec'])[1]
    dtype = np.dtype(reference['spec']['precision'])
    runs = []
    for label, folder in (('Baseline', baseline), ('Matched volume', changed)):
        histories, _, accepted = audit_history(folder)
        traces = {uid: integrate(history) for uid, history in histories.items()}
        check_saved_reconstruction(histories, traces, dtype)
        if any([step['row']['t'] for step in trace] != [row['t'] for row in accepted[1:]]
               for trace in traces.values()):
            raise ValueError(f'{folder} has inconsistent tracked observation times')
        runs.append((label, histories, traces, accepted))
    horizon = min(accepted[-1]['t'] for _, _, _, accepted in runs)
    baseline_trace = runs[0][2]
    anchors = {uid: next((step['row']['t'] for step in baseline_trace[uid] if step['row']['gap'] < 0), None)
               for uid in CROSSING_UIDS}
    if any(anchor is None for anchor in anchors.values()):
        raise ValueError('The baseline needs an accepted exit for each tracked crossing UID')
    for uid in UIDS:
        if runs[0][1][uid][0] != runs[1][1][uid][0]:
            raise ValueError(f'Matched-volume runs differ in initial probe state for UID {uid}')

    def manifested_version(config):
        info = config['versions']['warpSPH']
        return info.get('commit', info.get('version', 'unrecorded')) + (' (dirty)' if info.get('dirty') else '')

    lines = [
        '# Matched-volume reflected wedge comparison',
        '',
        f'Both runs use the same registered case and solver settings. All archived initial particle fields '
        f'match exactly across {count:,} gas centres. The manifests record warpSPH '
        f'`{manifested_version(reference)}` for the baseline and `{manifested_version(experiment)}` '
        f'for the matched-volume run. Both sets of exported stage and step updates pass scalar reconstruction.',
        '',
        f'Clearance is positive in gas and expressed in initial spacings. Positive normal velocity and '
        f'specific impulse point toward the matched wall. Common observation window ends at t={horizon:.9f}. '
        'A dash means no negative gap was observed in that window.',
        '',
        '| Run | First accepted box exit t, any UID | Peak outside box | '
        'UID | First attempted midpoint outside t | First accepted exit t | Min accepted gap / Δx | '
        'Min attempted midpoint gap / Δx |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, histories, traces, accepted in runs:
        within = [row for row in accepted if row['t'] <= horizon]
        first_any = next((row['t'] for row in within if row['outsideBox'] > 0), None)
        for uid in CROSSING_UIDS:
            endpoints = [histories[uid][0], *(step['row'] for step in traces[uid] if step['row']['t'] <= horizon)]
            trials = [row for row in histories[uid] if row['sample'] in ('midpoint', 'retry_midpoint')
                      and row['t'] <= horizon]
            first_trial = min((row for row in trials if row['gap'] < 0), key=lambda row: row['t'], default=None)
            trial_time = None
            if first_trial is not None:
                trial_time = fmt(first_trial['t'])
                if first_trial['sample'] == 'retry_midpoint':
                    trial_time += ' (discarded attempt)'
            values = (label, first_any, int(max(row['outsideBox'] for row in within)), uid, trial_time,
                      next((row['t'] for row in endpoints if row['gap'] < 0), None),
                      min(row['gap'] for row in endpoints) / dx, min(row['gap'] for row in trials) / dx)
            lines.append('| ' + ' | '.join(fmt(value) for value in values) + ' |')
    lines += [
        '',
        '## Initial production forces',
        '',
        '| Run | UID | Stage pressure | Gas acceleration | Wall acceleration | Net acceleration |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, _, traces, _ in runs:
        for uid in CROSSING_UIDS:
            row = traces[uid][0]['base']
            sign = row['normal_y']
            values = (label, uid, row['p'], sign * row['gas_ay'], sign * row['wall_ay'], sign * row['ay'])
            lines.append('| ' + ' | '.join(fmt(value) for value in values) + ' |')
    lines += [
        '',
        '## Around the baseline first accepted exit',
        '',
        'Every row is an observation on its own clock. The two nearest observations that bracket the '
        'baseline exit are shown separately when their times differ. Accepted rows give endpoint EOS pressure '
        'and accumulated specific impulses. Midpoint rows give pressure and accelerations used by the solver. '
        'Inward peers in the plot are the same three initial same-line gas rows in each run.',
        '',
        '| Run | UID | Baseline exit t | Accepted t | Offset from exit | Gap / Δx | Outward velocity | '
        'EOS pressure | Gas specific impulse | Wall specific impulse |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, _, traces, _ in runs:
        for uid, anchor in anchors.items():
            for step in bracket(traces[uid], anchor, 'row'):
                row = step['row']
                values = (label, uid, f'{anchor:.9f}', f'{row["t"]:.9f}', row['t'] - anchor, row['gap'] / dx,
                          step['v'], row['p_eos'], step['gv'], step['wv'])
                lines.append('| ' + ' | '.join(fmt(value) for value in values) + ' |')
    lines += [
        '',
        '| Run | UID | Midpoint t | Offset from exit | Gap / Δx | Pressure | Outward velocity | '
        'Gas acceleration | Wall acceleration |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, _, traces, _ in runs:
        for uid, anchor in anchors.items():
            for step in bracket(traces[uid], anchor, 'mid'):
                row = step['mid']
                sign = row['normal_y']
                values = (label, uid, f'{row["t"]:.9f}', row['t'] - anchor, row['gap'] / dx, row['p'],
                          sign * row['vy'], sign * row['gas_ay'], sign * row['wall_ay'])
                lines.append('| ' + ' | '.join(fmt(value) for value in values) + ' |')
    lines += [
        '',
        '[Wedge histories](matched-volume.png) · [Changed-volume stages](sidewall-stages.csv)',
        '',
        'Markers show observed times and lines connect observations within each run. The vertical guide '
        'marks the baseline exit. Dotted curves give '
        'the medians of the three inward peers, including for each contribution to impulse.',
        '',
    ]
    plot_matched_volume(changed / 'matched-volume.png', runs, dx, anchors[CROSSING_UIDS[0]], horizon)
    output = changed / 'matched-volume.md'
    output.write_text('\n'.join(lines))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--reference', type=Path, help='Original trajectory for an identical-run audit')
    source.add_argument('--baseline', type=Path, help='Baseline probe run for a matched-volume comparison')
    args = parser.parse_args()
    if args.baseline is not None:
        print(write_matched_volume_report(args.run, args.baseline))
    else:
        print(write_report(args.run, args.reference))
