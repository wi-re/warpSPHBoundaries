"""Summarize the reflected Sod wall forces recorded at actual CRKSPH stages."""

import argparse
from collections import Counter
import csv
import json
from os.path import relpath
from pathlib import Path
from statistics import median

import h5py
import numpy as np

from probe_crk_sidewalls import CROSSING_UIDS, UIDS
from report_crk_sod_failure import frames
from report_crk_sod_cylinder import geometry, plt
from report_reflected_sod_cylinder import load_accepted


def audit_history(folder, prefix='sidewall'):
    with (folder / f'{prefix}-stages.csv').open(newline='') as stream:
        samples = [
            dict(sample=row['sample'], **{name: float(value) for name, value in row.items()
                                        if name != 'sample' and value != ''})
            for row in csv.DictReader(stream)
        ]
    with (folder / f'{prefix}-closure.csv').open(newline='') as stream:
        closure = [{name: float(value) for name, value in row.items()} for row in csv.DictReader(stream)]
    accepted = load_accepted(folder / 'accepted.csv')
    if [row['t'] for row in closure] != [row['t'] for row in accepted[1:]]:
        raise ValueError('Instrumented closure times differ from accepted.csv')
    by_uid = {uid: [] for uid in UIDS} if prefix == 'sidewall' else {}
    for sample in samples:
        uid = int(sample['uid'])
        if prefix == 'obstacle':
            by_uid.setdefault(uid, [])
        by_uid[uid].append(sample)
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
        ids = {uid: int(np.flatnonzero(uids == uid).item()) for uid in by_uid}
        for t, key in frames(archive):
            if t not in run_times[next(iter(by_uid))]:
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


def accepted_stages(history):
    open_stages = {}
    steps = []
    for row in history[1:]:
        if row['sample'] in ('base', 'midpoint'):
            open_stages[row['sample']] = row
        if row['sample'] != 'accepted':
            continue
        if set(open_stages) != {'base', 'midpoint'} or any(
            item['end_t'] != row['t'] or item['attempt'] != row['attempt'] for item in open_stages.values()
        ):
            raise ValueError('An accepted update is missing its production stages')
        steps.append(dict(row=row, base=open_stages.pop('base'), mid=open_stages.pop('midpoint')))
    if not steps or open_stages:
        raise ValueError('Expected complete accepted midpoint observations')
    return steps


def integrate(history):
    first = history[0]
    if first['sample'] != 'initial' or first['t'] != 0 or first['gap'] <= 0:
        raise ValueError('The tracked row must start on the gas side')
    # Contributions to outward velocity and displacement from each sampled
    # force. The midpoint velocity carries prior impulses plus half a base kick.
    gv = wv = gy = wy = 0.
    trajectory = accepted_stages(history)
    sign = first['normal_y']
    v0 = sign * first['vy']
    for step in trajectory:
        row, base, mid = (step[key] for key in ('row', 'base', 'mid'))
        dt = row['dt']
        gy += dt * gv + sign * .5 * dt**2 * base['gas_ay']
        wy += dt * wv + sign * .5 * dt**2 * base['wall_ay']
        gv += sign * dt * mid['gas_ay']
        wv += sign * dt * mid['wall_ay']
        actual_v = sign * row['vy']
        actual_y = first['gap'] - row['gap']
        step.update(gv=gv, wv=wv, gy=gy, wy=wy, v=actual_v, y=actual_y,
                    v_error=actual_v - (v0 + gv + wv), y_error=actual_y - (v0 * row['t'] + gy + wy))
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


def obstacle_projection(rows, spec):
    import torch
    from warpSPH.geometry import getSDF

    from report_sod_cylinder_impact import polygon_outline

    points = torch.tensor([[row['x'], row['y']] for row in rows], dtype=torch.float64, device='cpu')
    vertices = torch.as_tensor(polygon_outline(spec), device='cpu')
    ends = vertices.roll(-1, dims=0)
    segment = getSDF('segment')['function']
    nearest = torch.stack([segment(points, a, b) for a, b in zip(vertices, ends)], dim=1).argmin(dim=1)
    edges = (ends - vertices).numpy()
    inward = np.stack((-edges[:, 1], edges[:, 0]), axis=1) / np.linalg.norm(edges, axis=1)[:, None]
    length = spec['L']
    for row, face in zip(rows, nearest.tolist(), strict=True):
        normal = inward[face]
        velocity = float(normal @ (row['vx'], row['vy']))
        ratio = gas = wall = density_net = None
        if 'query_area' in row:
            ratio = row['query_area'] * row['rho'] / row['mass']
            gas = row['mass'] * float(normal @ (row['gas_ax'], row['gas_ay']))
            wall = row['mass'] * float(normal @ (row['wall_ax'], row['wall_ay']))
            density_net = gas + wall / ratio
            x, y = row['x'], row['y']
            if min(x, length - x, .25 * length - abs(y)) <= row['H']:
                raise ValueError('The selected wall force can include the channel wall')
        yield face, velocity, ratio, gas, wall, None if gas is None else gas + wall, density_net


def integrated_errors(initial, trace):
    dt = np.array([step['row']['dt'] for step in trace])
    kicks = np.array([[[step['mid'][f'{force}_a{axis}'] for axis in 'xy']
                       for force in ('gas', 'wall')] for step in trace])
    base = np.array([[[step['base'][f'{force}_a{axis}'] for axis in 'xy']
                      for force in ('gas', 'wall')] for step in trace])
    velocity_change = np.cumsum(dt[:, None, None] * kicks, axis=0)
    change_at_base = np.concatenate([np.zeros_like(velocity_change[:1]), velocity_change[:-1]])
    drift = dt[:, None, None] * (change_at_base + .5 * dt[:, None, None] * base)
    v0 = np.array([initial['vx'], initial['vy']])
    x0 = np.array([initial['x'], initial['y']])
    velocity = v0 + velocity_change.sum(axis=1)
    position = x0 + np.cumsum(dt)[:, None] * v0 + np.cumsum(drift, axis=0).sum(axis=1)
    observed_v = np.array([[step['row'][key] for key in ('vx', 'vy')] for step in trace])
    observed_x = np.array([[step['row'][key] for key in ('x', 'y')] for step in trace])
    return np.abs(velocity - observed_v).max(), np.abs(position - observed_x).max()


def write_obstacle_report(folder, reference, output):
    import torch
    from warpSPHBootstrap import bootstrap

    from report_reflected_sod_cylinder import MATCH, cylinder_input
    from report_sod_obstacle_history import read_run

    config, _ = cylinder_input(folder, include_polygons=True)
    original, _ = cylinder_input(reference, include_polygons=True)
    spec = config['spec']
    if (spec['scheme'] != 'CRKSPH' or spec['params']['wallRepresentation'] != 'reflected'
            or spec['params']['obstacleShape'] != 'polygon' or spec['particleOrder'] != 'input'
            or any(spec[key] != original['spec'][key] for key in MATCH)
            or config['solverConfig'] != original['solverConfig']):
        raise ValueError('Expected matched reflected Sod CRKSPH polygon inputs in input UID order')
    bootstrap(precision=spec['precision'], initWarp=False, setArchList=False)
    torch.set_num_threads(1)
    dx = geometry(spec)[1]
    histories, closure, accepted = audit_history(folder, 'obstacle')
    steps = {uid: accepted_stages(history) for uid, history in histories.items()}
    check_saved_reconstruction(histories, steps, np.dtype(spec['precision']))
    same, shared, frames_matched, field_error = compare_reference(reference, accepted, histories)
    times = [row['t'] for row in accepted[1:]]
    if any([step['row']['t'] for step in trace] != times for trace in steps.values()):
        raise ValueError('A witness is missing accepted-clock samples')
    err_v, err_x = np.max([integrated_errors(histories[uid][0], trace) for uid, trace in steps.items()], axis=0)
    endpoints = [step['row'] for trace in steps.values() for step in trace if step['row']['gap'] < 0]
    trials = [row for history in histories.values() for row in history
              if row['sample'].endswith('midpoint') and row['gap'] < 0]
    counts = Counter(row['t'] for row in endpoints)
    mismatches = [row for row in accepted if counts[row['t']] != row['inObstacle']]
    minima = {time: min(row['gap'] for row in endpoints if row['t'] == time) for time in counts}
    minimum_matches = sum(minima.get(row['t']) == row['minObstacleGap'] for row in accepted if row['inObstacle'])
    positive_clocks = sum(row['inObstacle'] > 0 for row in accepted)
    uid_counts = Counter(row['uid'] for row in endpoints)
    isolated = [row for row in endpoints if uid_counts[row['uid']] == 1]
    field_diffs = ', '.join(f'{name} {value:.2g}' for name, value in field_error.items())
    lines = [
        '# Reflected CRKSPH polygon crossings', '',
        f'{same}/{shared} shared accepted diagnostic rows matched the original, including startup. '
        f'Across {frames_matched} saved reference clocks the maximum stage-export endpoint field differences '
        f'were {field_diffs}. The exported acceleration split and accepted midpoint reconstruction '
        f'reproduced the recorded {spec["precision"]} values exactly over {len(closure)} steps. '
        f'Integrating the gas and wall terms separately from startup in both Cartesian directions gave '
        f'maximum component residuals of {err_v:.3g} in speed and {err_x:.3g} in position.', '',
        f'{len(histories)} witnesses covered {len(accepted) - len(mismatches)}/{len(accepted)} accepted counts '
        f'and matched the minimum gap on {minimum_matches}/{positive_clocks} penetrating accepted clocks. '
        f'The global peak accepted count was {max(row["inObstacle"] for row in accepted):g}. '
        f'The trace observed {int(sum(row["attempts"] - 1 for row in closure))} discarded attempts.', '',
    ]
    if mismatches:
        _, _, saved, _, uids, gaps, _ = read_run(reference)
        saved_times = np.array([row['time'] for row in saved])
        for row in mismatches:
            t = row['t']
            j = int(np.searchsorted(saved_times, t))
            a, b = max(j - 1, 0), min(j, len(saved) - 1)
            outside_roster = np.flatnonzero(~np.isin(uids, list(histories)))
            bracketing = gaps[[a, b]][:, outside_roster].min(axis=0)
            candidates = uids[outside_roster[np.argsort(bracketing)[:7]]]
            lines.append(f'At t={t:.9f} the roster found {counts[t]} of {row["inObstacle"]:g} penetrating gas rows. '
                         f'Closest untracked UIDs at saved t={saved_times[a]:.9f} and t={saved_times[b]:.9f} '
                         f'were {", ".join(map(str, candidates))}. The missing row at the intervening clock is unresolved.')
        lines.append('')
    for row in isolated:
        lines.append(f'UID {int(row["uid"])} was negative at just one accepted clock, '
                     f't={row["t"]:.9f}, with gap {row["gap"] / dx:.6g} Δx.')
    if isolated:
        lines.append('')
    lines += [
        'The first negative observations and deepest penetrations below are discrete. Midpoint extrema '
        'cover the traced witnesses. Face numbers are zero-based vertex indices for the nearest finite '
        'segment in the configured CCW outline. Positive velocity and force point into that face. The '
        'gas column includes pressure and viscosity. Wall forces sum the contributing obstacle edges. '
        'Every displayed RHS row has its support clear of the outer channel walls.', '',
        'The frozen density-area net is $F_g+F_w/(V\\rho/m)$, which replaces the wall multiplier '
        '$V$ with $m/\\rho$ at the recorded stage while holding pressure, approach, support, gas force '
        'and geometry fixed. Accepted endpoint pressure comes from the EOS. Stage pressure is the value '
        'used by the RHS.', '',
    ]
    deepest = min(endpoints, key=lambda row: row['gap'])
    events = [
        ('First accepted', min(endpoints, key=lambda row: row['t'])),
        ('First midpoint', min(trials, key=lambda row: row['t'])),
        ('Deepest accepted', deepest),
        ('Deepest midpoint', min(trials, key=lambda row: row['gap'])),
    ]
    groups = {}
    for label, row in events:
        groups.setdefault((int(row['uid']), row['end_t'], row['attempt']), []).append(label)
    for (uid, endpoint, attempt), labels in groups.items():
        rows = [row for row in histories[uid] if row.get('end_t') == endpoint and row['attempt'] == attempt]
        heading = ' and '.join([labels[0], *(label.lower() for label in labels[1:])])
        lines.extend([
            f'## {heading} · UID {uid}', '',
            '| Sample | t | Gap / Δx | Face | Inward velocity | Pressure | Vρ/m | Gas force | Wall force | Net force | Frozen density-area net |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for row, projection in zip(rows, obstacle_projection(rows, spec), strict=True):
            face, velocity, *forces = projection
            cells = (row['sample'], f'{row["t"]:.9f}', row['gap'] / dx, face, velocity,
                     row.get('p', row['p_eos']), *forces)
            lines.append('| ' + ' | '.join(fmt(value) for value in cells) + ' |')
        lines.append('')
    uid = int(deepest['uid'])
    after = [row for row in histories[uid] if row['t'] > deepest['t']]
    midpoint = next((row for row in after if row['sample'].endswith('midpoint')), None)
    clear = next((row for row in after if row['sample'] == 'accepted' and row['gap'] >= 0), None)
    recovery = [(label, row) for label, row in (('Deepest accepted', deepest),
                ('Next midpoint', midpoint), ('First clear accepted', clear)) if row is not None]
    if midpoint is not None or clear is not None:
        normal_motion = list(obstacle_projection([row for _, row in recovery], spec))
        lines.extend([
            f'## Return to the gas side · UID {uid}', '',
            '| Observation | t | Gap / Δx | Face | vx | vy | Inward velocity |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])
        for (label, row), (face, velocity, *_) in zip(recovery, normal_motion, strict=True):
            cells = (label, f'{row["t"]:.9f}', row['gap'] / dx, face, row['vx'], row['vy'], velocity)
            lines.append('| ' + ' | '.join(fmt(value) for value in cells) + ' |')
        lines.append('')
        start_face, next_face = normal_motion[0][0], normal_motion[1][0]
        if start_face != next_face and all(min(row['vx'], row['vy']) > 0 for _, row in recovery):
            lines.extend([f'The nearest face changes from {start_face} to {next_face}. Both Cartesian '
                          'velocity components remain positive through these observations.', ''])
    lines.append(f'[Recorded stages]({relpath(folder / "obstacle-stages.csv", output.parent)}) · '
                 f'[Original accepted records]({relpath(reference / "accepted.csv", output.parent)})')
    output.write_text('\n'.join(lines) + '\n')
    return output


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


def plot_obstacle_passage(changed, baseline):
    """Follow the same centre on both accepted clocks at the deepest penetration."""
    from report_sod_cylinder_impact import polygon_outline

    _, config, _ = check_matched_volume_inputs(baseline, changed)
    spec = config['spec']
    dx = geometry(spec)[1]
    histories = []
    for folder in (baseline, changed):
        records, _, accepted = audit_history(folder, 'obstacle')
        steps = {uid: accepted_stages(rows) for uid, rows in records.items()}
        check_saved_reconstruction(records, steps, np.dtype(spec['precision']))
        if any([s['row']['t'] for s in trace] != [r['t'] for r in accepted[1:]] for trace in steps.values()):
            raise ValueError('Missing accepted observations in the obstacle trace')
        histories.append({uid: [s['row'] for s in trace] for uid, trace in steps.items()})
    deepest = min((r for rows in histories[1].values() for r in rows), key=lambda r: r['gap'])
    uid = int(deepest['uid'])
    if deepest['gap'] >= 0 or uid not in histories[0]:
        raise ValueError('Need a penetrating centre traced in both runs')
    outline = polygon_outline(spec)
    centre = np.array([deepest['x'], deepest['y']])
    polygon = (outline - centre) / dx
    fig = plt.figure(figsize=(11, 5.6), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=(1.1, 1))
    path = fig.add_subplot(grid[:, 0])
    gap = fig.add_subplot(grid[0, 1])
    pressure = fig.add_subplot(grid[1, 1], sharex=gap)
    path.fill(*polygon.T, color='#e1e6eb', ec='#526170', lw=1.7, label='Solid obstacle')
    path.set(xlim=(-.64, .64), ylim=(-.64, .64), aspect='equal',
             xlabel='Horizontal distance / Δx', ylabel='Vertical distance / Δx')
    path.set_title('Path relative to the deepest point', loc='left', weight='bold')
    gap.set_title('Signed gap / Δx', loc='left', weight='bold')
    pressure.set_title('Gas pressure', loc='left', weight='bold')
    pressure.set_xlabel('Time')
    for ax in (gap, pressure):
        ax.grid(axis='y', alpha=.2)
        ax.axvline(deepest['t'], ls=':', color='#657584')
        ax.spines[['top', 'right']].set_visible(False)
    gap.axhline(0., color='#526170')
    gap.tick_params(labelbottom=False)
    for history, label, colour in zip(histories, ('Density area', 'Fitted area'), ('#007b83', '#b54619')):
        rows = [r for r in history[uid] if abs(r['t'] - deepest['t']) <= .014]
        t, x, y, g, p = np.array([[r[k] for k in ('t', 'x', 'y', 'gap', 'p_eos')] for r in rows]).T
        style = dict(color=colour, lw=2, marker='o', ms=4)
        path.plot((x - centre[0])/dx, (y - centre[1])/dx, label=label, **style)
        gap.plot(t, g/dx, **style)
        pressure.plot(t, p, **style)
    path.plot(0, 0, 'o', color='#b54619', mec='white', ms=10)
    path.legend(frameon=False, loc='upper left')
    gap.set_ylim(gap.get_ylim())
    gap.axhspan(gap.get_ylim()[0], 0., color='#e1e6eb', zorder=-1)
    fig.suptitle(f'CRKSPH   /   Gas particle {uid} at the polygon wall', weight='bold', fontsize=16)
    output = changed / 'obstacle-passage.png'
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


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
    parser.add_argument('--output', type=Path, help='Markdown path for a polygon obstacle report')
    args = parser.parse_args()
    if args.baseline is not None and (args.run / 'obstacle-stages.csv').is_file():
        print(plot_obstacle_passage(args.run, args.baseline))
    elif args.baseline is not None:
        print(write_matched_volume_report(args.run, args.baseline))
    elif (args.run / 'obstacle-stages.csv').is_file():
        print(write_obstacle_report(args.run, args.reference, args.output or args.run.parent / 'forces.md'))
    else:
        print(write_report(args.run, args.reference))
