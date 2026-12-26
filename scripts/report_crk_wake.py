"""Check a completed probe_crk_wake run against the original dense export.

    python scripts/report_crk_wake.py RUN REFERENCE > RUN/wake.json

The reference is the same registered FP32 experiment without work tracing.
It checks repeatability only. Signed terms below describe one trajectory.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import struct

import h5py

from report_crk_live import measure


def records(path):
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            result = {k: float(v) for k, v in row.items() if v != ''}
            if not all(map(math.isfinite, result.values())):
                raise ValueError(f'Nonfinite record in {path}')
            yield result


def compare(run, reference):
    files = []
    for folder in (run, reference):
        path, = folder.glob('*/trajectory.h5')
        files.append(path)
    if files[0].samefile(files[1]):
        raise ValueError('Provide a separate uninstrumented reference')
    with h5py.File(files[0]) as a, h5py.File(files[1]) as b:
        if any('frameUIDs' in f for f in (a, b)):
            raise ValueError('This audit requires the fixed UID ordering of the registered bow shock')
        for field in ('combinedUIDs', 'combinedPositions', 'combinedVelocities', 'combinedMasses'):
            if a[field][:].tobytes() != b[field][:].tobytes():
                raise ValueError(f'Initial {field} differs')
        keys = set(a['times'])
        if not keys or keys != set(b['times']):
            raise ValueError('The two runs must export the same frames')
        for k in sorted(keys):
            for field in ('times', 'positions', 'velocities', 'densities', 'internalEnergies', 'supports'):
                x, y = a[field][k], b[field][k]
                if x.shape != y.shape or x.dtype != y.dtype or x[:].tobytes() != y[:].tobytes():
                    raise ValueError(f'{field} differs at {k}')
            for field in ('rigidBody_01_centerOfMass', 'rigidBody_01_linearVelocity'):
                if not (a['rigidBodyTrajectories'][k].attrs[field] ==
                        b['rigidBodyTrajectories'][k].attrs[field]).all():
                    raise ValueError(f'Disc {field} differs at {k}')
    times = []
    for row, ref in zip(records(run / 'contact.csv'), records(reference / 'contact.csv'), strict=True):
        for key in 't gap n uid energy px py minU maxRho'.split():
            if row[key] != ref[key]:
                raise ValueError(f'{key} differs at {row["t"]}')
        times.append(row['t'])
    if times[0] != 0 or times[-1] < 0.6:
        raise ValueError('Incomplete disc traverse')
    return len(keys), times


def integrate(rows):
    def total(key):
        return math.fsum(v['dt'] * v[key] for v in rows)

    first, last = rows[0], rows[-1]
    du = last['u'] - first['u0']
    channels = {k: total(k) for k in ('pressure', 'viscosity', 'wall', 'equalP', 'equalV', 'power')}
    return dict(steps=len(rows), end=last['t'], delta_u=du, **channels,
                residual=du - total('pressure') - total('viscosity') - total('wall'),
                wall_correction=total('wall') - total('trialWall'),
                partition=total('gas') - total('equalP') - total('equalV'),
                compression_rate_integral=math.fsum(-r['dt'] * r['stageP'] * r['div'] / r['stageRho']
                                                    for r in rows))


def midpoints(run, times, uids, series, exit_index):
    """Reconstruct disc-relative midpoint positions from the preceding accepted export."""
    with h5py.File(next(run.glob('*/trajectory.h5'))) as archive:
        if any(archive['combinedUIDs'][i] != i for i in uids):
            raise ValueError('Unexpected gas order')
        keys = {int(k.split('_')[-1])+1: k for k in archive['positions']}
        for index in range(exit_index + 1, len(times) - 1):
            k = keys[index]  # completed step index, preceding work row index
            if archive['times'][k][0] != times[index]:
                raise ValueError(f'No previous accepted position for step {index + 1}')
            body = archive['rigidBodyTrajectories'][k].attrs
            c, speed = body['rigidBody_01_centerOfMass'], body['rigidBody_01_linearVelocity']
            x, v = archive['positions'][k], archive['velocities'][k]
            for i in uids:
                dt = series[i][index]['dt']
                point = tuple(float(a)-float(b)+0.5*dt*(float(u)-float(w))
                              for a, b, u, w in zip(x[i], c, v[i], speed, strict=True))
                yield (times[index+1], i), point


def gradient_integrals(path, series, start_index):
    """Compare every isolated evaluation to its measured weighted stage."""
    groups = defaultdict(list)
    for sample in records(path):
        groups[int(sample['uid'])].append(sample)
    if groups.keys() != series.keys():
        raise ValueError('Expected every tracked UID in the gradient replay')
    summary = {}
    for uid, replay in groups.items():
        live = series[uid][start_index:]
        for a, b in zip(live[1:], replay, strict=True):
            if (a['t'], a['dt'], a['div']) != (b['t'], b['dt'], b['liveDiv']):
                raise ValueError(f'Unmatched midpoint at {a["t"]} for UID {uid}')
        result = {k: -math.fsum(r[k]*r['dt'] for r in replay)
                  for k in ('gasX', 'gasY', 'imageX', 'imageY', 'liveDiv')}
        result['gas'] = result['gasX'] + result['gasY']
        result['image'] = result['imageX'] + result['imageY']
        result['compression_samples'] = sum(r['liveDiv'] < 0 for r in replay)
        result['log_density'] = math.log(live[-1]['rho']/live[0]['rho'])
        result['midpoint_to_midpoint'] = -math.fsum((a['dt'] + b['dt'])*(a['div'] + b['div'])/4
                                                   for a, b in zip(live, live[1:]))
        result['peak_divergence_error'] = max(abs(r['totalX'] + r['totalY'] - r['liveDiv']) for r in replay)
        result['integral_error'] = result['gas'] + result['image'] - result['liveDiv']
        for field in ('velocityError', 'uError', 'rhoError'):
            result[field] = max(r[field] for r in replay)
        summary[uid] = result
    return summary


def force_integrals(path, series, start_index):
    """Fixed-trajectory, fixed-share work. No trial affects a later step."""
    variants = ('live', 'transport', 'gas')
    samples = defaultdict(list)
    with path.open(newline='') as stream:
        for record in csv.DictReader(stream):
            key = int(record.pop('uid')), record.pop('variant')
            row = {k: float(v) for k, v in record.items()}
            if not all(map(math.isfinite, row.values())):
                raise ValueError(f'Non-finite force replay for {key}')
            samples[key].append(row)
    uids = (5822, 7135, 5823, 7447)
    if samples.keys() != {(uid, variant) for uid in uids for variant in variants}:
        raise ValueError('Missing or unexpected force replay group')

    summary = {}
    # Same FP32 replay budget as the work closure. Use peak rates per UID
    # since the signed force and divergence pass through zero.
    tolerance = 64 * 2**-23
    for uid in uids:
        original = series[uid][start_index+1:]
        live = samples[uid, 'live']
        comparison = {}
        for field in ('div', 'pressure', 'viscosity'):
            error = max(abs(a[field] - b[field]) for a, b in zip(original, live, strict=True))
            scale = max(abs(a[field]) for a in original)
            if scale <= 0 or error > tolerance * scale:
                raise ValueError(f'Unmatched {field} for UID {uid}: {error} at scale {scale}')
            comparison[field] = dict(peak_error=error, peak_signal=scale)
        for field in ('velocityError', 'uError', 'rhoError'):
            comparison[field] = max(r[field] for r in live)
        if any(r['traceScale'] <= 0 or r['traceError'] > tolerance*r['traceScale'] for r in live):
            raise ValueError('Inconsistent constant-field responses in the disc scatter')
        comparison['relative_trace_error'] = max(r['traceError']/r['traceScale'] for r in live)
        baseline = math.fsum(r['absolutePairImpulse'] for r in live)
        if not baseline > 0:
            raise ValueError(f'No viscous impulse for UID {uid}')
        summary[uid] = dict(comparison=comparison)
        for variant in variants:
            rows = samples[uid, variant]
            for a, b, c in zip(original, live, rows, strict=True):
                if (a['t'], a['dt']) != (c['t'], c['dt']) or b['pressure'] != c['pressure']:
                    raise ValueError(f'Unmatched force sample at {a["t"]} for UID {uid}')
                if c['active'] != b['active'] + c['activated'] - c['deactivated']:
                    raise ValueError(f'Pair activation mismatch at {a["t"]} for UID {uid}')
            impulse = math.fsum(r['absolutePairImpulse'] for r in rows)
            if impulse <= 0:
                raise ValueError(f'Cannot weight the limiter without impulse for {uid}, {variant}')
            summary[uid][variant] = dict(
                steps=len(rows),
                compression=-math.fsum(r['dt']*r['div'] for r in rows),
                pressure=math.fsum(r['dt']*r['pressure'] for r in rows),
                viscosity=math.fsum(r['dt']*r['viscosity'] for r in rows),
                absolute_work_change=math.fsum(a['dt']*abs(a['viscosity']-b['viscosity'])
                                               for a, b in zip(live, rows, strict=True)),
                impulse=impulse,
                impulse_change=math.fsum(r['absolutePairImpulseChange'] for r in rows)/baseline,
                net_change=math.fsum(r['netImpulseChange'] for r in rows)/baseline,
                phi=math.fsum(r['absolutePairImpulse']*r['forceWeightedPhi'] for r in rows)/impulse,
                abs_phi_change=math.fsum(a['absolutePairImpulse']*b['liveForceWeightedAbsPhiChange']
                                         for a, b in zip(live, rows, strict=True))/baseline,
                **{k: int(sum(r[k] for r in rows)) for k in ('active', 'activated', 'deactivated')})
    return summary


def summarize(run, reference, gradients=None, forces=None):
    frames, times = compare(run, reference)
    cfg = json.loads((run / 'resolved.json').read_text())
    gamma = cfg['solverConfig']['gamma']
    params = cfg['spec']['params']
    c0 = math.sqrt(gamma * params['p0'] / params['rho0'])
    if cfg['case'] != 'bowShock' or params['wallRepresentation'] != 'reflected' or params['mach'] != 3:
        raise ValueError('Expected the reflected Mach 3 disc')
    series = defaultdict(list)
    for row in records(run / 'work.csv'):
        series[int(row['uid'])].append(row)
    wake = (5822, 7135, 5823, 7447)
    if set(series) != {*wake, 10635}:
        raise ValueError('Missing or unexpected tracked particle')
    residuals = defaultdict(float)
    clock = struct.Struct('f')
    for step, (t, check) in enumerate(zip(times[1:], records(run / 'closure.csv'), strict=True)):
        dt = check['dt']
        if (dt <= 0 or check['t'] != t or clock.unpack(clock.pack(times[step] + dt))[0] != t
                or check['update'] != 0):
            raise ValueError(f'Clock or accepted energy mismatch at {t}')
        for key in ('split', 'close'):
            scale = max(check['gas'], check['rate'])
            if scale <= 0 or check[key] > 64 * 2**-23 * scale:
                raise ValueError(f'All-gas {key} exceeds the FP32 rate budget at {t}')
            residuals[key] = max(residuals[key], check[key] / scale)
        for uid, rows in series.items():
            row = rows[step]
            if (len(rows) != len(times) - 1 or row['t'] != t or row['dt'] != dt
                    or (step and row['u0'] != rows[step - 1]['u'])):
                raise ValueError(f'Incomplete work series for {uid} at {t}')
    last_inside = [max(i for i, row in enumerate(series[uid]) if row['gap'] < 0) for uid in wake[:2]]
    exit_index = max(last_inside) + 1
    start = series[wake[0]][exit_index]['t']
    if any(min(row['gap'] for row in series[uid]) < 0 for uid in wake[2:]):
        raise ValueError('The comparison particles also crossed')
    budget = {}
    for uid in wake:
        rows = series[uid]
        base, end = rows[exit_index], rows[-1]
        post = integrate(rows[exit_index + 1:])
        post['log_density'] = math.log(end['rho']/base['rho'])
        post['minus_div_integral'] = math.fsum(-r['div']*r['dt'] for r in rows[exit_index + 1:])
        post['log_entropy_change'] = math.log(end['u']/base['u']) - (gamma-1)*math.log(end['rho']/base['rho'])
        post['isentropic_delta_u'] = base['u'] * ((end['rho']/base['rho'])**(gamma-1) - 1)
        budget[uid] = post
    # Classify the source of work on the recorded trajectory, without
    # feeding a modified fraction or a velocity cut into the simulation.
    by_step = {(row['t'], uid): row for uid in wake for row in series[uid]}
    mid = dict(midpoints(run, times, wake, series, exit_index))
    domain = json.loads(next(run.glob('*/config.json')).read_text())['config']['domain']
    tolerance = 8 * 2**-23 * max(abs(z) for k in ('min', 'max') for z in domain[k])
    radius = params['radius']
    contributions = defaultdict(lambda: [0., 0., 0., 0., 0])
    witnesses = 0
    sources = {uid: defaultdict(float) for uid in wake}
    for pair in records(run / 'sources.csv'):
        t, uid = pair['t'], int(pair['uid'])
        row = by_step[t, uid]
        p, v = (pair['fraction'] * pair[name] for name in ('pressureDot', 'viscosityDot'))
        totals = contributions[t, uid]
        totals[0] += p
        totals[1] += v
        totals[2] += abs(p)
        totals[3] += abs(v)
        totals[4] += 1
        if t <= start:
            continue
        dt = row['dt']
        donor = int(pair['donor'])
        part = sources[uid]
        # The perpendicular projection falls between the endpoints exactly
        # when the two dot products have opposite signs. Use line altitude
        # only then. This is an observation, never a neighbour rejection.
        x, y = mid[t, uid]
        dx, dy = pair['dx'], pair['dy']
        if donor in wake:
            witnesses += 1
            xj, yj = mid[t, donor]
            residuals['midpoint_position'] = max(residuals['midpoint_position'],
                                                  math.hypot(x+dx-xj, y+dy-yj))
        length = math.hypot(dx, dy)
        foot = -(x*dx + y*dy)
        endpoint = min(math.hypot(x, y), math.hypot(x+dx, y+dy)) - radius
        clearance = abs(x*dy-y*dx)/length-radius if 0 < foot < length**2 else endpoint
        if endpoint < -tolerance:
            part['inside_endpoint_abs'] += dt * (abs(p)+abs(v))
        elif clearance < -tolerance and endpoint > tolerance:
            part['chord_pressure'] += dt * p
            part['chord_viscosity'] += dt * v
            part['chord_abs'] += dt * (abs(p)+abs(v))
            if donor in wake:
                part['chord_within_four'] += dt * (p+v)
        elif clearance <= tolerance:
            part['ambiguous_abs'] += dt * (abs(p)+abs(v))
        for term, work in [('p', p), ('v', v)]:
            part[term + '_positive'] += dt * max(0., work)
            part[term + '_negative'] += dt * min(0., work)
            if donor in wake:
                part[term + '_within_four'] += dt * work
            if pair['dy'] * pair['vyHalf'] < 0:
                part[term + '_toward_query_y'] += dt * work
            for cutoff in (0.5, 1., 1.5):
                if abs(pair['vyHalf']) > cutoff * c0:
                    part[f'{term}_transverse_above_{cutoff:g}'] += dt * work
        dot = ((pair['vxHalf'] - row['vxHalf']) * pair['dx']
               + (pair['vyHalf'] - row['vyHalf']) * pair['dy'])
        if dot < 0:
            part['v_approaching'] += dt * v
        if (p + v) * pair['estimatedDot'] < 0:
            part['sign_flip_abs'] += dt * abs(p + v)
        part['all_abs'] += dt * abs(p + v)

    for key, row in by_step.items():
        for k, name in enumerate(('pressure', 'viscosity')):
            totals = contributions[key]
            diff = abs(totals[k] - row[name])
            # The device accumulates n weighted vectors sequentially in
            # FP32. Allow accumulation and the two vector dot orderings.
            limit = (totals[4] + 8) * 2**-23 * totals[k+2]
            if diff > limit:
                raise ValueError(f'{name} sources fail row closure at {key}: {diff} > {limit}')
            residuals[name + '_pair_rate'] = max(residuals[name + '_pair_rate'], diff)
            if key[0] > start:
                sources[key[1]][name + '_abs_error'] += row['dt'] * diff
    if not witnesses or residuals['midpoint_position'] > tolerance:
        raise ValueError('Reconstructed midpoint disagrees with measured gas separations')
    result = dict(geometry_tolerance=tolerance, witnesses=witnesses, frames=frames, steps=len(times)-1,
                  start=start, end=times[-1], budget=budget, post_exit_pairs=sources,
                  residuals=residuals, whole_run=measure(run))
    if gradients is not None:
        result['gradient'] = gradient_integrals(gradients, series, exit_index)
    if forces is not None:
        result['forces'] = force_integrals(forces, series, exit_index)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--gradients', type=Path, help='Output of replay_crk_wake_gradient.py')
    parser.add_argument('--forces', type=Path, help='Frozen force replay from replay_crk_wake_gradient.py --forces')
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.reference, args.gradients, args.forces), indent=2, allow_nan=False))
