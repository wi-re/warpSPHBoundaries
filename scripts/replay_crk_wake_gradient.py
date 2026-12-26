"""Replay individual saved Mach 3 steps and measure their velocity gradients.

    python scripts/replay_crk_wake_gradient.py RUN REFERENCE OUTPUT.csv

Use a completed probe_crk_wake.py run and the original dense trajectory
already matched by report_crk_wake.py. No step feeds the next one.
Add --forces for the frozen midpoint sensitivity table instead of gradients.
--stride selects a subset of the post-exit steps for a preliminary check.
"""
import argparse
from copy import copy
import csv
from dataclasses import replace
from pathlib import Path
import sys
import time

from warpSPHBootstrap import bootstrap


def transport_gradient(state, gradient, domain, kernel, volumes, crk, continuation, radius, direct):
    """Change only the donor velocity contribution, using the live image operator.

    In the derivative-first storage of the scheme, summing the two constant
    field responses along their respective components gives -2 sum(J V gradW).
    This recovers the query subtraction in the scatter without a new pair loop.
    See docs/derivations/crk-wake-work.md.
    """
    import torch
    from warpSPH.modules.crk.reflectedScatter import completeVelocityGradient

    replay = replace(continuation, status=torch.zeros_like(continuation.status))
    rebuilt = completeVelocityGradient(direct.clone(), state, domain, kernel, volumes, crk, replay)
    if not torch.equal(rebuilt, gradient):
        raise ValueError('Reapplying the archived midpoint scatter changed the full gradient')
    disc = replace(replay, adjacencies={'discs': continuation.adjacencies['discs']})
    probe = copy(state)
    probe.bodyVelocities = torch.zeros_like(state.bodyVelocities)

    def response(velocity):
        probe.velocities = velocity
        return completeVelocityGradient(torch.zeros_like(gradient), probe, domain, kernel, volumes, crk, disc)

    radial = state.positions - state.bodyPoses[1, :2]
    distance = radial.norm(dim=1, keepdim=True)
    normal = radial / distance
    relative = state.velocities - state.bodyVelocities[1, :2]
    tangential = relative - normal * (normal * relative).sum(1, keepdim=True)
    correction = (-2 * (distance - radius) / distance) * tangential
    weighted = torch.zeros_like(relative)
    crosscheck = torch.zeros_like(relative)
    for axis in range(2):
        unit = torch.zeros_like(relative)
        unit[:, axis] = 1
        weighted -= 0.5 * response(unit)[:, :, axis]
        # Reflecting a reflected constant gives that constant back. The
        # query correction has the opposite sign for these two probes.
        reflected = unit - 2 * normal * normal[:, axis:axis+1]
        crosscheck += 0.5 * response(reflected)[:, :, axis]
    delta = response(correction) + weighted.unsqueeze(2) * correction.unsqueeze(1)
    error = (weighted-crosscheck).abs().amax()
    if disc.status.any() or not torch.isfinite(delta).all() or not torch.isfinite(error):
        raise ValueError('Invalid disc response')
    return gradient + delta, float(error), float(weighted.abs().amax())


def replay(run, reference, output, *, forces=False, stride=1):
    import torch
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.io.importIO import loadTrajectory, loadTrajectoryFrame
    from warpSPH.modules.crk.analytic import completeVelocityGradient
    from warpSPH.rigidBody.build import withRoster
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms

    spec = CaseSpec(scheme='CRKSPH', params=dict(case.params, wallRepresentation='reflected'), **case.defaults)
    ctx = prepareContext(case, spec.merged(device='cuda:0', precision='float32', supportMode='KernelMeanSymmetric'))
    original = case.buildSystem(ctx)
    uids = [5822, 7135, 5823, 7447, 10635]
    work = {}
    with (run / 'work.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            work.setdefault(float(r['t']), {})[int(r['uid'])] = {k: float(v) for k, v in r.items()}
    times = list(work)
    exit_index = max(k for k, t in enumerate(times) if any(work[t][i]['gap'] < 0 for i in uids[:2])) + 1
    if times[-1] < 0.6 or exit_index >= len(times) - 1:
        raise ValueError('Expected a completed trajectory with a post-exit interval')
    if stride < 1:
        raise ValueError('Stride must be positive')
    data = []
    pending = {}
    if forces:
        from crk_wake_forces import measure
        from warpSPH.modules.compSPH.pairWork import energyIncrement
        from warpSPH.modules.crk.work import accumulateCRKWork

    def observe(code, offset, *result):
        # The second call brackets the reflected scatter at the midpoint.
        local = sys._getframe(1).f_locals
        if code is completeVelocityGradient.__code__:
            gradient = local['gradient']
            data.append(gradient[uids].clone())
            if forces and len(data) == 3:
                pending['direct'] = gradient.clone()
            if forces and len(data) == 4:
                # The integrator can place the element groups again at the
                # accepted pose. Use the midpoint geometry while it is live.
                pending['transport'] = transport_gradient(
                    local['state'], gradient, local['domain'], local['kernel'], local['volumes'],
                    local['crk'], local['continuation'], ctx.param('radius'), pending['direct'])
        elif code is accumulateCRKWork.__code__:
            if local['index'] == 1:
                pending['stage'] = (copy(local['state']), copy(local['stage']), local['adjacency'],
                                    local['config'], local['scheme'], local['update'].dvdt)
        else:
            if result[0][1] is not None or local['pairWork'].weights != (0.0, 1.0):
                raise ValueError('Expected an accepted midpoint without retry')
            pending['half'] = local['halfStepVelocity']

    monitor = sys.monitoring
    monitor.use_tool_id(4, 'CRK gradient observation')
    for event in (monitor.events.PY_START, monitor.events.PY_RETURN):
        monitor.register_callback(4, event, observe)
    monitor.set_local_events(4, completeVelocityGradient.__code__, monitor.events.PY_START | monitor.events.PY_RETURN)
    if forces:
        for fn in (accumulateCRKWork, energyIncrement):
            monitor.set_local_events(4, fn.__code__, monitor.events.PY_RETURN)
    path, = reference.glob('*/trajectory.h5')
    archive, meta = loadTrajectory(path.parent, 'cuda:0', extraFields=('supports', 'internalEnergies'))
    lookup = {int(key[6:]): i for i, key in enumerate(meta['frameKeys'])}
    start = time.monotonic()
    with archive, output.open('x', newline='', buffering=1) as out:
        writer = None
        if not forces:
            writer = csv.writer(out)
            writer.writerow('t uid dt liveDiv gasX gasY imageX imageY totalX totalY gap H velocityError uError rhoError'.split())
        steps = range(exit_index + 1, len(times), stride)
        for count, k in enumerate(steps, 1):
            prior, current = lookup[k-1], lookup[k]
            t = times[k]
            live = work[t]
            dt = live[uids[0]]['dt']
            system, old_t = loadTrajectoryFrame(archive, meta, prior, gamma=ctx.schemeConfig.gamma)
            expected, stored_t = loadTrajectoryFrame(archive, meta, current, gamma=ctx.schemeConfig.gamma)
            if old_t != times[k-1] or stored_t != t or not torch.equal(original.state.UIDs, system.state.UIDs):
                raise ValueError(f'Unexpected archive ordering at {t}')
            poses = original.state.bodyPoses.clone()
            motion = original.state.bodyVelocities.clone()
            previous = archive['rigidBodyTrajectories'][meta['frameKeys'][prior]].attrs
            for b in (0, 1):
                tag = f'rigidBody_{b:02d}_'
                poses[b, :2] = poses.new_tensor(previous[tag+'centerOfMass'])
                if (previous[tag+'orientation'] != 0 or previous[tag+'angularVelocity'] != 0
                        or not torch.equal(motion[b, :2], poses.new_tensor(previous[tag+'linearVelocity']))):
                    raise ValueError('Expected fixed box and translating disc')
            system.state = withRoster(system.state, original.state.rigidBodies, bodyPoses=poses,
                                      bodyVelocities=motion, bodyAccelerations=original.state.bodyAccelerations.clone())
            system.domain = ctx.config.domain
            _requireElementBodies(ctx, system)
            _requireElementTerms(ctx, system)
            data.clear()
            pending.clear()
            step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=dt,
                                           config=ctx.config, schemeConfig=ctx.schemeConfig)
            if (not step.step_status.successful or step.state.rerunRequest is not None
                    or step.state.boundaryAdjacency.status.any() or len(data) != 4):
                raise ValueError(f'Unable to reproduce both stages at {t}')
            direct, full = data[-2:]
            columns = [part.diagonal(dim1=1, dim2=2) for part in (direct, full-direct, full)]
            differences = []
            for field in ('velocities', 'internalEnergies', 'densities'):
                delta = getattr(step.state.state, field)[uids] - getattr(expected.state, field)[uids]
                differences.append(delta.abs().reshape(len(uids), -1).amax(1, keepdim=True))
            values = torch.cat(columns + differences, dim=1)
            if not torch.isfinite(values).all():
                raise ValueError(f'Nonfinite replay at {t}')
            if forces:
                state, stage, adj, config, scheme, acceleration = pending['stage']
                if not torch.equal(stage.velocityGradient[uids], full):
                    raise ValueError('Q did not use the captured gradient')
                transport, error, scale = pending['transport']
                variants = dict(live=stage.velocityGradient, gas=pending['direct'], transport=transport)
                rows = measure(state, stage, adj, config, scheme, acceleration, dt,
                               pending['half'], variants, uids[:4])
                maxima = values[:, 6:].amax(0).tolist()
                for row in rows:
                    entry = dict(t=t, dt=dt, **row, traceError=error, traceScale=scale,
                                 velocityError=maxima[0], uError=maxima[1], rhoError=maxima[2])
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(entry))
                        writer.writeheader()
                    writer.writerow(entry)
            else:
                for uid, row in zip(uids, values.tolist(), strict=True):
                    r = live[uid]
                    writer.writerow([t, uid, dt, r['div'], *row[:6], r['gap'], r['H'], *row[6:]])
            if count % 20 == 1 or count == len(steps):
                print(f'{count}/{len(steps)} isolated steps, t={t:.8f}, elapsed {time.monotonic()-start:.2f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--forces', action='store_true')
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    bootstrap(precision='float32')
    replay(args.run, args.reference, args.output, forces=args.forces, stride=args.stride)
