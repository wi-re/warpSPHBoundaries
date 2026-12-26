"""Replay individual saved Mach 3 steps and measure their velocity gradients.

    python scripts/replay_crk_wake_gradient.py RUN REFERENCE OUTPUT.csv

Use a completed probe_crk_wake.py run and the original dense trajectory
already matched by report_crk_wake.py. No step feeds the next one.
"""
import argparse
import csv
from pathlib import Path
import sys
import time

from warpSPHBootstrap import bootstrap


def replay(run, reference, output):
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
    data = []

    def observe(code, offset, *result):
        # The second call brackets the reflected scatter at the midpoint.
        data.append(sys._getframe(1).f_locals['gradient'][uids].clone())

    monitor = sys.monitoring
    monitor.use_tool_id(4, 'CRK gradient observation')
    for event in (monitor.events.PY_START, monitor.events.PY_RETURN):
        monitor.register_callback(4, event, observe)
    monitor.set_local_events(4, completeVelocityGradient.__code__, monitor.events.PY_START | monitor.events.PY_RETURN)
    path, = reference.glob('*/trajectory.h5')
    archive, meta = loadTrajectory(path.parent, 'cuda:0', extraFields=('supports', 'internalEnergies'))
    lookup = {int(key[6:]): i for i, key in enumerate(meta['frameKeys'])}
    start = time.monotonic()
    with archive, output.open('x', newline='', buffering=1) as out:
        writer = csv.writer(out)
        writer.writerow('t uid dt liveDiv gasX gasY imageX imageY totalX totalY gap H velocityError uError rhoError'.split())
        for k in range(exit_index + 1, len(times)):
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
            for uid, row in zip(uids, values.tolist(), strict=True):
                r = live[uid]
                writer.writerow([t, uid, dt, r['div'], *row[:6], r['gap'], r['H'], *row[6:]])
            if (k-exit_index) % 20 == 1 or k == len(times)-1:
                print(f'{k-exit_index} isolated steps, t={t:.8f}, elapsed {time.monotonic()-start:.2f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    bootstrap(precision='float32')
    replay(args.run, args.reference, args.output)
