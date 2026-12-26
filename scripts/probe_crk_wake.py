"""Read-only work audit of the registered eager FP32 reflected bowShock run.

Use the paired solver on PYTHONPATH, including its scripts directory. Invoke
with the flags of probe_crkWallControl.py. CPython local return events keep
the actual midpoint inputs alive until the completed-step diagnostic. Never
patch the solver or change the stage, physical parameters or storage route.
"""
import argparse
from contextlib import ExitStack
from copy import copy
import csv
from dataclasses import replace
from pathlib import Path
import sys

from warpSPHRun import _main


def launch(case, args):
    import torch
    from probe_crkWallControl import launch as run_control
    from warpSPH.modules.compSPH.operators import computeCompSPHBalanceTerm
    from warpSPH.modules.compSPH.pairWork import energyIncrement
    from warpSPH.modules.compSPH.workReduction import reducePairWork
    from warpSPH.modules.crk.operators import computeCRKAccel
    from warpSPH.modules.crk.work import accumulateCRKWork

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--exportRoot', type=Path, required=True)
    output = parser.parse_known_args(args)[0].exportRoot
    if case.name != 'bowShock':
        raise ValueError('Expected the registered Mach 3 bowShock')
    output.mkdir(parents=True, exist_ok=True)
    # Two rear crossings, two co-moving neighbours, deepest nose crossing.
    ids = [5822, 7135, 5823, 7447, 10635]
    pending = {}
    monitor = sys.monitoring

    def observe(code, offset, result):
        local = sys._getframe(1).f_locals
        if code is accumulateCRKWork.__code__:
            if local['index'] == 1:
                pending['stage'] = (copy(local['state']), copy(local['stage']), local['adjacency'],
                                    local['config'], local['scheme'], local['update'].dvdt)
        else:
            rate, retry = result
            if retry is not None or 'halfStepVelocity' not in local:
                raise ValueError('Expected a single successful midpoint attempt')
            pending['close'] = (local['pairWork'], local['dt'], local['halfStepVelocity'],
                                local['initialState'].internalEnergies, rate)

    @torch.no_grad()
    def diagnostic(ctx, system):
        data = case.diagnostics(ctx, system)
        t = ctx.readTime(system)
        if t == 0 and not pending:
            return data
        state, stage, adj, config, scheme, acceleration = pending.pop('stage')
        pw, dt, half, u0, rate = pending.pop('close')
        if (pw.weights != (0.0, 1.0) or pw.adjacency is not adj or pw.work is None
                or not pw.consistent or pw.wallAcceleration is None or pw.wallPower is None
                or ctx.param('wallRepresentation') != 'reflected' or not scheme.crkReflectGas):
            raise ValueError('Expected eager reflected CRK gas with midpoint pair work')
        end = system.state
        if not torch.equal(state.UIDs, end.UIDs) or end.UIDs[ids].tolist() != ids:
            raise ValueError('Gas UID ordering changed')
        # Expanded production operators share the recompute pair force and
        # entropy fraction. Only the diagnostic copies receive pair fields.
        _, ap, av = computeCRKAccel(state, config, scheme, adj, stage, retainPairs=True)
        state.ap_ij, state.av_ij = ap, av
        estimate = state.velocities + 0.5 * dt * acceleration
        f = computeCompSPHBalanceTerm(state, config, scheme, adj, estimate, dt)[:, None]
        gas = reducePairWork(adj, half, pw.work)
        wall = pw.wallPower - (half * pw.wallAcceleration).sum(dim=1)
        trial = pw.wallPower - (state.velocities * pw.wallAcceleration).sum(dim=1)
        pressure = reducePairWork(adj, half, f * ap)
        viscosity = reducePairWork(adj, half, f * av)
        split = pressure + viscosity - gas
        close = gas + wall - rate
        delta = u0 + dt * rate - end.internalEnergies
        maxima = torch.stack([v.abs().amax() for v in (split, close, delta, gas, rate)])
        if not torch.isfinite(maxima).all() or maxima[2] != 0:
            raise ValueError(f'Accepted energy did not close at {t}: {maxima}')
        # Compare the same pair work with its unpartitioned magnitude.
        # Half shares here are an accounting reference only.
        equal_p = 0.5 * reducePairWork(adj, half, ap)
        equal_v = 0.5 * reducePairWork(adj, half, av)
        distance = (end.positions - end.bodyPoses[1, :2]).norm(dim=1) - ctx.param('radius')
        fields = (distance, end.densities, u0, end.internalEnergies, rate, gas, pressure,
                  viscosity, equal_p, equal_v, wall, trial, pw.wallPower, state.divergence,
                  state.pressures, state.densities, state.supports, *half.T, *pw.wallAcceleration.T)
        values = torch.stack([v[ids] for v in fields], dim=1).tolist()
        step_dt = float(dt)
        errors.writerow([t, step_dt, *maxima.tolist()])
        offsets = torch.stack([adj.edgeOffsets[ids], adj.numNeighbors[ids]]).tolist()
        for i, row, start, count in zip(ids, values, *offsets):
            rows.writerow([t, step_dt, i, *row])
            if i == 10635:
                continue
            # Inspect the four existing CSR rows in place after acceptance.
            section = slice(start, start + count)
            j = adj.paddedJ[section].long()
            dv = half[j] - half[i]
            sep = state.positions[j] - state.positions[i]
            details = torch.stack((state.UIDs[j], *sep.T, *half[j].T, state.densities[j],
                                   state.pressures[j], f[section, 0], (dv * ap[section]).sum(1),
                                   (dv * av[section]).sum(1),
                                   ((estimate[j] - estimate[i]) * (ap[section] + av[section])).sum(1)), dim=1)
            for uid, *entry in details.tolist():
                if entry[-3] or entry[-2]:
                    pairs.writerow([t, i, int(uid), *entry])
        return data

    with ExitStack() as files:
        def writer(name, fields):
            out = csv.writer(files.enter_context((output / name).open('x', newline='')))
            out.writerow(fields.split())
            return out

        rows = writer('work.csv', 't dt uid gap rho u0 u rate gas pressure viscosity equalP equalV '
                      'wall trialWall power div stageP stageRho H vxHalf vyHalf wallAx wallAy')
        errors = writer('closure.csv', 't dt split close update gas rate')
        pairs = writer('sources.csv', 't uid donor dx dy vxHalf vyHalf rho p fraction pressureDot viscosityDot estimatedDot')
        tool = 4
        monitor.use_tool_id(tool, 'CRK wake work audit')
        files.callback(monitor.free_tool_id, tool)
        event = monitor.events.PY_RETURN
        monitor.register_callback(tool, event, observe)
        files.callback(monitor.register_callback, tool, event, None)
        for fn in (accumulateCRKWork, energyIncrement):
            monitor.set_local_events(tool, fn.__code__, event)
            files.callback(monitor.set_local_events, tool, fn.__code__, 0)
        return run_control(replace(case, diagnostics=diagnostic), args)


if __name__ == '__main__':
    raise SystemExit(_main(None, run_case=launch))
