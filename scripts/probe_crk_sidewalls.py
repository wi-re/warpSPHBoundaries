"""Trace the reflected CRKSPH midpoint step in the registered Sod polygon case.

The default records wedge sidewall witnesses. Pass ``--obstacleUIDs`` with a
comma-separated list of gas UIDs to record signed obstacle clearance instead.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys


CROSSING_UIDS = (6000, 6099)
UIDS = (6000, 6001, 6002, 6003, 6099, 6098, 6097, 6096)
STATE_FIELDS = ('positions', 'velocities', 'densities', 'internalEnergies', 'supports')
STATE_COLUMNS = 'x y vx vy rho u H'.split()
RHS_COLUMNS = 'p gas_ax gas_ay wall_ax wall_ay ax ay dxdt dydt'.split()


def launch_sidewalls(case, args, monitor_returns):
    import torch
    from probe_crkWallControl import launch as run_control
    from warpSPH.cases.compressibleWalls.sodCylinder import _geometry
    from warpSPH.modules.crk.operators import computeCRKAccel
    from warpSPH.schemes.compressible.crkSPH import crkSPH_step
    from warpSPHIntegrators.drivers.runge_kutta import _RungeKuttaBOnce

    if '--help' in args or '-h' in args:
        return run_control(case, args)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--obstacleUIDs')
    options, args = parser.parse_known_args(args)
    obstacle = options.obstacleUIDs is not None
    rows = list(UIDS)
    if obstacle:
        try:
            rows = [int(uid) for uid in options.obstacleUIDs.split(',')]
        except ValueError:
            parser.error('--obstacleUIDs requires a comma-separated list of gas UIDs')
        if min(rows) < 0 or len(set(rows)) != len(rows):
            parser.error('--obstacleUIDs requires distinct nonnegative gas UIDs')
    parser.add_argument('--exportRoot', type=Path, required=True)
    output = parser.parse_known_args(args)[0].exportRoot
    output.mkdir(parents=True, exist_ok=True)
    gas_returns, stage_returns, attempts = [], [], []
    previous = None
    faces = None
    state_fields = (*STATE_FIELDS, 'masses') if obstacle else STATE_FIELDS
    state_columns = (*STATE_COLUMNS, 'mass') if obstacle else STATE_COLUMNS
    rhs_columns = (*RHS_COLUMNS, 'query_area') if obstacle else RHS_COLUMNS

    def observe(code, offset, result):
        frame = sys._getframe(1)
        if code is computeCRKAccel.__code__:
            if frame.f_back.f_code is crkSPH_step.__code__:
                gas = (result[0],)
                if obstacle:
                    gas += (frame.f_locals['stage'].volumes,)
                gas_returns.append(gas)
        elif code is crkSPH_step.__code__:
            if len(gas_returns) != 1:
                raise ValueError('Expected one production CRK gas acceleration per RHS')
            local = frame.f_locals
            update, _, state, _, _ = result
            stage = tuple(getattr(state, name) for name in state_fields)
            gas, *query_area = gas_returns.pop()
            rhs = (state.pressures, gas, local['wallAcceleration'], update.dvdt, update.dxdt, *query_area)
            stage_returns.append((local['stageIndex'], local['t'], state.UIDs, stage, rhs, update))
        else:
            local = frame.f_locals
            attempts.append((local['dt'], local['butcherTableau'], tuple(stage_returns),
                             result.state.rerunRequest is not None, result.stages))
            stage_returns.clear()

    def packed(fields, clearance=None):
        columns = [field[rows].reshape(len(rows), -1) for field in fields]
        if clearance is not None:
            columns.append(clearance(columns[0])[:, None])
        return torch.cat(columns, dim=1).cpu().double()

    def check(observed, expected, scale, name, t, eps):
        residual = (observed - expected).abs()
        if not (residual <= 8 * eps * scale).all():
            raise ValueError(f'{name} failed at t={t:.9g} with max error {float(residual.max()):.6g}')
        return float(residual.max())

    @torch.no_grad()
    def diagnostic(ctx, system):
        nonlocal previous, faces
        data = case.diagnostics(ctx, system)
        t = ctx.readTime(system)
        state = system.state
        gamma = ctx.param('gamma')
        eps = torch.finfo(state.positions.dtype).eps
        if (max(rows) >= state.UIDs.shape[0] or state.UIDs[rows].tolist() != rows
                or state.kinds[rows].tolist() != [0] * len(rows)):
            raise ValueError('Expected tracked gas rows in the fixed input UID order')
        clearance = ctx.scratch['obstacleSDF'] if obstacle else None
        end = packed(tuple(getattr(state, name) for name in state_fields), clearance)
        if previous is None:
            if (t != 0 or attempts or ctx.scheme.name != 'CRKSPH' or ctx.spec.execution != 'eager'
                    or ctx.spec.particleOrder != 'input' or ctx.spec.nx != 200 or ctx.spec.L != 2
                    or ctx.param('wallRepresentation') != 'reflected' or ctx.param('obstacleShape') != 'polygon'
                    or (not obstacle and ctx.param('obstacleVertices') != case.params['obstacleVertices'])
                    or not ctx.schemeConfig.crkReflectGas):
                shape = 'polygon' if obstacle else 'wedge'
                raise ValueError(f'Expected a fresh eager reflected CRKSPH run of the registered Sod {shape} at nx=200')
            if not obstacle:
                lo, hi, _, _ = _geometry(ctx)
                faces = [(lo[1], -1)] * 4 + [(hi[1], 1)] * 4
            write_state('initial', 0, t, 0., '', end, None, gamma)
            previous = (t, end)
            return data
        if gas_returns or stage_returns or not attempts or attempts[-1][3] or any(
            not trial[3] for trial in attempts[:-1]
        ):
            raise ValueError(f'Incomplete midpoint audit at t={t:.9g}')
        prior_t, start = previous
        for i, (step_dt, tableau, stages, retry, returned) in enumerate(attempts, 1):
            dt = float(step_dt)
            if (tuple(tableau.c) != (0., .5) or tuple(tableau.b) != (0., 1.)
                    or float(tableau.a[1, 0]) != .5 or [s[0] for s in stages] != [0, 1]
                    or any(stage[-1] is not item.update for stage, item in zip(stages, returned, strict=True))):
                raise ValueError('Expected two fresh stages with the explicit midpoint weights')
            stage_data = []
            for index, clock, roster, fields, rhs, _ in stages:
                stage_t = float(clock)
                expected_t = prior_t + float(tableau.c[index]) * dt
                if abs(stage_t - expected_t) > 4 * eps * max(dt, abs(expected_t)):
                    raise ValueError(f'Inconsistent stage clock at t={t:.9g}')
                if roster[rows].tolist() != rows:
                    raise ValueError(f'Stage UID ordering changed at t={stage_t:.9g}')
                observed, rates = packed(fields, clearance), packed(rhs)
                gas, wall, total, dxdt = (rates[:, k:k+2] for k in (1, 3, 5, 7))
                if not torch.isfinite(observed).all() or not torch.isfinite(rates).all():
                    raise ValueError(f'Nonfinite tracked stage at t={stage_t:.9g}')
                force_error = check(total, gas + wall, gas.abs() + wall.abs(), 'gas + wall acceleration',
                                    stage_t, eps)
                check(dxdt, observed[:, 2:4], dxdt.abs(), 'position rate', stage_t, eps)
                stage_data.append((observed, rates, force_error))
                label = ('retry_' if retry else '') + ('base' if index == 0 else 'midpoint')
                write_state(label, i, stage_t, dt, t, observed, rates, gamma)
            base, rate0, error0 = stage_data[0]
            mid, rate1, error1 = stage_data[1]
            check(base[:, :4], start[:, :4], start[:, :4].abs(), 'previous accepted state', t, eps)
            # The production integrator uses x' = v in both stages. The base
            # acceleration supplies the O(dt²) contribution to accepted drift.
            err_trial_x = check(mid[:, :2], start[:, :2] + .5 * dt * rate0[:, 7:9],
                                start[:, :2].abs() + .5 * dt * rate0[:, 7:9].abs(), 'trial position', t, eps)
            err_trial_v = check(mid[:, 2:4], start[:, 2:4] + .5 * dt * rate0[:, 5:7],
                                start[:, 2:4].abs() + .5 * dt * rate0[:, 5:7].abs(), 'trial velocity', t, eps)
            if retry:
                continue
            if abs(t - (prior_t + dt)) > 4 * eps * max(dt, abs(t)):
                raise ValueError(f'Inconsistent accepted clock at t={t:.9g}')
            err_x = check(end[:, :2], start[:, :2] + dt * rate1[:, 7:9],
                          start[:, :2].abs() + dt * rate1[:, 7:9].abs(), 'accepted position', t, eps)
            err_v = check(end[:, 2:4], start[:, 2:4] + dt * rate1[:, 5:7],
                          start[:, 2:4].abs() + dt * rate1[:, 5:7].abs(), 'accepted velocity', t, eps)
            closure.writerow([t, dt, i, error0, error1, err_trial_x, err_trial_v, err_x, err_v])
            write_state('accepted', i, t, dt, t, end, None, gamma)
        previous = (t, end)
        attempts.clear()
        return data

    def write_state(label, attempt, time, dt, end_time, values, rates, gamma):
        for row, (uid, fields) in enumerate(zip(rows, values.tolist(), strict=True)):
            if obstacle:
                *fields, gap = fields
                clearance = (gap,)
            else:
                face, sign = faces[row]
                clearance = (sign, sign * (face - fields[1]))
            rhs = rates[row].tolist() if rates is not None else [None] * len(rhs_columns)
            pressure_eos = (gamma - 1) * fields[4] * fields[5]
            samples.writerow([label, attempt, time, dt, end_time, uid, *clearance, pressure_eos, *fields, *rhs])

    prefix = 'obstacle' if obstacle else 'sidewall'
    gap_columns = ('gap',) if obstacle else ('normal_y', 'gap')
    with (output / f'{prefix}-stages.csv').open('x', newline='', buffering=1) as stage_file, \
         (output / f'{prefix}-closure.csv').open('x', newline='', buffering=1) as closure_file:
        samples, closure = csv.writer(stage_file), csv.writer(closure_file)
        samples.writerow(['sample', 'attempt', 't', 'dt', 'end_t', 'uid', *gap_columns, 'p_eos',
                          *state_columns, *rhs_columns])
        closure.writerow('t dt attempts force_base force_mid trial_x trial_v accepted_x accepted_v'.split())
        audit_name = 'CRK polygon obstacle audit' if obstacle else 'CRK wedge sidewall audit'
        with monitor_returns(audit_name, observe, computeCRKAccel, crkSPH_step, _RungeKuttaBOnce):
            return run_control(replace(case, diagnostics=diagnostic), args)
