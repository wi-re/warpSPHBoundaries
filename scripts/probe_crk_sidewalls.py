"""Observe the existing reflected CRKSPH midpoint step for the Sod wedge."""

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
    parser.add_argument('--exportRoot', type=Path, required=True)
    output = parser.parse_known_args(args)[0].exportRoot
    output.mkdir(parents=True, exist_ok=True)
    gas_returns, stage_returns, attempts = [], [], []
    previous = None
    faces = None
    rows = list(UIDS)

    def observe(code, offset, result):
        frame = sys._getframe(1)
        if code is computeCRKAccel.__code__:
            if frame.f_back.f_code is crkSPH_step.__code__:
                gas_returns.append(result[0])
        elif code is crkSPH_step.__code__:
            if len(gas_returns) != 1:
                raise ValueError('Expected one production CRK gas acceleration per RHS')
            local = frame.f_locals
            update, _, state, _, _ = result
            stage = tuple(getattr(state, name) for name in STATE_FIELDS)
            rhs = (state.pressures, gas_returns.pop(), local['wallAcceleration'], update.dvdt, update.dxdt)
            stage_returns.append((local['stageIndex'], local['t'], state.UIDs, stage, rhs, update))
        else:
            local = frame.f_locals
            attempts.append((local['dt'], local['butcherTableau'], tuple(stage_returns),
                             result.state.rerunRequest is not None, result.stages))
            stage_returns.clear()

    def packed(fields):
        return torch.cat([field[rows].reshape(len(rows), -1) for field in fields], dim=1).cpu().double()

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
        if state.UIDs[rows].tolist() != rows or state.kinds[rows].tolist() != [0] * len(rows):
            raise ValueError('Expected tracked gas rows in the fixed input UID order')
        end = packed(tuple(getattr(state, name) for name in STATE_FIELDS))
        if previous is None:
            if (t != 0 or attempts or ctx.scheme.name != 'CRKSPH' or ctx.spec.execution != 'eager'
                    or ctx.spec.particleOrder != 'input' or ctx.spec.nx != 200 or ctx.spec.L != 2
                    or ctx.param('wallRepresentation') != 'reflected' or ctx.param('obstacleShape') != 'polygon'
                    or ctx.param('obstacleVertices') != case.params['obstacleVertices']
                    or not ctx.schemeConfig.crkReflectGas):
                raise ValueError('Expected a fresh eager reflected CRKSPH run of the registered Sod wedge at nx=200')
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
                observed, rates = packed(fields), packed(rhs)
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
        for row, (uid, (face, sign), fields) in enumerate(zip(UIDS, faces, values.tolist(), strict=True)):
            gap = sign * (face - fields[1])
            rhs = rates[row].tolist() if rates is not None else [None] * len(RHS_COLUMNS)
            pressure_eos = (gamma - 1) * fields[4] * fields[5]
            samples.writerow([label, attempt, time, dt, end_time, uid, sign, gap, pressure_eos, *fields, *rhs])

    with (output / 'sidewall-stages.csv').open('x', newline='', buffering=1) as stage_file, \
         (output / 'sidewall-closure.csv').open('x', newline='', buffering=1) as closure_file:
        samples, closure = csv.writer(stage_file), csv.writer(closure_file)
        samples.writerow(['sample', 'attempt', 't', 'dt', 'end_t', 'uid', 'normal_y', 'gap', 'p_eos',
                          *STATE_COLUMNS, *RHS_COLUMNS])
        closure.writerow('t dt attempts force_base force_mid trial_x trial_v accepted_x accepted_v'.split())
        with monitor_returns('CRK wedge sidewall audit', observe, computeCRKAccel, crkSPH_step, _RungeKuttaBOnce):
            return run_control(replace(case, diagnostics=diagnostic), args)
