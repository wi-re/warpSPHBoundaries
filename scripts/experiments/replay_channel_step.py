"""Measure the two force stages and the accepted update on the matched fluid IDs."""

import csv
import json
import sys
from copy import copy

import numpy as np
from warpSPH.runner.runner import deviceScalar


def compare_step(output, initial, ctx, fluid, predictor, records, center, period):
    def take(tensor):
        return tensor[fluid].detach().cpu().numpy().astype(float)

    uids = take(initial.state.UIDs)

    def snapshot(state):
        np.testing.assert_array_equal(take(state.UIDs), uids)
        return np.column_stack((take(state.positions) + center, take(state.velocities), take(state.densities)))

    config = copy(ctx.config)
    config.dt = deviceScalar(config.dt, ctx)
    dt = float(config.dt)
    dual = []
    for index in range(3):
        rows = records[records[:, 1] == index]
        rows = rows[np.argsort(rows[:, 0])]
        np.testing.assert_array_equal(rows[:, 0], predictor[:, 0])
        np.testing.assert_array_equal(rows[:, 2], predictor[0, 2])
        np.testing.assert_allclose(rows[:, 3], dt, rtol=2e-7)
        # The printed velocities, density and density rate round-trip float32.
        rows[:, 6:9] = rows[:, 6:9].astype('f4')
        rows[:, 11] = rows[:, 11].astype('f4')
        dual.append(rows)
    np.testing.assert_array_equal(dual[0][:, 4:6], predictor[:, 3:5])
    np.testing.assert_array_equal(dual[0][:, 6:9], predictor[:, 5:8].astype('f4'))

    assert ctx.integrator.function.__name__ == 'symplecticEuler'
    stages = []
    rhs = []
    kin = []
    centered = []
    uses_drift_rate = ctx.schemeConfig.timeCentredContinuity

    def observe_rhs(stage, stage_dt, **kwargs):
        np.testing.assert_allclose(float(stage_dt), dt/2, rtol=1e-7)
        result = ctx.stepFunction(stage, stage_dt, **kwargs)
        stages.append(snapshot(result[2]))
        update = result[0]
        rhs.append(np.column_stack((take(update.dvdt), take(update.drhodt))))
        if uses_drift_rate:
            kin.append(take(update.drhodt_kin))
        return result

    def trace(frame, event, result):
        if event == 'return' and frame.f_code is type(initial).drift_rates.__code__ and result is not None:
            centered.append(take(result.drhodt_kin))

    previous = sys.getprofile()
    try:
        sys.setprofile(trace)
        step = ctx.integrator.function(state=initial, dt=config.dt, f=observe_rhs,
                                       config=config, schemeConfig=ctx.schemeConfig, verbose=False)
    finally:
        sys.setprofile(previous)
    assert len(stages) == 2 and len(centered) == int(uses_drift_rate)
    stages.append(snapshot(step.state.state))
    np.testing.assert_array_equal(stages[0][:, 2:], dual[0][:, 6:9])
    np.testing.assert_array_equal((stages[0][:, :2]-center).astype('f4'),
                                  (dual[0][:, 4:6]-center).astype('f4'))

    def displacement(a, b):
        diff = a - b
        diff[:, 0] -= period * np.rint(diff[:, 0] / period)
        return diff

    def rms(a):
        return np.sqrt(np.mean(a*a, axis=0))

    summary = {'warp_dt_s': dt, 'dual_dt_s': dual[0][0, 3], 'fluid_ids': len(fluid)}
    columns = {'id': predictor[:, 0].astype(int)}
    for i, name in enumerate(('start', 'midpoint', 'accepted')):
        w = stages[i]
        d = dual[i][:, 4:9]
        for solver, fields in [('dual', d), ('warp', w)]:
            for j, key in enumerate(('x_m', 'z_m', 'vx_m_s', 'vz_m_s', 'rho_kg_m3')):
                columns[f'{name}_{solver}_{key}'] = fields[:, j]
            if i < 2:
                rates = rhs[i] if solver == 'warp' else dual[i][:, 9:12]
                for j, key in enumerate(('ax_m_s2', 'az_m_s2', 'density_rate')):
                    columns[f'{name}_{solver}_{key}'] = rates[:, j]
        summary[name] = dict(position_gap_rms_m=rms(displacement(w[:, :2], d[:, :2])).tolist(),
                             velocity_gap_rms_m_s=rms(w[:, 2:4]-d[:, 2:4]).tolist(),
                             density_gap_rms_kg_m3=float(rms(w[:, 4]-d[:, 4])),
                             different_densities=int(np.count_nonzero(w[:, 4]!=d[:, 4])))
        if i < 2:
            summary[name]['acceleration_gap_rms_m_s2'] = rms(rhs[i][:, :2]-dual[i][:, 9:11]).tolist()

    for solver, states, rates in [('dual', [r[:, 4:9] for r in dual], [r[:, 9:12] for r in dual[:2]]),
                                  ('warp', stages, rhs)]:
        s, m, e = states
        solver_dt = dual[0][0, 3] if solver == 'dual' else dt
        for label, actual, start, acceleration, scale in [('midpoint', m, s, rates[0], solver_dt/2),
                                                          ('accepted', e, s, rates[1], solver_dt)]:
            kick = actual[:, 2:4] - start[:, 2:4]
            residual = kick - scale*acceleration[:, :2]
            fields = summary.setdefault(solver+'_'+label, {})
            fields['velocity_increment_rms_m_s'] = rms(kick).tolist()
            fields['kick_identity_rms_residual_m_s'] = rms(residual).tolist()
            v = s[:, 2:4] if label == 'midpoint' else (s[:, 2:4]+e[:, 2:4])/2
            fields['drift_identity_rms_residual_m'] = rms(displacement(actual[:, :2], s[:, :2])-scale*v).tolist()
        # Apply the reference's density update to each solver's OWN midpoint rate.
        half_factor = solver_dt*rates[1][:, 2]/(2*m[:, 4])
        rational = (s[:, 4]*((1+half_factor)/(1-half_factor))).astype('f4').astype(float)
        accepted = summary[solver+'_accepted']
        accepted['rational_density_difference_count'] = int(np.count_nonzero(rational!=e[:, 4]))
        accepted['rational_density_difference_rms_kg_m3'] = float(rms(rational-e[:, 4]))
        accepted['unchanged_heights'] = int(np.count_nonzero(e[:, 1] == s[:, 1]))
        if solver == 'warp':
            dz = dt*(s[:, 3]+e[:, 3])/2
            one = (s[:, 1]-center[1]+dz).astype('f4').astype(float)+center[1]
            accepted['single_round_height_difference_count'] = int(np.count_nonzero(one!=e[:, 1]))
            accepted['single_round_drift_rms_residual_m'] = float(rms((one-s[:, 1])-dz))
            tau = np.float32(dt)
            if uses_drift_rate:
                provisional = s[:, 4].astype('f4') + tau*rhs[1][:, 2].astype('f4')
                centered_density = provisional + tau*centered[0].astype('f4') - tau*kin[1].astype('f4')
                np.testing.assert_array_equal(centered_density, e[:, 4])
            elif ctx.scheme.name == 'DualSPHysics':
                np.testing.assert_allclose(e[:, 4], rational, rtol=2e-7, atol=0)
        else:
            np.testing.assert_array_equal(rational, e[:, 4])
        columns[solver+'_rational_density_kg_m3'] = rational
    if uses_drift_rate:
        columns['warp_midpoint_continuity'] = kin[1]
        columns['warp_drift_continuity'] = centered[0]
    with (output / 'integrator-stages.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    (output / 'integrator-step.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
