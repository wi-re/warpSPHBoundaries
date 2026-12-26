"""Trace the initial production MFM and MFV stages of the registered periodic Sod slab."""

import argparse
import csv
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
import subprocess

from warpSPHBootstrap import bootstrap


def observe(manifest_path, steps, output):
    import torch
    import warpSPH
    import warpSPHCore
    import warpSPHIntegrators
    from warpSPH.cases.compressible.sodND import sod2dCase
    from warpSPH.modules.timestep.wrapper import defaultTimestep
    from warpSPH.runner import CaseSpec, prepareContext

    manifest = json.loads(manifest_path.read_text())
    spec = CaseSpec(**manifest['spec']).merged(device='cpu', precision='float64', quiet=True)
    if manifest['case'] != sod2dCase.name or spec.scheme not in ('MFM', 'MFV'):
        raise ValueError('Expected a registered periodic MFM or MFV sod2d manifest')
    ctx = prepareContext(sod2dCase, spec)
    solver = ctx.schemeConfig
    expected_temporal = {'MFM': 'ssprk', 'MFV': 'hancock'}[spec.scheme]
    if (solver.closure != 'none' or solver.faceGuard or solver.materials is not None
            or ctx.integrator.temporal != expected_temporal
            or ctx.integrator.identifier.name != manifest['integrator']['identifier']):
        raise ValueError('The force split requires the recorded unprojected single-gas stages')
    for key, value in asdict(solver).items():
        if key in manifest['solverConfig'] and manifest['solverConfig'][key] != value:
            raise ValueError(f'Solver option changed since the recorded run: {key}')
    system = sod2dCase.buildSystem(ctx).initializeNewState()
    state = system.state
    if (not system.domain.periodic.all() or state.kinds.any() or state.rigidBodies
            or system.drivenParticles or system.inflowReservoir or system.sourceTerms
            or state.Q.dtype != torch.float64 or state.Q.device.type != 'cpu'):
        raise ValueError('Expected fully periodic FP64 CPU gas without forcing')
    if state.velocities.any() or spec.params['equalMass']:
        raise ValueError('Expected the equal-spacing slab at rest')
    dt = ctx.config.dt
    with manifest_path.with_name('accepted.csv').open(newline='') as stream:
        history = csv.DictReader(stream)
        if float(next(history)['t']) != 0:
            raise ValueError('The archived history must begin at t=0')
        archived_steps = list(islice(history, steps))
    if len(archived_steps) != steps:
        raise ValueError('The archived history has fewer accepted steps than requested')
    archived_first_dt = float(archived_steps[0]['t'])
    torch.testing.assert_close(dt, dt.new_tensor(archived_first_dt), rtol=1e-5, atol=0)
    dx = ctx.config.dx
    diaphragm = spec.L / 4
    initial_x = state.positions[:, 0].clone()
    # The other diaphragm produces a left-going shock. Use the initially
    # low-pressure strip on the outward side of the right-going shock.
    indices = torch.where(initial_x > diaphragm)[0]
    uids = state.UIDs[indices].tolist()
    labels = dict(uid=uids, initial_x=initial_x[indices].tolist(),
                  initial_offset_dx=((initial_x[indices] - diaphragm) / dx).tolist())
    threshold = 1e-10
    summary = []
    stage_inputs = []
    stage_rows = []
    first_reverse = None
    startup = {}
    writer = None

    def record(step, phase, time, step_dt, fields):
        nonlocal writer
        metadata = dict(step=step, phase=phase, time=float(time), dt=float(step_dt))
        fields = dict(labels, **{name: values[indices].tolist() for name, values in fields.items()})
        rows = [dict(zip(fields, values, strict=True)) for values in zip(*fields.values(), strict=True)]
        if writer is None:
            stage_keys = ('prediction_dt', 'geometry_support', 'face_sum_x', 'force_x',
                          'constant_pressure_force_x', 'remaining_force_x', 'mass_rate',
                          'velocity_rate_x', 'const_pressure_accel_x', 'remaining_accel_x',
                          'mass_transfer_accel_x')
            writer = csv.DictWriter(stream, fieldnames=[*metadata, *fields, *stage_keys])
            writer.writeheader()
        writer.writerows(dict(metadata, **row) for row in rows)
        minimum = min(rows, key=lambda row: row['vx'])
        entry = dict(metadata, min_vx=minimum, reverse_rows=sum(r['vx'] < -threshold for r in rows))
        if phase.startswith('rhs'):
            entry['min_velocity_rate_x'] = min(rows, key=lambda row: row['velocity_rate_x'])
            stage_rows.append((metadata, {row['uid']: row for row in rows}))
        summary.append(entry)
        return entry

    def fields(positions, Q, v, p, rho):
        return dict(x=positions[:, 0], y=positions[:, 1], mass=Q[:, 0],
                    pressure=p, density=rho, vx=v[:, 0], vy=v[:, 1])

    def observed_rhs(stage, prediction_dt, **kwargs):
        result = ctx.stepFunction(stage, prediction_dt, **kwargs)
        index = kwargs['stageIndex']
        stage_ctx = stage.meshlessContext
        rate = result[0].dQdt
        mass = stage_ctx.Q[:, 0]
        velocity = stage_ctx.Q[:, 1:-1] / mass[:, None]
        rho = mass / stage_ctx.geom.volume
        pressure = (solver.gamma - 1) * (stage_ctx.Q[:, -1] / mass
                   - .5 * velocity.square().sum(dim=1)) * rho
        torch.testing.assert_close(stage_ctx.rho, rho, atol=0, rtol=1e-13)
        torch.testing.assert_close(stage_ctx.P, pressure, atol=0, rtol=1e-13)
        torch.testing.assert_close(result[0].dxdt, velocity, atol=0, rtol=1e-13)
        torch.testing.assert_close(stage_ctx.vel, velocity, atol=0, rtol=1e-13)
        torch.testing.assert_close(stage_ctx.geom.particles.positions, stage.state.positions, atol=0, rtol=0)
        assert float(stage_ctx.dt) == float(prediction_dt) == (float(dt) if ctx.integrator.temporal == 'hancock' else 0)
        assert float(stage.t) == float(system.t + (dt if index else 0))
        expected_Q = system.state.Q if index == 0 else system.state.Q + dt * stage_inputs[0]
        torch.testing.assert_close(stage_ctx.Q, expected_Q, atol=0, rtol=0)
        if index:
            expected_x = system.wrap_positions(system.state.positions + .5 * dt * (
                system.conserved_velocity(system.state.Q) + system.conserved_velocity(expected_Q)))
            torch.testing.assert_close(stage.state.positions, expected_x, atol=0, rtol=0)
        if spec.scheme == 'MFM':
            assert not rate[:, 0].any()

        face_sum, _ = stage_ctx.geom.residual()
        if step == 1 and index == 0:
            expected_p = torch.where(initial_x.abs() < diaphragm,
                                     initial_x.new_tensor(spec.params['left_pressure']),
                                     initial_x.new_tensor(spec.params['right_pressure']))
            startup.update(max_relative_volume_error=float(abs(stage_ctx.geom.volume / dx**2 - 1).max()),
                           max_relative_pressure_error=float(abs(stage_ctx.P / expected_p - 1).max()),
                           max_face_sum_over_dx=float(abs(face_sum).max()/dx))
        force = rate[:, 1]
        constant = -stage_ctx.P * face_sum[:, 0]
        mass_transfer = -stage_ctx.vel[:, 0] * rate[:, 0] / mass
        row_fields = fields(stage_ctx.pos, stage_ctx.Q, stage_ctx.vel, stage_ctx.P, stage_ctx.rho)
        row_fields.update(prediction_dt=torch.full_like(mass, float(prediction_dt)),
                          geometry_support=stage_ctx.geom.particles.supports,
                          face_sum_x=face_sum[:, 0], force_x=force, constant_pressure_force_x=constant,
                          remaining_force_x=force - constant, mass_rate=rate[:, 0],
                          velocity_rate_x=force / mass + mass_transfer, const_pressure_accel_x=constant / mass,
                          remaining_accel_x=(force - constant) / mass, mass_transfer_accel_x=mass_transfer)
        record(step, f'rhs{index}', stage.t, dt, row_fields)
        stage_inputs.append(rate)
        return result

    with output.with_suffix('.csv').open('w', newline='') as stream:
        for step, archived in enumerate(archived_steps, start=1):
            stage_inputs.clear()
            stage_rows.clear()
            result = ctx.integrator.function(state=system, f=observed_rhs, dt=dt,
                                             config=ctx.config, schemeConfig=solver)
            if not result.step_status.successful:
                raise RuntimeError(f'Unsuccessful stage integration at step {step}')
            accepted = result.state
            state = accepted.state
            if len(stage_inputs) == 1:
                expected_Q = system.state.Q + dt * stage_inputs[0]
            else:
                expected_Q = 0.5 * (system.state.Q + dt * stage_inputs[0]) + 0.5 * (
                    system.state.Q + dt * stage_inputs[1])
            torch.testing.assert_close(state.Q, expected_Q, atol=1e-18, rtol=1e-13)
            v = state.Q[:, 1:-1] / state.Q[:, 0:1]
            torch.testing.assert_close(state.velocities, v, atol=0, rtol=1e-13)
            entry = record(step, 'accepted', accepted.t, dt,
                           fields(state.positions, state.Q, v, state.pressures, state.densities))
            entry['archived_time'] = float(archived['t'])
            entry['kinetic_energy'] = float(.5 * (state.Q[:, 0] * v.square().sum(dim=1)).sum())
            entry['archived_kinetic_energy'] = float(archived['kineticEnergy'])
            if first_reverse is None and entry['reverse_rows']:
                uid = entry['min_vx']['uid']
                first_reverse = dict(entry, rhs=[dict(metadata, **rows[uid]) for metadata, rows in stage_rows])
            system = accepted
            ctx.config.dt = dt = defaultTimestep(ctx, system)

    versions = {}
    for package in (warpSPH, warpSPHCore, warpSPHIntegrators):
        location = Path(package.__file__).resolve().parent
        versions[package.__name__] = subprocess.check_output(
            ['git', '-C', str(location), 'rev-parse', 'HEAD'], text=True).strip()
    result = dict(manifest=str(manifest_path), case='sod2d', scheme=spec.scheme, temporal=ctx.integrator.temporal,
                  precision=spec.precision, device=spec.device, versions=versions,
                  particles=len(initial_x), diaphragm=diaphragm, dx=dx, velocity_threshold=threshold,
                  archived_first_dt=archived_first_dt, first_accepted_reverse=first_reverse,
                  first_reverse=next((entry for entry in summary if entry['reverse_rows']), None),
                  startup=startup, observations=summary)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True, help='Output stem for CSV and JSON.')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bootstrap(precision='float64', setArchList=False)
    observe(args.manifest, args.steps, args.output)
