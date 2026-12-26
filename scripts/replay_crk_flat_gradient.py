"""Measure the reflected Sedov box gradient on isolated saved intervals.

    python scripts/replay_crk_flat_gradient.py RECORDING OUTPUT.csv

RECORDING contains contact.csv and the run folder with trajectory.h5 and
caseSpec.json. Use the paired warpSPH checkout and the FP32 Warp backend.
The replay uses consecutive saved endpoints and never carries a reconstructed
state across a saved endpoint. Report both stage gradients and use the RK2
midpoint weights for the compression integral. This is a trajectory
diagnostic on a flat shock reflection, with no change to the wall model.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys
import time

from warpSPHBootstrap import bootstrap


def fp32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def read_contact_clock(run, dt):
    with (run / 'contact.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    times = [float(row['t']) for row in rows]
    # The device clock is a sequence of FP32 additions. Subtracting two
    # stored clocks would give a different dt after rounding.
    if times[0] != 0 or any(fp32(t + dt) != u for t, u in zip(times, times[1:])):
        raise ValueError('Contact clock does not reproduce the recorded fixed timestep')
    crossing = next(i for i, row in enumerate(rows) if int(row['n']) > 0)
    return rows, times, crossing


def face_rows(positions, dx):
    import torch

    probes = []
    # Use registered initial lattice points at the centre of each face.
    # The deepest row starts beyond the support of the flat boundary.
    for axis, sign, face in ((0, -1, 'left'), (0, 1, 'right'),
                             (1, -1, 'bottom'), (1, 1, 'top')):
        for depth in (0, 1, 4, 8):
            normal = sign * (1.0 - (depth + 0.5) * dx)
            on_row = (positions[:, axis] - normal).abs() < dx / 4
            on_axis = positions[:, 1-axis].abs() < dx / 4
            row, = torch.nonzero(on_row & on_axis).flatten().tolist()
            probes.append((row, face, axis, sign, depth))
    return probes


def replay(run, output, start, stop, device):
    import torch
    from warpSPH.cases.compressibleWalls.sedovWalls import sedovWallsCase as case
    from warpSPH.io.importIO import loadTrajectory, loadTrajectoryFrame
    from warpSPH.modules.crk.analytic import completeVelocityGradient
    from warpSPH.rigidBody.build import withRoster
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms

    path, = run.glob('*/trajectory.h5')
    spec = CaseSpec(**json.loads((path.parent / 'caseSpec.json').read_text()))
    if (spec.caseName != 'sedovWalls' or spec.scheme != 'CRKSPH' or spec.dim != 2
            or spec.precision != 'float32' or spec.integrationScheme != 'rungeKutta2'
            or spec.params['wallRepresentation'] != 'reflected'):
        raise ValueError('Expected the FP32 reflected Sedov box with midpoint RK2')
    ctx = prepareContext(case, spec.merged(device=device, execution='eager'))
    original = case.buildSystem(ctx)
    initial = original.state
    probes = face_rows(initial.positions, ctx.config.dx)
    indices = [row for row, *_ in probes]
    uids = initial.UIDs[indices].tolist()
    archive, meta = loadTrajectory(path.parent, device, extraFields=('supports', 'internalEnergies'))
    tol = 64 * torch.finfo(ctx.dtype).eps
    # Scale componentwise maxima by the magnitude of that field across the
    # gas, with unit scale as the absolute floor for the registered run.
    check_fields = ('positions', 'velocities', 'densities', 'internalEnergies', 'supports')

    data = []

    def observe(code, offset, *result):
        local = sys._getframe(1).f_locals
        gradient = local['gradient'][indices].diagonal(dim1=1, dim2=2).clone()
        data.append(gradient)
        if not result:
            state = local['state']
            data.append(torch.cat((state.positions[indices], state.supports[indices, None]), dim=1))

    monitor = sys.monitoring
    event_mask = monitor.events.PY_START | monitor.events.PY_RETURN
    started = time.monotonic()
    failed = 0
    intervals = 0
    written = 0
    with archive:
        dt = float(archive.attrs['original_dt'])
        contact, clocks, first_crossing = read_contact_clock(run, dt)
        steps = [int(key.rsplit('_', 1)[-1]) + 1 for key in meta['frameKeys']]
        saved_times = [float(archive['times'][key][0]) for key in meta['frameKeys']]
        if [clocks[step] for step in steps] != saved_times:
            raise ValueError('Saved accepted times differ from the contact log')
        fields = ['step', 't', 'dt', 'uid', 'face', 'depth', 'beforeFirstCrossing',
                  'crossedRows', 'gapStart', 'gapMidpoint', 'gapEnd',
                  'adjacentFaceGapMidpoint', 'Hmidpoint', 'rhoStart', 'rhoEnd', 'logRhoChange']
        for stage in ('initial', 'midpoint'):
            fields.extend(f'{stage}{component}' for component in
                          ('GasNormal', 'GasTangent', 'ImageNormal', 'ImageTangent',
                           'TotalNormal', 'TotalTangent'))
        fields.extend(('compression', 'compressionMinusLogRhoChange', 'checkpointStep',
                       'checkpointValid', 'contactGapMaxError', 'contactCountMatches'))
        fields.extend(f'{field}ScaledError' for field in check_fields)

        if not saved_times[0] <= start < stop <= saved_times[-1]:
            raise ValueError('Replay window lies outside the saved accepted trajectory')
        print(f'First crossing: step {first_crossing}, t={clocks[first_crossing]:.9f}; '
              f'dt={dt:.12g}; (face, depth, UID): '
              f'{[(probe[1], probe[-1], uid) for probe, uid in zip(probes, uids, strict=True)]}', flush=True)
        step_dt = torch.tensor(dt, device=device, dtype=ctx.dtype)
        monitor.use_tool_id(4, 'CRK Sedov gradient observation')
        try:
            for event in (monitor.events.PY_START, monitor.events.PY_RETURN):
                monitor.register_callback(4, event, observe)
            monitor.set_local_events(4, completeVelocityGradient.__code__, event_mask)
            with output.open('x', newline='', buffering=1) as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                for idx, (begin, end) in enumerate(zip(steps, steps[1:])):
                    if clocks[end] < start or clocks[begin] >= stop:
                        continue
                    system, _ = loadTrajectoryFrame(archive, meta, idx, gamma=ctx.schemeConfig.gamma)
                    expected, _ = loadTrajectoryFrame(archive, meta, idx+1, gamma=ctx.schemeConfig.gamma)
                    if not torch.equal(system.state.UIDs, initial.UIDs):
                        raise ValueError(f'Unexpected gas ordering at step {begin}')
                    previous = archive['rigidBodyTrajectories'][meta['frameKeys'][idx]].attrs
                    tag = 'rigidBody_00_'
                    if (previous[tag+'orientation'] != 0 or previous[tag+'angularVelocity'] != 0
                            or any(previous[tag+'centerOfMass']) or any(previous[tag+'linearVelocity'])):
                        raise ValueError('Expected a stationary axis-aligned unit half-width box')
                    system.state = withRoster(system.state, initial.rigidBodies,
                                              bodyPoses=initial.bodyPoses.clone(),
                                              bodyVelocities=initial.bodyVelocities.clone(),
                                              bodyAccelerations=initial.bodyAccelerations.clone())
                    system.domain = ctx.config.domain
                    _requireElementBodies(ctx, system)
                    _requireElementTerms(ctx, system)
                    result_rows = []
                    count_matches = True
                    gap_error = 0.0
                    for step_id in range(begin + 1, end + 1):
                        old = system.state
                        old_rho = old.densities[indices].tolist()
                        data.clear()
                        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=step_dt,
                                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
                        system = step.state
                        if (not step.step_status.successful or system.rerunRequest is not None
                                or system.boundaryAdjacency.status.any() or len(data) != 6
                                or ctx.readTime(system) != clocks[step_id]):
                            raise ValueError(f'Unable to replay both midpoint RK2 stages at step {step_id}')
                        signed_gaps = 1.0 - system.state.positions.abs().amax(dim=1)
                        gap_error = max(gap_error, abs(float(signed_gaps.min()) - float(contact[step_id]['gap'])))
                        crossed_rows = int((signed_gaps < 0).sum())
                        count_matches &= crossed_rows == int(contact[step_id]['n'])
                        if not start <= clocks[step_id] <= stop:
                            continue
                        gas0, geometry0, full0, gas_mid, geometry_mid, full_mid = data
                        stage_data = torch.cat((gas0, full0-gas0, full0, gas_mid, full_mid-gas_mid,
                                                full_mid, geometry0, geometry_mid,
                                                system.state.positions[indices],
                                                system.state.densities[indices, None]), dim=1)
                        if not torch.isfinite(stage_data).all():
                            raise ValueError(f'Nonfinite replay at step {step_id}')
                        for probe, uid, rho0, values in zip(probes, uids, old_rho, stage_data.tolist(), strict=True):
                            _, face, axis, sign, depth = probe
                            tangent = 1-axis
                            normal_tangent = [values[i+j] for i in range(0, 12, 2) for j in (axis, tangent)]
                            rho1 = values[20]
                            dlogrho = math.log(rho1 / rho0)
                            compression = -dt * (values[10] + values[11])
                            result_rows.append([step_id, clocks[step_id], dt, uid, face, depth,
                                                step_id < first_crossing, crossed_rows,
                                                1-sign*values[12+axis], 1-sign*values[15+axis],
                                                1-sign*values[18+axis], 1-abs(values[15+tangent]), values[17],
                                                rho0, rho1, dlogrho, *normal_tangent, compression,
                                                compression-dlogrho])
                    errors = []
                    for field in check_fields:
                        actual = getattr(system.state, field)
                        saved = getattr(expected.state, field)
                        errors.append(float((actual-saved).abs().max() / saved.abs().max().clamp_min(1)))
                    valid = count_matches and gap_error <= tol and all(error <= tol for error in errors)
                    intervals += 1
                    failed += not valid
                    written += len(result_rows)
                    writer.writerows(row + [end, valid, gap_error, count_matches, *errors] for row in result_rows)
                    if intervals % 20 == 1 or not valid:
                        print(f'End step {end}, t={clocks[end]:.9f}, '
                              f'checkpoint {"valid" if valid else "failed"}, '
                              f'max scaled field error {max(errors):.3g}, '
                              f'elapsed {time.monotonic()-started:.1f}s', flush=True)
        finally:
            monitor.free_tool_id(4)
    print(f'Wrote {written} rows across {intervals} intervals. '
          f'{failed} intervals failed the checkpoint comparison.', flush=True)
    if failed:
        raise SystemExit('Only rows with checkpointValid=True passed the archive comparison.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=float, default=0.70)
    parser.add_argument('--stop', type=float, default=0.79)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    bootstrap(precision='float32')
    replay(args.run, args.output, args.start, args.stop, args.device)
