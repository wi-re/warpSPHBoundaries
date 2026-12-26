"""Split the measured impulse before the periodic Sod front, one archived step at a time.

Use the registered sod2d probe with every accepted state exported. Rerun each
interval independently through the normal integrator. The alternative spatial
orders below are evaluated only at the actual stage states and never advanced.
"""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

from warpSPHBootstrap import bootstrap


def replay(folder):
    import torch
    from warpSPH.cases.compressible.sodND import sod2dCase
    from warpSPH.caseUtils.meshless import buildMeshlessState
    from warpSPH.io.importIO import loadTrajectory, loadTrajectoryFrame
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.systems.compressibleMonaghan import CompressibleState, CompressibleSystem
    from report_crk_live import MESHLESS_INTEGRATORS, planar_frame_mass
    from report_crk_sod_cylinder import SHOCK_SPEED
    from report_reflected_sod_cylinder import SOD_FIELDS

    manifest = json.loads((folder / 'resolved.json').read_text())
    spec = CaseSpec(**manifest['spec'])
    if (manifest['case'] != 'sod2d' or spec.scheme not in MESHLESS_INTEGRATORS or not spec.periodic
            or spec.params['equalMass'] or spec.precision != 'float32' or spec.particleOrder != 'input'
            or tuple(spec.params[k] for k in SOD_FIELDS) != (1.4, 1., 1., 0., .125, .1, 0.)
            or manifest['integrator']['name'] != MESHLESS_INTEGRATORS[spec.scheme]):
        raise ValueError('Expected the periodic equal-spacing FP32 double Sod control')
    ctx = prepareContext(sod2dCase, spec.merged(device='cpu', quiet=True))
    base = sod2dCase.buildSystem(ctx)
    cfg = ctx.schemeConfig
    if (cfg.order != 2 or cfg.closure != 'none' or cfg.faceGuard or cfg.materials is not None
            or any(value != manifest['solverConfig'][k] for k, value in asdict(cfg).items()
                   if k in manifest['solverConfig'])):
        raise ValueError('Need the second-order single-gas scheme with unprojected faces')
    dx = ctx.config.dx
    x0 = base.state.positions[:, 0]
    # Follow whole transverse columns so the estimate does not select an extreme row.
    offset = (x0 - spec.L/4)/dx
    columns = torch.arange(16.5, 23., dtype=x0.dtype)
    ids = torch.stack([torch.where(abs(offset-col) < .25)[0] for col in columns])
    if ids.shape[1] != spec.params['transverseSpacings']:
        raise ValueError('Incomplete transverse columns')
    with (folder/'accepted.csv').open(newline='') as stream:
        times = [float(r['t']) for r in csv.DictReader(stream)]
    path, = folder.glob('*/trajectory.h5')
    archive, meta = loadTrajectory(path.parent, 'cpu', SimulationSystem=CompressibleSystem,
                                   SimulationState=CompressibleState, extraFields=('supports', 'internalEnergies'))
    initial_mass = base.state.masses.numpy()
    measures = []
    errors = {}
    with archive:
        keys = meta['frameKeys']
        if (len(keys)+1 != len(times) or times[0] != 0 or times[-1] < .13
                or not torch.equal(torch.as_tensor(archive['combinedPositions'][:]), base.state.positions)
                or not torch.equal(meta['static']['UIDs'], base.state.UIDs)
                or not torch.equal(meta['static']['masses'], base.state.masses)):
            raise ValueError('Need a matching, complete archive with every accepted step')
        for j, (key, next_key) in enumerate(zip(keys, keys[1:])):
            t, end = times[j+1:j+3]
            if end < .045 or t > .13:
                continue
            if float(archive['times'][next_key][0]) != end or end <= t:
                raise ValueError('Nonconsecutive timestamps')
            loaded, saved_t = loadTrajectoryFrame(archive, meta, j, gamma=cfg.gamma)
            if saved_t != t:
                raise ValueError('Frame and accepted clock disagree')
            st = loaded.state
            mass = torch.as_tensor(planar_frame_mass(archive, key, initial_mass, spec.scheme), dtype=x0.dtype)
            state = buildMeshlessState(st.positions, st.supports, mass, st.densities, st.velocities,
                                       st.pressures, cfg.gamma, st.kinds, st.materials, st.UIDs)
            system = replace(base, state=state, t=x0.new_tensor(t))
            ctx.config.dt = dt = x0.new_tensor(end-t)
            vx = st.velocities[:, 0]
            stages = []
            ambient = []

            def observe(stage, prediction_dt, **kwargs):
                result = ctx.stepFunction(stage, prediction_dt, **kwargs)
                sc = stage.meshlessContext
                actual = result[0].dQdt
                faces, _ = sc.geom.residual()
                pressure = -sc.P * faces[:, 0]
                # Run the complete flux on this same geometry with constant
                # primitives. This never feeds a modified rate to the driver.
                rest = replace(sc, P=torch.full_like(sc.P, spec.params['right_pressure']),
                               rho=torch.full_like(sc.rho, spec.params['right_rho']),
                               vel=torch.zeros_like(sc.vel))
                uniform = rest.rates(cfg.massFluxLimit)
                ambient.append(uniform[:, 1])
                check = (uniform[:, 1] + rest.P * faces[:, 0]).abs().amax()
                errors['uniform_force'] = max(errors.get('uniform_force', 0.), float(check))
                if not torch.isfinite(uniform).all() or uniform[:, 0].any():
                    raise ValueError('Invalid uniform state or unexpected mass flux at rest')
                first = replace(sc, schemeConfig=replace(cfg, order=1)).rates(0., dt=0.)
                spatial = sc.rates(0., dt=0.)
                predicted = sc.rates(0.) if cfg.mode == 'MFV' else spatial

                def impulse(rate):
                    return rate[:, 1] - vx * rate[:, 0]

                stages.append(torch.stack([pressure, impulse(first) - pressure,
                                           impulse(spatial) - impulse(first),
                                           impulse(predicted) - impulse(spatial),
                                           impulse(actual) - impulse(predicted)], dim=1))
                return result

            step = ctx.integrator.function(state=system, f=observe, dt=dt, config=ctx.config, schemeConfig=cfg)
            if not step.step_status.successful or len(stages) != (2 if cfg.mode == 'MFM' else 1):
                raise RuntimeError(f'Unsuccessful interval at {t}')
            after = step.state.state
            parts = dt * torch.stack(stages).mean(0) / after.Q[:, :1]
            rest_dv = dt * torch.stack(ambient).mean(0) / after.Q[:, 0]
            next_mass = torch.as_tensor(planar_frame_mass(archive, next_key, initial_mass, spec.scheme), dtype=x0.dtype)
            saved_v = torch.as_tensor(archive['velocities'][next_key][:])
            for name, value, reference in [('velocity', after.velocities, saved_v),
                                           ('position', after.positions, torch.as_tensor(archive['positions'][next_key][:])),
                                           ('mass_relative', after.Q[:, 0] / next_mass, torch.ones_like(next_mass)),
                                           ('split', parts.sum(1), after.velocities[:, 0]-vx)]:
                error = float(abs(value-reference).max())
                errors[name] = max(errors.get(name, 0.), error)
                if not torch.isfinite(value-reference).all():
                    raise ValueError(f'Invalid replay at {t}')
            x_after = torch.as_tensor(archive["positions"][next_key][:, 0])
            for col, idx in zip(columns, ids, strict=True):
                z = (st.positions[idx, 0].mean() - spec.L/4 - SHOCK_SPEED*t)/dx
                next_x = x_after[idx].mean()
                end_z = (next_x - spec.L/4 - SHOCK_SPEED*end)/dx
                measures.append(dict(column=float(col), t=t, end=end, z=float(z),
                                     end_z=float(end_z), uniform=float(rest_dv[idx].mean()),
                                     start_v=float(vx[idx].mean()), end_v=float(saved_v[idx, 0].mean()),
                                     parts=parts[idx].mean(0).tolist()))
            if j % 40 == 0:
                print(cfg.mode, j, t, errors, flush=True)
    return dict(source=str(folder), scheme=cfg.mode, errors=errors, intervals=measures)


def summarize(result, output):
    """Accumulate the signed changes to each column's first pre-shock minimum."""
    import numpy as np
    from report_crk_sod_cylinder import plt

    names = ('geometry', 'first_order_remainder', 'spatial_reconstruction', 'prediction', 'mass_cap')
    summaries = []
    fig, (trace, split) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout='constrained')
    for col in sorted({row['column'] for row in result['intervals']}):
        rows = [row for row in result['intervals'] if row['column'] == col and 0 < row['end_z'] <= 8]
        if not rows or rows[0]['z'] < 8 or rows[-1]['end_z'] > .2:
            raise ValueError(f'Incomplete crossing window for column {col}')
        stop = int(np.argmin([r['end_v'] for r in rows]))
        before = rows[:stop+1]
        parts = np.sum([r['parts'] for r in before], axis=0)
        observed = before[-1]['end_v'] - rows[0]['start_v']
        summaries.append(dict(column=col, start=rows[0]['t'], trough=before[-1]['end'],
                              offset_dx=before[-1]['end_z'], start_v=rows[0]['start_v'],
                              minimum_v=before[-1]['end_v'], measured_change=observed,
                              uniform=sum(r['uniform'] for r in before), residual=observed-float(parts.sum()),
                              **dict(zip(names, parts, strict=True))))
        z = [r['end_z'] for r in rows]
        line = [r['end_v'] for r in rows]
        uniform = np.cumsum([r['uniform'] for r in rows]) + rows[0]['start_v']
        geom = np.cumsum([r['parts'][0] for r in rows]) + rows[0]['start_v']
        for values, colour, style, label in (
            (line, '#141d31', '-', 'Saved gas velocity'),
            (geom, '#11777a', '--', 'Local pressure × face imbalance'),
            (uniform, '#cb552e', ':', 'Uniform gas on the same faces'),
        ):
            trace.plot(z, values, ls=style, color=colour, lw=1.8, alpha=.7, label=label if len(summaries)==1 else None)
    trace.set(xlim=(6, 1.5), ylim=(-.08, .04), xlabel='Distance ahead of exact shock / Δx',
              ylabel='Axial velocity', title='Seven columns as the shock approaches')
    trace.legend(fontsize=9, loc='upper left')
    labels = ['Face imbalance', 'First-order remainder', 'Reconstruction', 'Time prediction', 'Mass cap', 'Measured change']
    for i, key in enumerate((*names, 'measured_change')):
        data = [r[key] for r in summaries]
        split.barh(i, np.mean(data), color='#141d31' if i == 5 else '#11777a' if i == 0 else '#6586ad')
        split.scatter(data, np.full(len(data), i), color='#141d31', s=8, zorder=3)
    split.set(yticks=range(len(labels)), yticklabels=labels, xlabel='Change in axial velocity',
              title='Contributions up to the velocity minimum')
    split.invert_yaxis()
    trace.axhline(0, color='0.5', lw=.8)
    split.axvline(0, color='0.5', lw=.8)
    for ax in (trace, split):
        ax.grid(alpha=.18)
    fig.suptitle(f"{result['scheme']}  ·  Backward motion ahead of the periodic shock", weight='bold')
    fig.savefig(output.with_suffix('.png'), dpi=165)
    plt.close(fig)
    result['part_names'] = names
    result['columns'] = summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bootstrap(precision='float32', setArchList=False)
    result = replay(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summarize(result, args.output)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['errors'])
