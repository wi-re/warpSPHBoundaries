"""Observe the production t=0 RHS gas and wall forces on registered sodCylinder."""

import argparse
import csv
import json
from pathlib import Path
from dataclasses import replace

from warpSPHBootstrap import bootstrap


def observe(scheme):
    import torch
    from warpSPH.cases.compressibleWalls.sodCylinder import sodCylinderCase as case, _geometry
    from warpSPH.modules.compressibleWall import crkTraction
    from warpSPH.modules.meshless import walls
    from warpSPH.rigidBody import BodyLoadChannel
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    spec = CaseSpec(scheme=scheme, params=dict(case.params, wallRepresentation='reflected'), **case.defaults)
    meshless = scheme in ('MFM', 'MFV')
    opts = dict(schemeOverrides={'order': 2, 'closure': 'none'}) if meshless else dict(supportMode='KernelMeanSymmetric')
    ctx = prepareContext(case, spec.merged(device='cpu', precision='float64', execution='eager', **opts))
    system = case.buildSystem(ctx)
    _requireElementBodies(ctx, system)
    _requireElementTerms(ctx, system)
    dt = ctx.config.dt
    config = dict(config=ctx.config, schemeConfig=ctx.schemeConfig)
    if meshless:
        temporal = ctx.integrator.temporal
        weights = (1.,) if temporal == 'hancock' else (.5, .5)
        stage_dt = dt if temporal == 'hancock' else 0.
        config.update(conservedIntegration=True, temporalScheme=temporal)
    else:
        weights = tuple(map(float, ctx.integrator.function.butcherTableau.b))
        stage_dt = dt
    initializeSystem(system, dt, stageWeights=weights, **config)
    stage = system.initializeNewState(**config)
    stage.t = system.t
    update, (_, gas_state, boundary, loads) = evaluate_stage(
        0, system, stage, stage_dt, ctx.stepFunction, stageIndex=0, **config)
    if boundary.status.any().item() or float(stage.t) != 0:
        raise RuntimeError('Expected a valid initial stage')
    if meshless:
        stage_ctx = stage.meshlessContext
        mass = stage_ctx.Q[:, 0]
        pressure, density = stage_ctx.P, stage_ctx.rho
        support = stage_ctx.geom.particles.supports
        gas_face, _ = stage_ctx.geom.residual()
        total = update.dQdt[:, 1:-1]
        gas = stage_ctx.rates(ctx.schemeConfig.massFluxLimit)[:, 1:-1]
        wall, _, _, replay_loads = walls.meshlessWallRates(
            stage, ctx.config, ctx.schemeConfig, stage.meshlessWallContinuation, None,
            density=density, pressure=pressure, velocity=stage_ctx.vel,
            supports=support, internalEnergy=stage_ctx.u)
        torch.testing.assert_close(gas + wall, total, atol=2e-15, rtol=1e-13)
        split_error = (gas + wall - total).abs().max().item()
        method = 'Stage total checked against independent gas and wall replay'
    else:
        mass, pressure, density = gas_state.masses, gas_state.pressures, gas_state.densities
        support = gas_state.supports
        gas_face = gas_state.positions.new_full(gas_state.positions.shape, float('nan'))
        total = mass[:, None] * update.dvdt
        traction_stage = replace(stage, state=gas_state, boundaryAdjacency=boundary)
        acceleration, _, _, _, replay_loads = crkTraction.evaluateWallTraction(
            traction_stage, ctx.config, ctx.schemeConfig, None, None)
        wall = mass[:, None] * acceleration
        gas = total - wall
        split_error = None
        method = 'Gas inferred from stage total minus shared wall traction replay'
    load_channel = BodyLoadChannel.pressure
    torch.testing.assert_close(loads.bodies[:, load_channel], replay_loads.bodies[:, load_channel],
                               atol=2e-15, rtol=1e-13)

    lower, upper, center, radius = _geometry(ctx)
    x, y = gas_state.positions.T
    dx = ctx.config.dx
    jump = 0.3*ctx.spec.L
    gap = torch.minimum(y - lower[1], upper[1] - y)
    disc = torch.linalg.vector_norm(gas_state.positions - x.new_tensor(center), dim=1) - radius
    margin = 2 * support.max()
    isolated_sides = (x > lower[0] + margin) & (x < upper[0] - margin) & (disc > margin)
    near_wall = gap < support
    # Positive transverse force points toward the closest sidewall.
    normal = y.sign()
    gas_n, wall_n, total_n = [force[:, 1]*normal for force in (gas, wall, total)]
    residual = gas_face[:, 1]*normal
    layer = (gap / dx).floor().to(torch.int32)
    region = {
        'left_uniform': isolated_sides & near_wall & (x < jump - margin),
        'right_uniform': isolated_sides & near_wall & (x > jump + margin),
        'near_jump': isolated_sides & near_wall & ((x - jump).abs() < support),
    }
    if any(not select.any().item() for select in region.values()):
        raise RuntimeError('Some requested regions are empty')
    labels = torch.zeros_like(layer)
    for idx, select in enumerate(region.values(), 1):
        labels[select] = idx

    fields = dict(uid=gas_state.UIDs, region=labels, layer=layer, x=x, y=y,
                  wall_gap=gap, disc_gap=disc, support=support, mass=mass,
                  p=pressure, rho=density,
                  gas_Fn=gas_n, wall_Fn=wall_n, total_Fn=total_n,
                  gas_an=gas_n/mass, wall_an=wall_n/mass, total_an=total_n/mass,
                  gas_normal_face_sum=residual,
                  gas_force_plus_p_face=gas_n + pressure*residual,
                  wall_normal_face=-wall_n/pressure,
                  unmatched_normal_face=residual-wall_n/pressure)

    def stats(mask):
        selected = {key: values[mask] for key, values in fields.items()}
        keys = ('p', 'rho', 'gas_Fn', 'wall_Fn', 'total_Fn', 'gas_an', 'wall_an', 'total_an',
                'gas_normal_face_sum', 'wall_normal_face', 'unmatched_normal_face', 'gas_force_plus_p_face')
        return dict(rows=int(mask.sum()), **{
            key: dict(min=values.min().item(), max=values.max().item(), mean=values.mean().item(),
                      max_abs=values.abs().max().item()) for key in keys
            if (values := selected[key]).numel() and torch.isfinite(values).all()
        })

    def selected_row(index):
        return {name: (field[index].item() if torch.isfinite(field[index]).item() else None)
                for name, field in fields.items()}

    # Pick the first low-pressure row beside the bottom of the diaphragm.
    corner = ((x > jump) & (x < jump + dx) & (y < 0) & (layer == 0)).nonzero().flatten()
    interior = isolated_sides & ((x - jump).abs() < support) & (gap > margin)
    near_jump = region['near_jump']
    extreme = torch.where(near_jump, fields['total_an'].abs(), -1).argmax().item()
    summary = dict(scheme=scheme, nx=ctx.spec.nx, dx=dx, n_h=ctx.spec.n_h, count=len(x),
                   stage_dt=float(stage_dt), support_min=support.min().item(), support_max=support.max().item(),
                   wall_faces_y=[lower[1], upper[1]], jump_x=jump, disc_center=center, disc_radius=radius,
                   exclusion_margin=margin.item(), labels={name: i for i, name in enumerate(region, 1)},
                   load=loads.bodies[:, load_channel].tolist(),
                   force_split_method=method, max_force_split_error=split_error,
                   regions={name: {'all': stats(select), 'layers': {
                       int(n): stats(select & (layer == n)) for n in layer[select].unique().tolist()}}
                            for name, select in region.items()},
                   first_downstream_row=selected_row(corner.item()),
                   interior_jump=stats(interior),
                   maximum_jump_transverse_acceleration=selected_row(extreme))
    return summary, fields


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scheme', required=True, choices=('MFM', 'MFV', 'CRKSPH'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    bootstrap(precision='float64', setArchList=False)
    summary, fields = observe(args.scheme)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/f'{args.scheme}-t0-summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with (args.output/f'{args.scheme}-t0-rows.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(zip(*(field.tolist() for field in fields.values()), strict=True))
    for region, summary in summary['regions'].items():
        print(args.scheme, region, summary['all']['rows'], summary['all']['total_an'])
