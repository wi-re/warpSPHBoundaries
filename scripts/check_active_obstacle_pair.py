"""Compare the registered sampled and element obstacle runs at their case resolution."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
import warp as wp
from warpSPH.cases import importCase
from warpSPH.cases.common.weaklyCompressible import shapeArgs, shapeSdf
from warpSPH.cases.wallBounded.obstaclePair import _attachElementObstacles, obstacleGeometry
from warpSPH.geometry import getSDF
from warpSPH.modules.momentum.elementWall import continuityWallRate
from warpSPH.modules.pressure import computePressureForceSurfaceAware
from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
from warpSPH.modules.shifting.transport import shiftTransport
from warpSPH.rigidBody.elements import buildBoundaryAdjacency
from warpSPH.rigidBody.loads import BodyLoadChannel
from warpSPH.runner import RunConfiguration, run
from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs
from warpSPHCore import GradientScheme, OperationDirection, OperationProperties, SupportScheme, WarpOperation, warpOperation
from warpSPHCore.math import periodic_difference
from warpSPHCore.wp_type_config import scalar_t


def measure(variant, mode, t_limit, output, *, target_dt=None, sound_speed=None, shifting=True,
            frame_stride=0, continuity_uids=None, wall_probe_steps=()):
    case = importCase('obstaclePair')
    precision = 'float64' if scalar_t == wp.float64 else 'float32'
    controls = {} if target_dt is None else {'targetDt': target_dt, 'soundSpeed': sound_speed}
    spec = RunConfiguration(case=case.name, variant=variant,
                            solver={'mdbcNoPenShiftMode': mode}).resolve(case).merged(params=controls)
    histories = []
    shapes = []
    stages = []
    loads = None
    before_shift = None
    first_crossing = None
    tracked = None
    track_ids = [] if continuity_uids is None else continuity_uids
    frames = output / 'frames'
    if frame_stride:
        frames.mkdir(exist_ok=True)

    def initial_conditions(ctx, system):
        nonlocal tracked
        case.initialConditions(ctx, system)
        if not shifting:
            ctx.schemeConfig.shiftProperties.active = False
        particles = system.state
        if track_ids:
            tracked = torch.stack([(particles.UIDs == uid).nonzero().flatten()[0] for uid in track_ids])
        for name, size, centre in obstacleGeometry(ctx):
            args = shapeArgs(name, size)
            device_args = [particles.positions.new_tensor(value) for value in args]
            shapes.append((getSDF(name)['function'], device_args, particles.positions.new_tensor(centre),
                           shapeSdf(name, args=args)))

    def observe_rhs(frame, event, result):
        nonlocal loads, before_shift
        if event != 'return' or result is None:
            return
        if frame.f_code is _deltaSPH_rhs.__code__:
            loads = result[-1].bodies
            if first_crossing is None or continuity_uids is not None:
                fields = frame.f_locals
                stages.append({name: fields[name] for name in (
                    'currentState', 'dvdt_pressure', 'wallPressure', 'dvdt_diss', 'wallViscosity',
                    'dvdt_forcing', 'drhodt', 'drhodt_diss', 'wallRate', 'adjacency')})
        elif frame.f_code is shiftTransport.__code__ and first_crossing is None:
            before_shift = frame.f_locals['self'].state.positions.clone()

    def body_gaps(x, domain):
        extent = domain.max - domain.min
        return torch.stack([sdf(periodic_difference(x, centre, domain.periodic, extent), *args)
                            for sdf, args, centre, _ in shapes], dim=1)

    def body_normals(x, domain, closest):
        extent = domain.max - domain.min
        with torch.enable_grad():
            normals = torch.stack([sdf(periodic_difference(x, centre, domain.periodic, extent))[1]
                                   for _, _, centre, sdf in shapes], dim=1)
        return normals[torch.arange(len(x), device=x.device), closest]

    def crossing_details(particles, config, scheme, rows, closest):
        domain = config.domain
        normals = body_normals(particles.positions[rows], domain, closest)
        pre_gap = body_gaps(before_shift[rows], domain).amin(dim=1)
        samples = []

        def outward(field):
            return (field[rows] * normals).sum(dim=1)

        for stage in stages:
            state = stage['currentState']
            sample = dict(positions=state.positions[rows].tolist(), supports=state.supports[rows].tolist(),
                          gap=body_gaps(state.positions[rows], domain).amin(dim=1).tolist(),
                          density=state.densities[rows].tolist(),
                          pressure=state.pressures[rows].tolist(),
                          continuityRate=stage['drhodt'][rows].tolist(),
                          densityDiffusionRate=stage['drhodt_diss'][rows].tolist(),
                          outwardVelocity=outward(state.velocities).tolist())
            if stage['wallRate'] is not None:
                sample['wallContinuityRate'] = stage['wallRate'][rows].tolist()
            for name, label in (('dvdt_pressure', 'pressureAcceleration'), ('wallPressure', 'wallPressureAcceleration'),
                                ('dvdt_diss', 'viscousAcceleration'), ('wallViscosity', 'wallViscousAcceleration'),
                                ('dvdt_forcing', 'forcingAcceleration')):
                field = stage[name]
                if field is not None:
                    sample[label] = outward(field).tolist()
            # Freeze densities and positions and apply unit pressure to the
            # actual stencil. A constant offset contributes only on the sum
            # branch of the live Antuono pair law.
            frozen = replace(state, pressures=torch.ones_like(state.pressures))
            unit = computePressureForceSurfaceAware(frozen, config, scheme, stage['adjacency'])
            if stage['wallPressure'] is not None:
                boundary = buildBoundaryAdjacency(frozen, domain, verletScale=config.verletScale)
                unit = unit + pressureWallAcceleration(boundary, frozen, config, scheme,
                                                       torch.zeros_like(frozen.positions))
            pressure = state.pressures[rows]
            offset = outward(unit) * torch.where((pressure >= 0) | (state.surfaceIndicators[rows] == 1),
                                                pressure, torch.zeros_like(pressure))
            sample['pressureOffsetAcceleration'] = offset.tolist()
            sample['pressureVariationAcceleration'] = (outward(stage['dvdt_pressure']) - offset).tolist()
            samples.append(sample)
        return dict(gapBeforeShift=pre_gap.tolist(), stages=samples)

    def save_frame(label, particles, step):
        fields = {name: getattr(particles, name).detach().cpu()
                  for name in ('positions', 'velocities', 'densities', 'kinds', 'UIDs')}
        torch.save(dict(step=step, **fields), output / f'{label}.pt')

    def continuity_details(ctx, particles, fluid, step):
        midpoint = stages[-1]
        state = midpoint['currentState']
        total, diffusion = midpoint['drhodt'], midpoint['drhodt_diss']
        wall = midpoint['wallRate']
        if wall is None:
            props = OperationProperties(kernel=ctx.config.kernel, operation=WarpOperation.Divergence,
                                        supportMode=SupportScheme.SuperSymmetric,
                                        operationMode=OperationDirection.BoundaryToFluid,
                                        gradientMode=GradientScheme.Difference)

            def sampled_wall(velocity):
                return -state.densities * warpOperation(state, props, queryValues=velocity,
                                                        domain=ctx.config.domain, adjacency=midpoint['adjacency'],
                                                        consistentDivergence=False)

            wall = sampled_wall(state.velocities)
        rates = torch.stack((total - wall, wall, diffusion, total + diffusion), dim=1).double()
        detail = dict(continuityMean=rates[fluid].mean(dim=0).tolist(), densityTimestep=float(ctx.config.dt))
        if tracked is not None:
            detail['trackedDensity'] = particles.densities[tracked].tolist()
            detail['trackedGap'] = body_gaps(particles.positions[tracked], ctx.config.domain).amin(dim=1).tolist()
            detail['trackedRates'] = rates[tracked].tolist()
        if midpoint['wallRate'] is None and step in wall_probe_steps:
            # Compare just the wall quadrature on this sampled trajectory's
            # frozen midpoint. Both operators see the same real fluid field.
            probe = _attachElementObstacles(ctx, state)
            boundary = buildBoundaryAdjacency(probe, ctx.config.domain, verletScale=ctx.config.verletScale)
            element = continuityWallRate(boundary, probe, ctx.config.domain, ctx.config.kernel)
            detail['matchedWallMean'] = torch.stack((wall[fluid], element[fluid]), dim=1).double().mean(0).tolist()
            if tracked is not None:
                detail['matchedWall'] = torch.stack((wall[tracked], element[tracked]), dim=1).tolist()
                domain = ctx.config.domain
                x = state.positions[tracked]
                normals = body_normals(x, domain, body_gaps(x, domain).argmin(dim=1))
                normal_velocity = state.velocities.clone()
                normal_velocity[tracked] = (normal_velocity[tracked] * normals).sum(dim=1, keepdim=True) * normals
                element_normal = continuityWallRate(boundary, replace(probe, velocities=normal_velocity),
                                                    domain, ctx.config.kernel)
                detail['matchedNormalOnly'] = torch.stack((sampled_wall(normal_velocity)[tracked],
                                                          element_normal[tracked]), dim=1).tolist()
                detail['sampledWallMaxSpeed'] = state.velocities[state.kinds == 1].norm(dim=1).max().item()
        return detail

    def post_step(ctx, system, step):
        nonlocal first_crossing
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        particles = system.state
        fluid = particles.kinds == 0
        x = particles.positions[fluid]
        domain = ctx.config.domain
        gaps = body_gaps(x, domain)
        gap = gaps.amin(dim=1)
        inside = gap < 0
        pressure = loads[:, BodyLoadChannel.pressure, :2]
        viscous = loads[:, BodyLoadChannel.viscous, :2]
        observations = torch.cat((torch.stack((inside.sum(), gap.amin(), particles.densities[fluid].mean())),
                                  pressure.flatten(), viscous.flatten())).detach().cpu().tolist()
        count, minimum_gap, mean_density, *reaction = observations
        row = dict(step=step + 1, inside=int(count), minGap=minimum_gap, meanDensity=mean_density,
                   pressureReaction=[reaction[:2], reaction[2:4]], viscousReaction=[reaction[4:6], reaction[6:8]])
        if continuity_uids is not None:
            row.update(continuity_details(ctx, particles, fluid, step + 1))
        histories.append(row)
        if count and first_crossing is None:
            rows = fluid.nonzero().flatten()[inside]
            first_crossing = dict(row, uids=particles.UIDs[rows].tolist(),
                                  **crossing_details(particles, ctx.config, ctx.schemeConfig,
                                                     rows, gaps[inside].argmin(dim=1)))
            save_frame('first-crossing', particles, step + 1)
            print(f'{variant} {mode}: first accepted crossing at step {step + 1}, '
                  f'{int(count)} rows, min gap {minimum_gap:.6g}', flush=True)
        if frame_stride and (step == 0 or (step + 1) % frame_stride == 0 or 170 <= step + 1 <= 220):
            fields = {name: getattr(particles, name)[fluid].detach().cpu()
                      for name in ('positions', 'velocities', 'densities')}
            fields['inside'] = inside.detach().cpu()
            torch.save(dict(step=step + 1, **fields), frames / f'{step + 1:06d}.pt')
        stages.clear()

    previous = sys.getprofile()
    sys.setprofile(observe_rhs)
    try:
        result = run(replace(case, initialConditions=initial_conditions, postStep=post_step), spec,
                     device='cuda:0', precision=precision, tLimit=t_limit, cudaGraph=False,
                     plot=False, video=False, store=False, show=False, progress=False, quiet=True)
    finally:
        sys.setprofile(previous)

    save_frame('final', result.state.state, result.nSteps)
    trajectory = [dict(record, **observed) for observed, record in zip(histories, result.trajectory[1:], strict=True)]
    if first_crossing is not None:
        first_crossing['t'] = trajectory[first_crossing['step'] - 1]['t']
    summary = dict(variant=variant, mode=mode, precision=precision, nx=result.ctx.spec.nx,
                   shifting=shifting,
                   continuityUIDs=track_ids,
                   targetDt=result.ctx.spec.param('targetDt'),
                   c0=result.ctx.schemeConfig.fluid.fixedSoundSpeed, dx=result.ctx.config.dx,
                   steps=result.nSteps, diverged=result.diverged, stopReason=result.stopReason,
                   firstCrossing=first_crossing, last=trajectory[-1],
                   maxInside=max(row['inside'] for row in trajectory),
                   impulseSteps=sum(row.get('nopenshiftNActive', 0) > 0 for row in trajectory),
                   maxImpulse=max(row.get('nopenshiftMagMax', 0) for row in trajectory))
    (output / 'trajectory.json').write_text(json.dumps(trajectory, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('default', 'circleBox', 'elementDiscs', 'elementCircleBox'))
    parser.add_argument('--impulse', choices=('off', 'impulse'), default='off')
    parser.add_argument('--t-limit', type=float, default=2.0)
    parser.add_argument('--target-dt', type=float)
    parser.add_argument('--sound-speed', type=float)
    parser.add_argument('--no-shifting', action='store_true')
    parser.add_argument('--frame-stride', type=int, default=0)
    parser.add_argument('--continuity-uids', nargs='*', type=int)
    parser.add_argument('--wall-probe-steps', nargs='*', type=int, default=())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.target_dt is None) != (args.sound_speed is None):
        parser.error('--target-dt and --sound-speed must be supplied together')
    args.output.mkdir(parents=True, exist_ok=True)
    measure(args.variant, args.impulse, args.t_limit, args.output,
            target_dt=args.target_dt, sound_speed=args.sound_speed, shifting=not args.no_shifting,
            frame_stride=args.frame_stride, continuity_uids=args.continuity_uids,
            wall_probe_steps=args.wall_probe_steps)


if __name__ == '__main__':
    main()
