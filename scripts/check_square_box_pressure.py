"""Run the closed square tank and concentric square obstacle from uniform density."""
import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import boundaryRegion, buildRegionSystem, shapeSdf
from warpSPH.cases.freeSurface.dambreak import prepareRegions
from warpSPH.configurations.region import BCType, RegionType
from warpSPH.runner import run
from warpSPHCore import ParticleType

from warpSPHCases.tank import fixed_tank_walls, rectangular_wall, tank_geometry
from check_mirrored_hydrostatic_tank import tank_case


def build(ctx, *, analytic):
    regions = prepareRegions(ctx)
    tank = ctx.scratch['interiorDomain']
    # Offset each face by an integer number of cells from its aligned outer face.
    inset = 3 * ctx.spec.nx // 8 * ctx.config.dx
    lo, hi = tank.min + inset, tank.max - inset
    ctx.scratch['squareBounds'] = lo, hi
    sdf = shapeSdf('box', (hi - lo) / 2, offset=(lo + hi) / 2)
    if not analytic:
        return buildRegionSystem(ctx, [*regions, boundaryRegion(ctx, sdf, BCType.noSlip)])
    fluid, = (region for region in regions if region.type == RegionType.Fluid)
    system = buildRegionSystem(ctx, [fluid], solidSdfs=[sdf])
    bottom_right = torch.stack((hi[0], lo[1]))
    obstacle = rectangular_wall(lo, bottom_right, hi - bottom_right, 1)
    system.state = fixed_tank_walls(system.state, [*tank_geometry(ctx, True), obstacle])
    return system


def measure_stage(ctx, result):
    update, _, state = result[:3]
    fluid = state.kinds == ParticleType.Fluid.value
    xy = state.positions[fluid]
    dx = ctx.config.dx
    tank = ctx.scratch['interiorDomain']
    lo, hi = ctx.scratch['squareBounds']
    a = update.dvdt[fluid]
    p = state.pressures[fluid]
    assert state.velocities[fluid].count_nonzero() == 0
    assert p.min() == p.max()
    # Verify every fluid lattice site in the square annulus is present exactly once.
    indices = (xy - tank.min) / dx - .5
    torch.testing.assert_close(indices, indices.round(), rtol=0, atol=1.e-4)
    n, m = (round(float(span[0]) / dx) for span in (tank.max - tank.min, hi - lo))
    assert (indices >= 0).all() and (indices < n).all()
    assert ((xy < lo) | (xy > hi)).any(dim=1).all()
    assert xy.unique(dim=0).shape[0] == len(xy) == n * n - m * m
    fields = dict(fluid_count=len(xy), outer_cells=n, obstacle_cells=m, dx=dx,
                  support=float(state.supports[fluid][0]), pressure=float(p[0]),
                  sound_speed=float(ctx.schemeConfig.fluid.fixedSoundSpeed),
                  mass_per_cell=float(state.masses[fluid][0]), active_shifting=ctx.schemeConfig.shiftProperties.active,
                  fluid_position_hash=sha256(xy.cpu().contiguous().numpy().tobytes()).hexdigest(),
                  first_peak_acceleration=float(a.norm(dim=1).max()), faces={})
    if len(result) > 5 and result[5] is not None:
        wall = result[5][fluid]
    else:
        wall = None
    for name, lower, upper, sign in [('box', tank.min, tank.max, 1), ('obstacle', lo, hi, -1)]:
        for axis, neg, pos in [(0, 'left', 'right'), (1, 'bottom', 'top')]:
            for face, bound, inward in [(neg, lower, sign), (pos, upper, -sign)]:
                other = 1 - axis
                distance = (xy[:, axis] - bound[axis]) * inward
                # First fluid row, omitting any particle within a support radius of a corner.
                mask = ((distance - .5 * dx).abs() < .001 * dx) & (
                    xy[:, other] - lower[other] > state.supports[fluid]) & (
                    upper[other] - xy[:, other] > state.supports[fluid])
                normal = a[mask, axis] * inward
                f = dict(count=int(mask.sum()), normal_mean=float(normal.mean()),
                         normal_min=float(normal.min()), normal_max=float(normal.max()))
                if wall is not None:
                    f['wall_normal_mean'] = float((wall[mask, axis] * inward).mean())
                fields['faces'][f'{name}_{face}'] = f
    # The diagonally adjacent fluid site has different surroundings at the
    # concave box corner and the convex obstacle corner.
    for name, target in [('box_corner', tank.min + .5 * dx), ('obstacle_corner', lo - .5 * dx)]:
        at_corner = ((xy - target).abs() < .001 * dx).all(dim=1)
        corner, = a[at_corner].tolist()
        fields[name] = corner
    return fields


def experiment(root, layout, ratio, duration, video, shifting, speed_max=.025):
    out = root / f'{layout}-{ratio:g}'
    out.mkdir(parents=True, exist_ok=True)
    case, spec = tank_case(out, shifting=shifting)
    analytic = layout == 'analytic'
    first = {}

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        state = system.state
        state.densities.fill_(ratio * ctx.schemeConfig.fluid.restDensity)
        # Keep the original cell volume m/rho while changing the uniform density.
        state.masses.mul_(ratio)
        fluid = state.kinds == ParticleType.Fluid.value
        order = state.UIDs[fluid].argsort()
        ctx.scratch['initialFluid'] = state.positions[fluid][order].clone()
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            if not first:
                first.update(measure_stage(ctx, result))
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

    def diagnostics(ctx, system):
        state = system.state
        fluid = state.kinds == ParticleType.Fluid.value
        xy = state.positions[fluid]
        order = state.UIDs[fluid].argsort()
        displacement = (xy[order] - ctx.scratch['initialFluid']).norm(dim=1) / ctx.config.dx
        speed = state.velocities[fluid].norm(dim=1)
        lo, hi = ctx.scratch['squareBounds']
        tank = ctx.scratch['interiorDomain']
        inside = ((xy < tank.min) | (xy > tank.max)).any(dim=1) | ((xy > lo) & (xy < hi)).all(dim=1)
        return dict(peak_speed=float(speed.max()), rms_speed=float(speed.square().mean().sqrt()),
                    peak_displacement_dx=float(displacement.max()), inside=int(inside.sum()))

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm',
                                      vMin=0., vMax=speed_max)], figsize=(8, 8))
    spec = spec.merged(nx=64, L=1., kernel='Wendland4', nSteps=None, tLimit=duration,
                       params=dict(W=1., fillRatio=1., semiPeriodic=False, disableGravity=True,
                                   hydrostaticInit=False, referenceVelocity=1.),
                       schemeOverrides=dict(pressureForceTerm='nonConservative', elementMirrorPressure=analytic,
                                            mdbcNoPenShiftMode='impulse'),
                       progress=False, plot=video, video=video, plotBackend='vispy', plotInterval=5,
                       exportRoot=str(out))
    result = run(replace(case, buildSystem=partial(build, analytic=analytic), initialConditions=initialize,
                         diagnostics=diagnostics, setupPlot=plot, updatePlot=update), spec)
    rows = result.trajectory
    maxima = {key: max(row[key] for row in rows)
              for key in ('peak_speed', 'rms_speed', 'peak_displacement_dx', 'inside')}
    summary = dict(first=first, last=rows[-1], maximum=maxima,
                   diverged=result.diverged, stop=result.stopReason, steps=result.nSteps, video=result.videoPath)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'trajectory.json').write_text(json.dumps(rows))
    if result.diverged or rows[-1]['t'] < duration - 1.e-6:
        raise RuntimeError(f"{layout} at {ratio:g} rho0 stopped at {rows[-1]['t']}: {result.stopReason}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/square-box-pressure'))
    parser.add_argument('--until', type=float, default=.5)
    parser.add_argument('--density-ratios', nargs='+', type=float, default=[1., 1.01],
                        help='Initial densities as multiples of the rest density.')
    parser.add_argument('--speed-max', type=float, default=.025, help='Upper limit of the video speed scale in m/s.')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--no-shifting', action='store_true',
                        help='Repeat with particle shifting disabled. Keep the wall contact impulse.')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.no_shifting:
        root = root / 'without-shifting'
    hashes = set()
    for ratio in args.density_ratios:
        for layout in ('sampled', 'analytic'):
            summary = experiment(root, layout, ratio, args.until, not args.no_video, not args.no_shifting, args.speed_max)
            hashes.add(summary['first']['fluid_position_hash'])
            print(layout, ratio, summary['last'], flush=True)
    assert len(hashes) == 1, 'Initial fluid lattices differ'


if __name__ == '__main__':
    main()
