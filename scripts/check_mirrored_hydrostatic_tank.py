"""Compare open tanks with side walls or a horizontally periodic floor."""
import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.freeSurface.dambreak import prepareRegions
from warpSPH.configurations.region import BCType, RegionType
from warpSPH.configurations.rigidBody import RigidBody
from warpSPHCore import ParticleType
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.rigidBody import withRoster
from warpSPH.runner import run
from warpSPHBoundaries import fluxbridge as fb

from check_periodic_hydrostatic_tank import dambreakCase, tank_case


def filled_strip(start, end, outer_start, outer_end, segments, *, exposed_end=False):
    """Tile a wall strip and tag its inner and outer surfaces for signed contact."""
    t = torch.arange(segments + 1, device=start.device, dtype=start.dtype)[:, None] / segments
    inner = start + t * (end - start)
    outer = outer_start + t * (outer_end - outer_start)
    faces = torch.cat((torch.stack((inner[:-1], inner[1:], outer[:-1]), dim=1),
                       torch.stack((inner[1:], outer[1:], outer[:-1]), dim=1)))
    exposed = torch.full((2 * segments,), 1, dtype=torch.uint8, device=start.device)
    exposed[segments:] = 2  # inner AB on the first triangle, outer BC on the second
    if exposed_end:
        exposed[-1] |= 1  # inner-to-outer AB at the open rim
    return faces, exposed


def rectangular_wall(start, end, outward, segments):
    faces, exposed = filled_strip(start, end, start + outward, end + outward, segments, exposed_end=True)
    exposed[0] |= 4  # CA closes the other end of this independent rectangle.
    return fb.Discretization('triangles', faces, exposed_edges=exposed)


def tank_geometry(ctx, split_rectangles, *, width=None, height=None):
    interior = ctx.scratch['interiorDomain']
    lo, hi = interior.min, interior.max
    down = lo.new_tensor((0., -ctx.param('band') * ctx.config.dx))
    nx = round((ctx.param('W') if width is None else width) / (2 * ctx.config.dx))
    if ctx.param('semiPeriodic'):
        # Tile exactly one period, from seam to seam, without end caps or overlap.
        domain = ctx.config.domain
        start = torch.stack((domain.min[0], lo[1]))
        end = torch.stack((domain.max[0], lo[1]))
        faces, exposed = filled_strip(start, end, start + down, end + down, nx)
        return [fb.Discretization('triangles', faces, exposed_edges=exposed)]

    left = down.flip(0)
    bottom_right = torch.stack((hi[0], lo[1]))
    top_left = torch.stack((lo[0], hi[1]))
    ny = round((ctx.spec.L if height is None else height) / (2 * ctx.config.dx))
    if split_rectangles:
        return [rectangular_wall(lo + left, bottom_right - left, down, nx),
                rectangular_wall(lo, top_left, left, ny),
                rectangular_wall(bottom_right, hi, -left, ny),
                rectangular_wall(top_left + left, hi - left, -down, nx)]

    # The joined strips share their corner diagonals. Only the rims have exposed caps.
    outer_left = lo + left + down
    outer_right = bottom_right - left + down
    strips = (filled_strip(lo, bottom_right, outer_left, outer_right, nx),
              filled_strip(lo, top_left, outer_left, top_left + left, ny, exposed_end=True),
              filled_strip(bottom_right, hi, outer_right, hi - left, ny, exposed_end=True))
    faces, exposed = (torch.cat(parts) for parts in zip(*strips, strict=True))
    return [fb.Discretization('triangles', faces, exposed_edges=exposed)]


def tank_system(ctx, *, split_rectangles=False, walls=None):
    fluid, = (region for region in prepareRegions(ctx) if region.type == RegionType.Fluid)
    ctx.config.regions = ctx.schemeConfig.regions = [fluid]
    system = initializeWeaklyCompressibleSimulation(
        [fluid], ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False)
    wall_kind = BCType[ctx.param('wallBC')]
    system.state = fixed_tank_walls(system.state, tank_geometry(ctx, split_rectangles) if walls is None else walls,
                                   wall_kind=wall_kind)
    return system


def fixed_tank_walls(state, walls, *, wall_kind=BCType.noSlip):
    bodies = [
        RigidBody(mass=None, inertia=None, kind=wall_kind, sdf=None, discretization=wall,
                  particlePositions=None, particleVelocities=None, particleMasses=None, particleUIDs=None,
                  particleIndices=None, particleBoundaryDistances=None, particleBoundaryNormals=None,
                  ghostParticlePositions=None, ghostParticleIndices=None, ghostParticleUIDs=None,
                  ghostParticleBoundaryDistances=None, ghostParticleBoundaryNormals=None)
        for wall in walls
    ]
    pose = state.positions.new_zeros((len(bodies), 3))
    return withRoster(state, bodies, bodyPoses=pose,
                      bodyVelocities=torch.zeros_like(pose), bodyAccelerations=torch.zeros_like(pose))


def observe(ctx, system, *, ceiling=False):
    s = system.state
    fluid = s.kinds == ParticleType.Fluid.value
    xy = s.positions[fluid]
    interior = ctx.scratch['interiorDomain']
    depth = ctx.param('fillRatio') * ctx.spec.L
    level = interior.min[1] + depth
    dx = ctx.config.dx
    bed = xy[:, 1] - interior.min[1]
    gap = bed
    if not ctx.param('semiPeriodic'):
        side = torch.minimum(xy[:, 0] - interior.min[0], interior.max[0] - xy[:, 0])
        gap = torch.minimum(bed, side)
    if ceiling:
        roof = interior.max[1] - xy[:, 1]
        gap = torch.minimum(gap, roof)
    speed2 = s.velocities[fluid].square().sum(1)
    # Same ambient level as the registered hydrostatic initialization.
    # This comparison is diagnostic only.
    nominal_level = depth - ctx.spec.L / 2
    rho_g = ctx.schemeConfig.fluid.restDensity * ctx.param('gravityMagnitude')
    hydro = rho_g * (nominal_level - xy[:, 1]).clamp_min(0)
    pressure = weaklyCompressibleEOS(s, ctx.schemeConfig)[fluid]
    fields = dict(
        rms_speed=speed2.mean().sqrt(), peak_speed=speed2.max().sqrt(),
        min_wall_gap_dx=gap.min() / dx,
        inside=(gap < 0).sum(), inside_floor=(bed < 0).sum(),
        top_height=xy[:, 1].max() - level,
        pressure_rms_over_head=(pressure - hydro).square().mean().sqrt() / (rho_g * depth),
    )
    if not ctx.param('semiPeriodic'):
        fields.update(inside_left=(xy[:, 0] < interior.min[0]).sum(),
                      inside_right=(xy[:, 0] > interior.max[0]).sum())
    if ceiling:
        fields.update(inside_ceiling=(roof < 0).sum(),
                      ceiling_clear_beyond_support_dx=((roof - s.supports[fluid]) / dx).min())
    if s.surfaceIndicators is not None:
        mask = s.surfaceIndicators[fluid] > 0
        h = s.supports[fluid]
        near = gap < h
        submerged = xy[:, 1] < level - 2 * h
        waterline = (level - xy[:, 1]).abs() < dx
        regions = {'submerged_wall': near & submerged, 'top': waterline}
        if not ctx.param('semiPeriodic'):
            regions['contact_line'] = waterline & (side < h)
        for name, region in regions.items():
            fields[name + '_count'] = region.sum()
            fields[name + '_flagged'] = (region & mask).sum()
    return dict(zip(fields, torch.stack(list(fields.values())).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('walls', choices=['analytic', 'split-rectangles', 'sampled'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=2.)
    parser.add_argument('--periodic-x', action='store_true', help='Replace the two side walls with a periodic seam.')
    parser.add_argument('--initial-pressure', choices=['hydrostatic', 'zero'], default='hydrostatic')
    parser.add_argument('--isolate-pressure', action='store_true',
                        help='Disable particle shifting and the wall impulse for the force diagnostic.')
    parser.add_argument('--no-wall-impulse', action='store_true',
                        help='Disable the wall impulse independently of particle shifting.')
    parser.add_argument('--speed-only', action='store_true',
                        help='Render a close, high-resolution velocity panel with a dynamic color scale.')
    parser.add_argument('--particle-stride', type=int, metavar='STEPS',
                        help='Save a VTK particle sequence for zooming and velocity-detail replay.')
    args = parser.parse_args()
    split = args.walls == 'split-rectangles'
    if args.periodic_x and split:
        parser.error('The split rectangular tank has two side walls and a dry ceiling.')
    if args.particle_stride is not None and args.particle_stride < 1:
        parser.error('--particle-stride must be positive.')
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    case, spec = tank_case(out, shifting=not args.isolate_pressure)
    fields = [Field('velocities', 'Speed (m/s)', mapping='L2Norm', vMin=0.)] if args.speed_only else [
        Field('velocities', 'Speed (m/s)', mapping='L2Norm', vMin=0., vMax=.8),
        Field('densities', 'Density (kg/m³)', vMin=1., vMax=1.005),
    ]
    plot, update = particlePlot(fields, figsize=(21, 7) if args.speed_only else (12, 5))

    def setup_plot(ctx, system):
        if not args.speed_only:
            return plot(ctx, system)
        tank = ctx.scratch['interiorDomain']
        depth = ctx.param('fillRatio') * ctx.spec.L
        lo = tank.min + tank.min.new_tensor((-.14, -.10))
        hi = torch.stack((tank.max[0] + .14, tank.min[1] + depth + .13))
        view = replace(ctx.config.domain, min=lo, max=hi)
        return plot(replace(ctx, config=replace(ctx.config, domain=view)), system)

    setup_plot.usesWarp = plot.usesWarp
    analytic = args.walls != 'sampled'
    initial = {}

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == ParticleType.Fluid.value
        initial['wall_layout'] = args.walls
        initial['wall_bodies'] = len(state.rigidBodies)
        initial['fluid_rows'] = int(fluid.sum())
        sc = ctx.schemeConfig
        initial['solver'] = dict(shifting=sc.shiftProperties.active, shift_scheme=sc.shiftProperties.scheme.name,
                                 shift_projection=sc.shiftProperties.projectionScheme.name,
                                 wall_impulse=sc.mdbcNoPenShiftMode, surface_detection=sc.surfaceDetectionConfig.active,
                                 density_diffusion=sc.diffusionParams.densityDiffusionTerm.name,
                                 artificial_viscosity_alpha=sc.diffusionParams.inviscidAlpha if sc.diffusionParams.inviscid else None)
        pressure = weaklyCompressibleEOS(state, ctx.schemeConfig)[fluid]
        initial['pressure_range'] = [float(pressure.min()), float(pressure.max())]
        if args.initial_pressure == 'zero' and initial['pressure_range'] != [0., 0.]:
            raise ValueError(f"Requested zero initial EOS pressure, found {initial['pressure_range']}")
        initial['fluid_sha256'] = {
            name: sha256(getattr(state, name)[fluid].cpu().contiguous().numpy().tobytes()).hexdigest()
            for name in ('positions', 'supports', 'velocities', 'densities', 'masses')
        }

    build = partial(tank_system, split_rectangles=split) if analytic else case.buildSystem
    case = replace(case, buildSystem=build,
                   initialConditions=initialize, diagnostics=partial(observe, ceiling=split),
                   setupPlot=setup_plot, updatePlot=update)
    frames = []
    if args.particle_stride:
        from warpSPHPlotting.export import export_particles_vtp, write_time_series_pvd
        def record(ctx, system, step):
            state = system.state
            interior = ctx.scratch['interiorDomain']
            t = ctx.readTime(system)
            path = out / 'particles' / f'frame_{step:06d}.vtp'
            export_particles_vtp(path, state, dict(uid=state.UIDs, velocity=state.velocities, density=state.densities),
                                 domain=ctx.config.domain, metadata=dict(time=t, dx=ctx.config.dx,
                                 lower=interior.min.tolist(), upper=interior.max.tolist()))
            frames.append((t, path))

        diagnostics = case.diagnostics
        def record_diagnostics(ctx, system):
            nonlocal frame_step
            if frame_step % args.particle_stride == 0:
                record(ctx, system, frame_step)
            frame_step += 1
            return diagnostics(ctx, system)

        frame_step = 0
        case = replace(case, diagnostics=record_diagnostics)
    overrides = dict(pressureForceTerm='nonConservative', elementMirrorPressure=analytic)
    if args.isolate_pressure or args.no_wall_impulse:
        overrides['mdbcNoPenShiftMode'] = 'off'
    spec = spec.merged(
        nSteps=None, tLimit=args.until,
        params={'semiPeriodic': args.periodic_x, 'hydrostaticInit': args.initial_pressure == 'hydrostatic',
                **({'markerSize': 9} if args.speed_only else {})},
        kernel='Wendland4',
        plotBackend='vispy', plotInterval=60, show=False, video=True, plot=True, progress=True,
        exportRoot=str(out), stallProgress=1e-3, velocityAlarmPlotInterval=1,
        schemeOverrides=overrides,
    )
    result = run(case, spec)
    if args.particle_stride:
        if frames[-1][0] != result.trajectory[-1]['t']:
            record(result.ctx, result.state, result.nSteps)
        write_time_series_pvd(out / 'particles' / 'tank.pvd', frames)
    rows = result.trajectory
    summary = dict(initial=initial, final=rows[-1], steps=result.nSteps, diverged=result.diverged,
                   reason=result.stopReason, seconds=result.wallTime, video=result.videoPath,
                   max_inside=max(x['inside'] for x in rows), max_speed=max(x['peak_speed'] for x in rows))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'trajectory.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
