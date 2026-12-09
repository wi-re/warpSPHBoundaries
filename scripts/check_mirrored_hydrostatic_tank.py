"""Matched open hydrostatic tanks with a floor and two vertical side walls."""
import argparse
from dataclasses import replace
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


def filled_strip(start, end, outward, segments):
    """Tile one rectangular strip with pairs of triangles."""
    t = torch.arange(segments + 1, device=start.device, dtype=start.dtype)[:, None] / segments
    inner = start + t * (end - start)
    outer = inner + outward
    return torch.cat((torch.stack((inner[:-1], inner[1:], outer[:-1]), dim=1),
                      torch.stack((inner[1:], outer[1:], outer[:-1]), dim=1)))


def tank_system(ctx):
    fluid, = (region for region in prepareRegions(ctx) if region.type == RegionType.Fluid)
    ctx.config.regions = ctx.schemeConfig.regions = [fluid]
    system = initializeWeaklyCompressibleSimulation(
        [fluid], ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False)
    interior = ctx.scratch['interiorDomain']
    lo, hi = interior.min, interior.max
    down = lo.new_tensor((0., -ctx.param('band') * ctx.config.dx))
    left = down.flip(0)
    bottom_right = torch.stack((hi[0], lo[1]))
    top_left = torch.stack((lo[0], hi[1]))
    # Extend the floor through the side-wall thickness. Both side strips start at its upper face.
    nx = round(ctx.param('W') / (2 * ctx.config.dx))
    ny = round(ctx.spec.L / (2 * ctx.config.dx))
    faces = torch.cat((filled_strip(lo + left, bottom_right - left, down, nx),
                       filled_strip(lo, top_left, left, ny), filled_strip(bottom_right, hi, -left, ny)))
    body = RigidBody(mass=None, inertia=None, kind=BCType.noSlip, sdf=None,
                     discretization=fb.Discretization('triangles', faces),
                     particlePositions=None, particleVelocities=None, particleMasses=None, particleUIDs=None,
                     particleIndices=None, particleBoundaryDistances=None, particleBoundaryNormals=None,
                     ghostParticlePositions=None, ghostParticleIndices=None, ghostParticleUIDs=None,
                     ghostParticleBoundaryDistances=None, ghostParticleBoundaryNormals=None)
    pose = lo.new_zeros((1, 3))
    system.state = withRoster(system.state, [body], bodyPoses=pose,
                              bodyVelocities=torch.zeros_like(pose), bodyAccelerations=torch.zeros_like(pose))
    return system


def observe(ctx, system):
    s = system.state
    fluid = s.kinds == ParticleType.Fluid.value
    xy = s.positions[fluid]
    interior = ctx.scratch['interiorDomain']
    depth = ctx.param('fillRatio') * ctx.spec.L
    level = interior.min[1] + depth
    dx = ctx.config.dx
    side = torch.minimum(xy[:, 0] - interior.min[0], interior.max[0] - xy[:, 0])
    bed = xy[:, 1] - interior.min[1]
    speed2 = s.velocities[fluid].square().sum(1)
    inside = (side < 0) | (bed < 0)
    # Same ambient level as the registered hydrostatic initialization.
    # This comparison is diagnostic only.
    nominal_level = depth - ctx.spec.L / 2
    rho_g = ctx.schemeConfig.fluid.restDensity * ctx.param('gravityMagnitude')
    hydro = rho_g * (nominal_level - xy[:, 1]).clamp_min(0)
    pressure = weaklyCompressibleEOS(s, ctx.schemeConfig)[fluid]
    fields = dict(
        rms_speed=speed2.mean().sqrt(), peak_speed=speed2.max().sqrt(),
        min_wall_gap_dx=torch.minimum(side, bed).min() / dx,
        inside=inside.sum(), inside_floor=(bed < 0).sum(),
        inside_left=(xy[:, 0] < interior.min[0]).sum(),
        inside_right=(xy[:, 0] > interior.max[0]).sum(),
        top_height=xy[:, 1].max() - level,
        pressure_rms_over_head=(pressure - hydro).square().mean().sqrt() / (rho_g * depth),
    )
    if s.surfaceIndicators is not None:
        mask = s.surfaceIndicators[fluid] > 0
        h = s.supports[fluid]
        near = torch.minimum(bed, side) < h
        submerged = xy[:, 1] < level - 2 * h
        waterline = (level - xy[:, 1]).abs() < dx
        regions = {'submerged_wall': near & submerged, 'top': waterline, 'contact_line': waterline & (side < h)}
        for name, region in regions.items():
            fields[name + '_count'] = region.sum()
            fields[name + '_flagged'] = (region & mask).sum()
    return dict(zip(fields, torch.stack(list(fields.values())).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('walls', choices=['analytic', 'sampled'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=2.)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    case, spec = tank_case(out)
    plot, update = particlePlot([
        Field('velocities', 'Speed (m/s)', mapping='L2Norm', vMin=0., vMax=.8),
        Field('densities', 'Density (kg/m³)', vMin=1., vMax=1.005),
    ], figsize=(12, 5))
    analytic = args.walls == 'analytic'
    initial = {}

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == ParticleType.Fluid.value
        initial['fluid_rows'] = int(fluid.sum())
        initial['fluid_sha256'] = {
            name: sha256(getattr(state, name)[fluid].cpu().contiguous().numpy().tobytes()).hexdigest()
            for name in ('positions', 'supports', 'velocities', 'densities', 'masses')
        }

    case = replace(case, buildSystem=tank_system if analytic else case.buildSystem,
                   initialConditions=initialize, diagnostics=observe, setupPlot=plot, updatePlot=update)
    spec = spec.merged(
        nSteps=None, tLimit=args.until, params={'semiPeriodic': False}, kernel='Wendland4',
        plotBackend='vispy', plotInterval=60, show=False, video=True, plot=True, progress=True,
        exportRoot=str(out), stallProgress=1e-3, velocityAlarmPlotInterval=1,
        schemeOverrides=dict(mdbcNoPenShiftMode='off', pressureForceTerm='nonConservative',
                             elementMirrorPressure=analytic),
    )
    result = run(case, spec)
    rows = result.trajectory
    summary = dict(initial=initial, final=rows[-1], steps=result.nSteps, diverged=result.diverged,
                   reason=result.stopReason, seconds=result.wallTime, video=result.videoPath,
                   max_inside=max(x['inside'] for x in rows), max_speed=max(x['peak_speed'] for x in rows))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'trajectory.json').write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
