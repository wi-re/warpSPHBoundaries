"""Run the Özmen-Çağatay et al. (2014) dry-bed hump with the dam-break solver."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil, sqrt
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_mirrored_hydrostatic_tank import filled_strip, fixed_tank_walls, rectangular_wall
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import boundaryRegion, buildRegionSystem, fluidRegion, shapeSdf
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.configurations.region import BCType
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.media import encodeFrames
from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import ParticleType
from warpSPHPlotting.export import export_particles_vtp


LENGTH, HEIGHT, DEPTH, GATE = 8.9, .34, .25, 4.65
BED = ((0., 0.), (6.15, 0.), (6.65, .075), (7.15, 0.), (LENGTH, 0.))
GAUGES = (4.50, 4.80, 5.40, 6.15, 6.40, 6.65)
GRAVITY = 9.81
# The original paper's Fig. 7 times, plus an initial and final snapshot.
PROFILE_TIMES = tuple(t * sqrt(DEPTH / GRAVITY) for t in (15.16, 17.54, 20.67, 23.05, 29.69, 35.83, 41.84, 49.99, 62.77))
VIEW_MIN, VIEW_MAX = (-LENGTH / 2 - .04, -HEIGHT / 2 - .05), (LENGTH / 2 + .04, HEIGHT / 2 + .02)


def analytic_walls(state, bed, band, dx):
    points = state.positions.new_tensor(bed)
    down = points.new_tensor((0., -band))
    left = points.new_tensor((-band, 0.))
    floor = torch.cat((points[:1] + left, points))
    parts = []
    for i, (a, b) in enumerate(zip(floor[:-1], floor[1:], strict=True)):
        length = band if i == 0 else BED[i][0] - BED[i - 1][0]
        parts.append(filled_strip(a, b, a + down, b + down, ceil(length / (4 * dx)),
                                  exposed_end=i == len(BED) - 1))
    faces, exposed = (torch.cat(part) for part in zip(*parts, strict=True))
    floor_wall = fb.Discretization('triangles', faces, exposed_edges=exposed)
    top = points[0] + points.new_tensor((0., HEIGHT))
    upstream_wall = rectangular_wall(points[0], top, left, ceil(HEIGHT / (4 * dx)))
    return fixed_tank_walls(state, (floor_wall, upstream_wall), wall_kind=BCType.noSlip)


class FlumeSpeed(Field):
    def tensor(self, system):
        state = system.state
        x, y = state.positions.T
        visible = (VIEW_MIN[0] <= x) & (x <= VIEW_MAX[0]) & (VIEW_MIN[1] <= y) & (y <= VIEW_MAX[1])
        return torch.where(visible[:, None], state.velocities, 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('--nx', type=int, default=68, help='Spacings over the 0.34 m flume height')
    parser.add_argument('--until', type=float, default=10.05)
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'
    bed = [(x - LENGTH / 2, z - HEIGHT / 2) for x, z in BED]
    setup, snapshots, gauges = {}, [], []
    times = iter(sorted({0., args.until, *(t for t in PROFILE_TIMES if t <= args.until)}))
    next_snapshot, next_gauge = next(times), 0.

    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        ctx.config.domain.min += ctx.config.dx / 2
        ctx.config.domain.max += ctx.config.dx / 2

    def build(ctx):
        dx = ctx.config.dx
        band = ctx.param('band') * dx
        x0, bottom = bed[0]
        x1 = bed[-1][0]
        top = bottom + HEIGHT
        solid = shapeSdf('polygon', args=[[
            (x0, top), *bed, (x1, bottom - band), (x0 - band, bottom - band), (x0 - band, top),
        ]])
        pool = shapeSdf('box', args=[[GATE / 2, DEPTH / 2]],
                        offset=[(GATE - LENGTH) / 2, (DEPTH - HEIGHT) / 2])
        fluid = fluidRegion(ctx, pool)
        walls = [] if analytic else [boundaryRegion(ctx, solid, kind=BCType.noSlip)]
        system = buildRegionSystem(ctx, [fluid, *walls], solidSdfs=(solid,) if analytic else ())
        if analytic:
            system.state = analytic_walls(system.state, bed, band, dx)
        # The solver retains discharged particles in a free-fall region outside
        # the physical flume. Expand the search box only after lattice sampling.
        domain = ctx.config.domain
        domain.min[1] -= .5 * GRAVITY * args.until**2 + HEIGHT
        domain.max += domain.max.new_tensor((2 * sqrt(2 * GRAVITY * DEPTH) * args.until, HEIGHT))
        setup['gauge_x'] = system.state.positions.new_tensor(GAUGES)
        return system

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == ParticleType.Fluid.value
        setup.update(dx_m=ctx.config.dx, fluid_particles=int(fluid.sum()),
                     c0=ctx.schemeConfig.fluid.fixedSoundSpeed,
                     initial_fluid={field: sha256(getattr(state, field)[fluid].cpu().numpy().tobytes()).hexdigest()
                                    for field in ('positions', 'velocities', 'masses', 'supports', 'densities')})

    def observe(ctx, system):
        nonlocal next_snapshot, next_gauge
        t = ctx.readTime(system)
        state = system.state
        if t >= next_gauge:
            fluid = state.kinds == ParticleType.Fluid.value
            xy = state.positions[fluid] + state.positions.new_tensor((LENGTH / 2, HEIGHT / 2))
            x, z = xy.T
            near = (x[None, :] - setup['gauge_x'][:, None]).abs() <= ctx.config.dx
            stage = torch.where(near, z, -torch.inf).amax(dim=1) + ctx.config.dx / 2
            sill = (.075 - .15 * (x - 6.65).abs()).clamp_min(0.)
            below_bed = ((0. <= x) & (x < LENGTH) & (z < sill)).sum()
            discharge = (x >= LENGTH).sum()
            values = torch.cat((stage, below_bed.reshape(1), discharge.reshape(1))).tolist()
            gauges.append(dict(time_s=t, stage_m=[v if v != -float('inf') else None for v in values[:-2]],
                               below_bed=int(values[-2]), beyond_outlet=int(values[-1])))
            next_gauge += .02
        if next_snapshot is not None and t >= next_snapshot:
            path = output / f'profile-{len(snapshots):02d}.vtp'
            export_particles_vtp(path, state, dict(kind=state.kinds, density=state.densities,
                                                  mass=state.masses, velocity=state.velocities), metadata=dict(time=t))
            snapshots.append(dict(target_s=next_snapshot, actual_s=t, file=path.name))
            next_snapshot = next(times, None)
        return {}

    speed = FlumeSpeed('velocities', f'{args.walls.capitalize()} walls · Speed (m/s)', mapping='L2Norm', vMin=0.)
    plot, update = particlePlot([speed], figsize=(24, 4))

    def setup_plot(ctx, state):
        domain = ctx.config.domain
        view = replace(domain, min=domain.min.new_tensor(VIEW_MIN), max=domain.max.new_tensor(VIEW_MAX))
        return plot(replace(ctx, config=replace(ctx.config, domain=view)), state)

    case = replace(dambreakCase, configureScheme=configure, buildSystem=build, initialConditions=initialize,
                   diagnostics=observe, setupPlot=setup_plot, updatePlot=update)
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        device='cuda:0', precision='float32', L=HEIGHT, nx=args.nx, kernel='Wendland4',
        integrationScheme='symplecticEuler', tLimit=args.until, cudaGraph=True,
        plot=not args.no_plot, show=False, video=False, plotBackend='vispy', plotInterval=max(1, 2 * args.nx),
        store=False, quiet=True, progress=True, exportRoot=str(output),
        params=dict(W=LENGTH, fillRatio=DEPTH / HEIGHT, fluidWidth=GATE / LENGTH,
                    alignBoundaryLattice=False, semiPeriodic=False, fullyPeriodic=False, wallPeriodic=False,
                    obstacleActive=False, hydrostaticInit=True, machTarget=.1, wallBC='noSlip',
                    shifting=True, markerSize=3, gravityMagnitude=GRAVITY),
        schemeOverrides=dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative'),
    )
    spec.save(output / 'caseSpec.json')
    result = run(case, spec)
    setup.pop('gauge_x')
    setup.update(end_s=result.trajectory[-1]['t'], steps=result.nSteps, diverged=result.diverged,
                 stop_reason=result.stopReason, snapshots=snapshots, gauges_m=GAUGES, bed_m=BED)
    (output / 'summary.json').write_text(json.dumps(setup, indent=2) + '\n')
    (output / 'gauges.json').write_text(json.dumps(gauges) + '\n')
    if spec.plot and not encodeFrames(result.ctx.imagePath, str(output), gif=False):
        raise RuntimeError('No velocity video was encoded')


if __name__ == '__main__':
    main()
