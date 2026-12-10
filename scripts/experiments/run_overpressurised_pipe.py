"""Reconstruct the Fig. 3 lattice in Ferrand et al. (doi:10.1002/fld.3666).

The plotted lattice has ten columns at 0.01 m spacing and twenty fluid
rows between walls at 0 and 0.21 m. The period is 0.10 m. Figure 3 gives
a pressure colour bin but no initial pressure, sound speed, support or
elapsed time. The defaults below are assumptions for a matched experiment.
The eq17 and eq23 modes advance the published pressure terms and the
closed-domain density update of Eq. (42).
Use ``--rest-density 1`` to run in normalized mass and pressure units.
"""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch
import warp as wp
from warpSPH.cases.boundaries.channelFlow import openFlowCase
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.freeSurface.dambreak import dambreakTimestep, prepareRegions
from warpSPH.configurations.region import RegionType
from warpSPH.enumTypes import EquationOfState
from warpSPH.geometry import sampleSDF
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.regions import domainSDF
from warpSPH.rigidBody import attachRigidBodies
from warpSPH.rigidBody.elements import buildBoundaryAdjacency
from warpSPH.runner import CaseSpec, run
from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import OperationDirection, OperationProperties, ParticleState, WarpOperation, warpOperation
from warpSPHCore.radiusSearch import buildVerletList

from check_mirrored_hydrostatic_tank import filled_strip, fixed_tank_walls
from bench_continuity_wall import _occupancy
from reference_wall_operators import ferrand_pressure
from run_square_pressure_pair import pressure_assembly, product_pressure_pair


DX = .01
PERIOD = .10
GAP = .21
C0 = 20.
RHO0 = 1000.
MODES = ('sampled', 'sampled-shift', 'sampled-shift-corrected', 'mirror', 'contact-sum', 'difference', 'product',
         'product-mirror-continuity', 'mirror-shift', 'mirror-shift-corrected', 'eq17', 'eq23')


def row_report(positions, vectors, *, gamma=None):
    heights, rows = positions[:, 1].unique(sorted=True, return_inverse=True)
    records = []
    for index, height in enumerate(heights.tolist()):
        subset = {name: value[rows == index] for name, value in vectors.items()}
        record = dict(height_above_floor=height + GAP / 2,
                      mean_ay={name: float(value[:, 1].mean()) for name, value in subset.items()},
                      peak_acceleration={name: float(value.norm(dim=1).max()) for name, value in subset.items()})
        if gamma is not None:
            record['gamma'] = float(gamma[rows == index].mean())
        records.append(record)
    return records


def pipe_vertices(state, cfg):
    x = cfg.domain.min[0] + DX * torch.arange(10, device=state.positions.device, dtype=state.positions.dtype)
    xy = torch.cat([torch.column_stack((x, torch.full_like(x, wall))) for wall in (-GAP / 2, GAP / 2)])
    return ParticleState(xy, state.supports[0].expand(20).contiguous(), .5 * state.masses[0].expand(20),
                         state.kinds.new_ones(20), state.densities[0].expand(20).contiguous())


def write_pipe_reference_inputs(path, state, config, vertices):
    """Export the homogeneous lattice's representable inputs for Maple."""
    def exact(value):
        return '/'.join(map(str, float(value).as_integer_ratio()))

    def exact_array(tensor):
        return '[' + ','.join(exact(value) for value in tensor.tolist()) + ']'

    arrays = dict(fluidX=state.positions[:, 0].unique(sorted=True),
                  fluidY=state.positions[:, 1].unique(sorted=True),
                  vertexX=vertices.positions[:, 0].unique(sorted=True))
    scalars = dict(period=config.domain.max[0] - config.domain.min[0], wallY=vertices.positions[0, 1],
                   H=state.supports[0], pressure=state.pressures[0], density=state.densities[0],
                   particleMass=state.masses[0], vertexMass=vertices.masses[0])
    output = [f'{key} := {exact(value)}:' for key, value in scalars.items()]
    output.extend(f'{key} := {exact_array(values)}:' for key, values in arrays.items())
    path.write_text('\n'.join(output) + '\n')


def frozen_gradients(state, cfg, fluid_adjacency, boundary, vertices, endpoints, live_acceleration):
    """Assemble the published pressure gradients with the same positive field."""
    gamma, fluid, vertex, segment = ferrand_pressure(state, cfg, fluid_adjacency, boundary,
                                                      vertices, endpoints, state.positions.new_zeros(2))
    # Both equations divide the particle sum by the query's gamma. Here
    # pressure and density are uniform, so Eq. (23) has two equal segment
    # coefficients where Eq. (17) has one.
    particles = fluid + vertex
    legacy = particles + .5 * segment
    ferrand = particles + segment
    return row_report(state.positions, dict(mirror=live_acceleration, eq17=legacy, eq23=ferrand,
                                            eq23_fluid=fluid, eq23_vertices=vertex,
                                            eq23_segments=segment), gamma=gamma)


def ferrand_pipe_density(ctx, system, vertices):
    """Geometric gamma and the mass sum in Eq. (42) at accepted positions."""
    state, cfg = system.state, ctx.config
    domain = cfg.domain
    fluid = buildVerletList(state, domain, backend='warp')
    vertex = buildVerletList(state, domain, referenceParticles=vertices, backend='warp')
    props = OperationProperties(cfg.kernel, WarpOperation.Density, operationMode=OperationDirection.FluidToFluid)
    mass_sum = warpOperation(state, props, domain, adjacency=fluid)
    mass_sum = mass_sum + warpOperation(state, replace(props, operationMode=OperationDirection.BoundaryToFluid),
                                        domain, adjacency=vertex, referenceParticles=vertices)
    boundary = buildBoundaryAdjacency(state, domain, system.boundaryAdjacency, verletScale=cfg.verletScale)
    occupancy = torch.empty_like(state.densities)
    boundary.evaluate({'triangles': _occupancy}, state.positions, state.supports, domain,
                      inputs=(int(cfg.kernel.value),), outputs=(wp.from_torch(occupancy),))
    return 1 - occupancy, mass_sum


def experiment(root, mode, pressure, until, video, *, rest_density=RHO0):
    output = root / mode
    output.mkdir(parents=True, exist_ok=True)
    sampled = mode.startswith('sampled')
    difference = mode == 'difference'
    published = mode in ('eq17', 'eq23')
    base = CaseSpec(caseName=openFlowCase.name, scheme=openFlowCase.scheme, params=dict(openFlowCase.params))
    spec = base.merged(**openFlowCase.defaults).merged(
        caseName='overpressurised-pipe', nx=20, L=.20, n_h=4., tLimit=until, nSteps=None,
        device='cuda:0', precision='float32', kernel='Wendland2', cudaGraph=False,
        exportRoot=str(output), plot=video, video=video, plotBackend='vispy', show=False,
        plotInterval=5, progress=False, quiet=True, store=False, adaptiveDt=False, dt=.0002,
        params=dict(W=PERIOD, band=5, fillRatio=1., fluidWidth=1., semiPeriodic=True, fullyPeriodic=False,
                    hydrostaticInit=False, enableNoise=False, enableFreestream=False, obstacleActive=False,
                    disableGravity=True, alignBoundaryLattice=False, inviscid=True, alpha=.01,
                    shifting='-shift' in mode, wallBC='noSlip', rho0=rest_density,
                    referenceVelocity=1., machTarget=1. / C0),
        schemeOverrides=dict(elementMirrorPressure=not (sampled or difference or mode == 'contact-sum'),
                             pressureForceTerm='conservative' if difference else 'nonConservative',
                             mdbcNoPenShiftMode='off'),
    )
    if published:
        spec = spec.merged(integrationScheme='semiImplicitEuler')
    first = {}
    last = {}
    x0 = None
    order = None
    endpoints = None
    vertices = None
    density_offset = None

    def configure(ctx):
        openFlowCase.configureScheme(ctx)
        ctx.config.domain.periodic[1] = False
        ctx.config.domain.min[1] -= DX / 2
        ctx.config.domain.max[1] += DX / 2
        ctx.schemeConfig.fluid.eosType = EquationOfState.stiffTait
        ctx.schemeConfig.fluid.restDensity = rest_density
        ctx.schemeConfig.fluid.polytropicExponent = 7.
        if mode.endswith('-shift-corrected'):
            ctx.schemeConfig.shiftProperties.correctdrhodt = True
            ctx.schemeConfig.shiftProperties.correctdvdt = True
            ctx.schemeConfig.shiftProperties.projectQuantities = True

    def build(ctx):
        nonlocal endpoints
        regions = prepareRegions(ctx)
        fluid, = (r for r in regions if r.type == RegionType.Fluid)
        fluid.particles.positions[:, 0] -= DX / 2
        if not sampled:
            regions = [fluid]
        else:
            interior = ctx.scratch['interiorDomain']
            wall_domain = replace(interior, min=interior.min.new_tensor((-PERIOD, -GAP / 2)),
                                  max=interior.max.new_tensor((PERIOD, GAP / 2)))
            for region in regions:
                if region.type == RegionType.Boundary:
                    region.particles.positions[:, 0] -= DX / 2
                    # Keep the lattice continuation and put the sampled SDF
                    # plane on the same vertex row as the analytic strip.
                    region.sdf = partial(sampleSDF, sdf=partial(domainSDF, domain=wall_domain))
        ctx.config.regions = ctx.schemeConfig.regions = regions
        system = initializeWeaklyCompressibleSimulation(
            regions, ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False)
        if sampled:
            system.state = attachRigidBodies(system.state, regions)
            return system
        domain = ctx.config.domain
        walls, sides = [], []
        for count, y in enumerate((-GAP / 2, GAP / 2)):
            start = torch.stack((domain.min[0], domain.min.new_tensor(y)))
            end = torch.stack((domain.max[0], start[1]))
            outward = domain.min.new_tensor((0., 5 * DX if y > 0 else -5 * DX))
            faces, exposed = filled_strip(start, end, start + outward, end + outward, 10)
            walls.append(fb.Discretization('triangles', faces, exposed_edges=exposed))
            vertex = 10 * count + torch.arange(10, device=start.device)
            pairs = torch.stack((vertex, vertex.roll(-1)), dim=-1)
            indices = torch.full((20, 3, 2), -1, device=start.device, dtype=torch.long)
            indices[:10, 0] = pairs
            sides.append(indices)
        endpoints = torch.cat(sides)
        system.state = fixed_tank_walls(system.state, walls)
        return system

    def initialize(ctx, system):
        nonlocal x0, order, vertices, density_offset
        openFlowCase.initialConditions(ctx, system)
        ctx.config.dt = .0002
        state = system.state
        fluid = state.kinds == 0
        order = state.UIDs[fluid].argsort()
        x0 = state.positions[fluid][order].clone()
        torch.testing.assert_close(x0[:, 1].unique().sort().values,
                                   (torch.arange(20, device=x0.device, dtype=x0.dtype) - 9.5) * DX)
        assert int(fluid.sum()) == 200 and ctx.config.domain.periodic.tolist() == [True, False]
        assert ctx.schemeConfig.fluid.fixedSoundSpeed == C0
        rho = rest_density * (1 + 7 * pressure / (rest_density * C0**2)) ** (1 / 7)
        state.densities.fill_(rho)
        state.masses.fill_(rho * DX**2)
        state.pressures = weaklyCompressibleEOS(state, ctx.schemeConfig)
        torch.testing.assert_close(state.pressures[fluid], state.pressures.new_full((200,), pressure),
                                   rtol=2.e-5, atol=0.)
        first.update(pressure=float(state.pressures[fluid][0]), support=float(state.supports[fluid][0]),
                     lattice=sha256(x0.cpu().numpy().tobytes()).hexdigest(), fluid_count=int(fluid.sum()),
                     rest_density=rest_density, sound_speed=C0, timestep=ctx.config.dt)
        if not sampled:
            vertices = pipe_vertices(state, ctx.config)
        if published:
            gamma, mass_sum = ferrand_pipe_density(ctx, system, vertices)
            density_offset = gamma * state.densities - mass_sum
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            if 'rows' not in first:
                update, adjacency, stage = result[:3]
                active = stage.kinds == 0
                acceleration = update.dvdt[active]
                first['peak_acceleration'] = float(acceleration.norm(dim=1).max())
                first['rows'] = (frozen_gradients(stage, config, adjacency, result[3], vertices, endpoints, acceleration)
                                 if mode == 'mirror' else row_report(stage.positions[active], {mode: acceleration}))
                if mode == 'mirror':
                    write_pipe_reference_inputs(output / 'pipe-inputs.mpl', stage, config, vertices)
            return result

        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

    def transform(stage, state, pressure, continuity):
        gamma, fluid, vertex, segment = ferrand_pressure(state, stage['config'], stage['adjacency'],
                                                          stage['boundary'], vertices, endpoints, state.positions.new_zeros(2))
        if mode == 'eq17':
            segment = .5 * stage['wallPressure'] / gamma[:, None]
        return fluid + vertex + segment, torch.zeros_like(continuity)

    def update_density(ctx, system, _step):
        gamma, mass_sum = ferrand_pipe_density(ctx, system, vertices)
        state = system.state
        state.densities = (density_offset + mass_sum) / gamma
        state.pressures = weaklyCompressibleEOS(state, ctx.schemeConfig)

    def observe(ctx, system):
        state = system.state
        fluid = state.kinds == 0
        velocity = state.velocities[fluid]
        position = state.positions[fluid]
        p = state.pressures[fluid]
        last.update(t=ctx.readTime(system), peak_speed=float(velocity.norm(dim=1).max()),
                    peak_normal_displacement_dx=float((position[order, 1] - x0[:, 1]).abs().max() / DX),
                    pressure_rms_about_initial=float((p - first['pressure']).square().mean().sqrt()),
                    wall_crossings=int((position[:, 1].abs() > GAP / 2).sum()))
        return {key: value for key, value in last.items() if key != 't'}

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm')], figsize=(7, 9))
    case = replace(openFlowCase, configureScheme=configure, buildSystem=build, initialConditions=initialize,
                   timestep=dambreakTimestep, diagnostics=observe, setupPlot=plot, updatePlot=update, extraData=None,
                   postStep=update_density if published else openFlowCase.postStep)
    pairing = product_pressure_pair(mode == 'product') if mode.startswith('product') else nullcontext()
    if published:
        pairing = pressure_assembly(transform)
    try:
        with pairing:
            result = run(case, spec)
    except (ValueError, NotImplementedError) as error:
        failure = dict(first=first, last=last, error_type=type(error).__name__, message=str(error))
        (output / 'failure.json').write_text(json.dumps(failure, indent=2) + '\n')
        raise
    (output / 'trajectory.json').write_text(json.dumps(result.trajectory) + '\n')
    summary = dict(first=first, steps=result.nSteps, last=result.trajectory[-1], stop=result.stopReason,
                   diverged=result.diverged, video=result.videoPath)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(mode, first['peak_acceleration'], summary['last'], result.stopReason, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('mode', choices=MODES)
    parser.add_argument('--rest-density', type=float, default=RHO0)
    parser.add_argument('--pressure', type=float, help='Initial pressure in the chosen units (25 × rest density by default)')
    parser.add_argument('--until', type=float, default=.25)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    pressure = 25. * args.rest_density if args.pressure is None else args.pressure
    experiment(args.output.resolve(), args.mode, pressure, args.until, not args.no_video,
               rest_density=args.rest_density)
