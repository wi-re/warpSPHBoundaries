"""Reconstruct the Fig. 3 lattice in Ferrand et al. (doi:10.1002/fld.3666).

The plotted lattice has ten columns at 0.01 m spacing and twenty fluid
rows between walls at 0 and 0.21 m. The period is 0.10 m. Figure 3 gives
a pressure colour bin but no initial pressure, sound speed, support or
elapsed time. The defaults below are assumptions for a matched experiment.
Ferrand Eqs. (17) and (23) are measured on the initial state only.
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
from warpSPHCore import GradientScheme, OperationDirection, OperationProperties, ParticleState, WarpOperation, warpOperation
from warpSPHCore.radiusSearch import buildVerletList

from check_mirrored_hydrostatic_tank import filled_strip, fixed_tank_walls
from reference_wall_operators import evaluate_ferrand_vertex_terms, evaluate_reference, reconstruct_ferrand_vertices
from run_square_pressure_pair import product_pressure_pair


DX = .01
PERIOD = .10
GAP = .21
C0 = 20.
RHO0 = 1000.
MODES = ('sampled', 'sampled-shift', 'sampled-shift-corrected', 'mirror', 'contact-sum', 'difference', 'product',
         'product-mirror-continuity', 'mirror-shift', 'mirror-shift-corrected')


def row_report(positions, vectors):
    heights, rows = positions[:, 1].unique(sorted=True, return_inverse=True)
    records = []
    for index, height in enumerate(heights.tolist()):
        subset = {name: value[rows == index] for name, value in vectors.items()}
        records.append(dict(height_above_floor=height + GAP / 2,
                            mean_ay={name: float(value[:, 1].mean()) for name, value in subset.items()},
                            peak_acceleration={name: float(value.norm(dim=1).max()) for name, value in subset.items()}))
    return records


def frozen_gradients(state, cfg, fluid_adjacency, endpoints, live_acceleration):
    """Assemble the published pressure gradients with the same positive field."""
    boundary = buildBoundaryAdjacency(state, cfg.domain, verletScale=cfg.verletScale)
    x = cfg.domain.min[0] + DX * torch.arange(10, device=state.positions.device, dtype=state.positions.dtype)
    xy = torch.cat([torch.column_stack((x, torch.full_like(x, wall))) for wall in (-GAP / 2, GAP / 2)])
    rho = state.densities
    vertex = ParticleState(xy, state.supports[0].expand(20).contiguous(), .5 * state.masses[0].expand(20),
                           state.kinds.new_ones(20), rho[0].expand(20).contiguous())
    to_fluid = buildVerletList(state, cfg.domain, referenceParticles=vertex, backend='warp')
    to_wall = buildVerletList(vertex, cfg.domain, referenceParticles=state, backend='warp')
    normal = torch.zeros_like(state.positions)
    normal[:, 1] = -state.positions[:, 1].sign()
    gaps = GAP / 2 - state.positions[:, 1].abs()
    values = reconstruct_ferrand_vertices(state, vertex, cfg, to_wall, viscosity=0.,
                                          body_acceleration=xy.new_zeros(2), fluid_wall_gaps=gaps,
                                          fluid_wall_normals=normal)
    surface = evaluate_reference('ferrand', state, cfg, boundary, viscosity=0.,
                                 ferrand_faces=values.faces(endpoints))
    vertices = evaluate_ferrand_vertex_terms(state, vertex, values, cfg, to_fluid, surface.gamma, viscosity=0.)
    props = OperationProperties(cfg.kernel, WarpOperation.Gradient, gradientMode=GradientScheme.Symmetric,
                                operationMode=OperationDirection.FluidToFluid)
    fluid = -warpOperation(state, props, cfg.domain, queryValues=state.pressures,
                           adjacency=fluid_adjacency) / rho[:, None]
    # In Eq. (17) each particle pressure is individually divided by its
    # support fraction. A planar vertex has gamma=1/2. In this uniform state
    # the Eq. (23) surface pressure force is exactly twice the Eq. (17) term.
    previous = state.pressures / surface.gamma
    legacy_fluid = warpOperation(state, props, cfg.domain, queryValues=previous, adjacency=fluid_adjacency)
    legacy_vertex = warpOperation(state, replace(props, operationMode=OperationDirection.BoundaryToFluid),
                                  cfg.domain, queryValues=previous, referenceValues=2 * values.pressure,
                                  adjacency=to_fluid, referenceParticles=replace(vertex, densities=values.density))
    legacy = -(legacy_fluid + legacy_vertex) / rho[:, None] + .5 * surface.pressure
    ferrand = fluid / surface.gamma[:, None] + vertices.pressure + surface.pressure
    return row_report(state.positions, dict(mirror=live_acceleration, eq17=legacy, eq23=ferrand,
                                            eq23_fluid=fluid / surface.gamma[:, None],
                                            eq23_vertices=vertices.pressure, eq23_segments=surface.pressure))


def experiment(root, mode, pressure, until, video, *, rest_density=RHO0):
    output = root / mode
    output.mkdir(parents=True, exist_ok=True)
    sampled = mode.startswith('sampled')
    difference = mode == 'difference'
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
    first = {}
    last = {}
    x0 = None
    order = None
    endpoints = None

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
            indices = torch.zeros((20, 3, 2), device=start.device, dtype=torch.long)
            indices[:10, 0] = pairs
            sides.append(indices)
        endpoints = torch.cat(sides)
        system.state = fixed_tank_walls(system.state, walls)
        return system

    def initialize(ctx, system):
        nonlocal x0, order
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
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            if 'rows' not in first:
                update, adjacency, stage = result[:3]
                active = stage.kinds == 0
                acceleration = update.dvdt[active]
                first['peak_acceleration'] = float(acceleration.norm(dim=1).max())
                first['rows'] = (frozen_gradients(stage, config, adjacency, endpoints, acceleration)
                                 if mode == 'mirror' else row_report(stage.positions[active], {mode: acceleration}))
            return result

        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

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
                   timestep=dambreakTimestep, diagnostics=observe, setupPlot=plot, updatePlot=update, extraData=None)
    pairing = product_pressure_pair(mode == 'product') if mode.startswith('product') else nullcontext()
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
