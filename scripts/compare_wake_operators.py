"""Replay matched numerical controls on the registered, freely decaying wake."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import check_wall_impulse_band as probe


def use_generic_continuity(stack):
    from warpSPH.configurations.weaklyCompressible import WeaklyCompressibleSPHConfig
    from warpSPH.modules.mdbc.velocity import computeBoundaryVelocities

    rhs = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    momentum = import_module('warpSPH.modules.momentum.inconsistent')
    evaluate = momentum.computeMomentum
    generic = WeaklyCompressibleSPHConfig()

    def continuity(state, config, scheme, adjacency):
        velocities = computeBoundaryVelocities(state, config, generic, adjacency)
        return evaluate(replace(state, velocities=velocities), config, scheme, adjacency)

    stack.enter_context(patch.object(rhs, 'computeMomentum', continuity))
    stack.enter_context(patch.object(momentum, 'computeMomentum', continuity))


def use_stationary_wall_continuity(stack):
    from warpSPHCore import ParticleType

    rhs = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    momentum = import_module('warpSPH.modules.momentum.inconsistent')
    evaluate = momentum.computeMomentum

    def continuity(state, config, scheme, adjacency):
        wall = state.kinds == ParticleType.Boundary.value
        velocities = state.velocities.masked_fill(wall.unsqueeze(1), 0)
        return evaluate(replace(state, velocities=velocities), config, scheme, adjacency)

    stack.enter_context(patch.object(rhs, 'computeMomentum', continuity))
    stack.enter_context(patch.object(momentum, 'computeMomentum', continuity))


def use_generic_dissipation(stack, *, viscosity, diffusion):
    from warpSPH.configurations.weaklyCompressible import WeaklyCompressibleSPHConfig
    from warpSPH.modules.deltaSPH import stages

    generic = WeaklyCompressibleSPHConfig()
    evaluate_viscosity = stages.computeVelocityDiffusion
    evaluate_diffusion = stages.computeDensityDiffusion

    def viscosity_rate(state, config, scheme, adjacency, *, boundaryVelocitiesPrepared, wallKinds=None, time=None):
        local = replace(generic, fluid=scheme.fluid, diffusionParams=scheme.diffusionParams)
        return evaluate_viscosity(state, config, local, adjacency, boundaryVelocitiesPrepared=False)

    def density_rate(state, config, scheme, adjacency, grad_rho, grad_rho_l):
        local = replace(generic, fluid=scheme.fluid, diffusionParams=scheme.diffusionParams,
                        gravityConfig=scheme.gravityConfig)
        return evaluate_diffusion(state, config, local, adjacency, grad_rho, grad_rho_l)

    if viscosity:
        stack.enter_context(patch.object(stages, 'computeVelocityDiffusion', viscosity_rate))
    if diffusion:
        stack.enter_context(patch.object(stages, 'computeDensityDiffusion', density_rate))


def measure(control, output, steps=1100, stop_at_crossing=False):
    run = probe.run
    stationary_wall_continuity = control == 'generic-rigid-continuity'
    sun_shift = control == 'generic-sun-shift'
    sun_pressure = control in ('generic-sun-pressure', 'generic-sun-pressure-kernel')
    sun_kernel = control in ('generic-sun-kernel', 'generic-sun-pressure-kernel')
    sun_sampling = sun_shift or sun_pressure or sun_kernel or control == 'generic-sun-sampling'
    keep_sun_continuity = control in ('generic-sun-continuity', 'generic-wall-sun-continuity')
    sampling_counts = {}
    generic_spatial = keep_sun_continuity or control in ('sun-viscosity-and-diffusion', 'generic-sun-dissipation')
    generic_sampling = control in ('sun-viscosity-and-diffusion', 'sun-generic-sampling',
                                   'sun-generic-sampling-shift', 'generic-wall-sun-continuity')
    generic_shift = generic_spatial or control in ('sun-generic-shift', 'sun-generic-sampling-shift')
    generic_pressure = generic_spatial or control == 'sun-generic-pressure-kernel'
    generic_viscosity = keep_sun_continuity or control in ('sun-generic-viscosity', 'sun-generic-dissipation')
    generic_diffusion = keep_sun_continuity or control in ('sun-generic-density-diffusion', 'sun-generic-dissipation')

    def run_control(case, **kwargs):
        if control == 'generic-symplectic' or sun_sampling or stationary_wall_continuity:
            kwargs['integrationScheme'] = 'symplecticEuler'
        if sun_sampling:
            from warpSPH.enumTypes import WeaklyCompressibleSPHScheme
            from warpSPHCore import ParticleType

            build = case.buildSystem

            def build_sun_wall(ctx):
                # Only sampling sees the Sun selector. The generic context still
                # owns the integrator and every stage of the simulation.
                system = build(replace(ctx, scheme=WeaklyCompressibleSPHScheme.sun2017DeltaSPH))
                state = system.state
                boundary = state.kinds == ParticleType.Boundary.value
                ghost = state.kinds == ParticleType.Ghost.value
                sampling_counts.update(boundary=int(boundary.sum()), ghosts=int(ghost.sum()),
                                       ghosts_at_boundary=int((state.ghostOffsets[ghost] == 0).all(dim=1).sum()))
                print(f'Sun wall initialization {sampling_counts}', flush=True)
                return system

            case = replace(case, buildSystem=build_sun_wall)
        if generic_sampling:
            from warpSPH.cases.wallBounded.movingObstacle import movingObstacleCase

            case = replace(case, buildSystem=movingObstacleCase.buildSystem)
        if sun_kernel:
            kwargs['kernel'] = 'Wendland2'
        if generic_shift or generic_pressure or generic_diffusion or sun_shift or sun_pressure:
            from warpSPH.enumTypes import DensityDiffusionScheme, PressureForceScheme
            from warpSPHCore import KernelFunctions

            configure = case.configureScheme

            def configure_control(ctx):
                configure(ctx)
                if generic_shift or sun_shift:
                    ctx.schemeConfig.shiftProperties.sun2017Eq7Shift = sun_shift
                if generic_pressure:
                    ctx.config.kernel = KernelFunctions.Wendland4
                    ctx.spec = replace(ctx.spec, kernel=ctx.config.kernel.name)
                    ctx.schemeConfig.pressureForceTerm = PressureForceScheme.Antuono
                if sun_pressure:
                    ctx.schemeConfig.pressureForceTerm = PressureForceScheme.nonConservative
                if generic_diffusion:
                    ctx.schemeConfig.diffusionParams.densityDiffusionTerm = DensityDiffusionScheme.fourtakas2019

            case = replace(case, configureScheme=configure_control)
        return run(case, **kwargs)

    sun = control != 'generic-symplectic' and not sun_sampling and not stationary_wall_continuity
    with ExitStack() as stack:
        stack.enter_context(patch.object(probe, 'run', run_control))
        if (generic_spatial and not keep_sun_continuity) or control == 'sun-generic-continuity':
            use_generic_continuity(stack)
        if stationary_wall_continuity:
            use_stationary_wall_continuity(stack)
        if generic_viscosity or generic_diffusion:
            use_generic_dissipation(stack, viscosity=generic_viscosity, diffusion=generic_diffusion)
        report = probe.measure('circleBox', steps, 'cuda:0', 'off', True,
                               video_root=str(output / 'float32'), target_dt=0.00025,
                               sound_speed=26, cylinder_wake=True, trace_density=True,
                               freely_decaying=True, closeup=True, sun2017=sun, symplectic=sun,
                               stop_at_crossing=stop_at_crossing)
    report['control'] = control
    if sun_sampling:
        report['sampling_counts'] = sampling_counts
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', choices=('generic-symplectic', 'generic-rigid-continuity', 'generic-sun-sampling',
                                            'generic-sun-shift', 'generic-sun-pressure', 'generic-sun-kernel',
                                            'generic-sun-pressure-kernel', 'generic-wall-sun-continuity',
                                            'generic-sun-dissipation', 'generic-sun-continuity',
                                            'sun-generic-continuity',
                                            'sun-generic-sampling', 'sun-generic-shift',
                                            'sun-generic-pressure-kernel',
                                            'sun-generic-sampling-shift',
                                            'sun-viscosity-and-diffusion',
                                            'sun-generic-viscosity', 'sun-generic-density-diffusion',
                                            'sun-generic-dissipation'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'results' / 'step13-decaying-wake' / 'sun2017' / 'causes')
    parser.add_argument('--steps', type=int, default=1100)
    parser.add_argument('--stop-at-crossing', action='store_true')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    output = args.output / args.control
    output.mkdir(parents=True, exist_ok=True)
    report = measure(args.control, output, args.steps, args.stop_at_crossing)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ('scheme', 'integration_scheme', 'time', 'observed_steps', 'diverged',
              'stop_reason', 'bodies', 'wall_ms_per_step')
    print({field: report[field] for field in fields}, flush=True)
