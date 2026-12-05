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


def measure(control, output, steps=1100):
    run = probe.run
    sun_sampling = control == 'generic-sun-sampling'
    sampling_counts = {}
    generic_spatial = control == 'sun-viscosity-and-diffusion'
    generic_sampling = generic_spatial or control in ('sun-generic-sampling', 'sun-generic-sampling-shift')
    generic_shift = generic_spatial or control in ('sun-generic-shift', 'sun-generic-sampling-shift')
    generic_pressure = generic_spatial or control == 'sun-generic-pressure-kernel'

    def run_control(case, **kwargs):
        if control == 'generic-symplectic' or sun_sampling:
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
        if generic_shift or generic_pressure:
            from warpSPH.enumTypes import PressureForceScheme
            from warpSPHCore import KernelFunctions

            configure = case.configureScheme

            def configure_control(ctx):
                configure(ctx)
                if generic_shift:
                    ctx.schemeConfig.shiftProperties.sun2017Eq7Shift = False
                if generic_pressure:
                    ctx.config.kernel = KernelFunctions.Wendland4
                    ctx.spec = replace(ctx.spec, kernel=ctx.config.kernel.name)
                    ctx.schemeConfig.pressureForceTerm = PressureForceScheme.Antuono

            case = replace(case, configureScheme=configure_control)
        return run(case, **kwargs)

    sun = control != 'generic-symplectic' and not sun_sampling
    with ExitStack() as stack:
        stack.enter_context(patch.object(probe, 'run', run_control))
        if generic_spatial or control == 'sun-generic-continuity':
            use_generic_continuity(stack)
        report = probe.measure('circleBox', steps, 'cuda:0', 'off', True,
                               video_root=str(output / 'float32'), target_dt=0.00025,
                               sound_speed=26, cylinder_wake=True, trace_density=True,
                               freely_decaying=True, closeup=True, sun2017=sun, symplectic=sun)
    report['control'] = control
    if sun_sampling:
        report['sampling_counts'] = sampling_counts
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', choices=('generic-symplectic', 'generic-sun-sampling',
                                            'sun-generic-continuity',
                                            'sun-generic-sampling', 'sun-generic-shift',
                                            'sun-generic-pressure-kernel',
                                            'sun-generic-sampling-shift',
                                            'sun-viscosity-and-diffusion'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'results' / 'step13-decaying-wake' / 'sun2017' / 'causes')
    parser.add_argument('--steps', type=int, default=1100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    output = args.output / args.control
    output.mkdir(parents=True, exist_ok=True)
    report = measure(args.control, output, args.steps)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ('scheme', 'integration_scheme', 'time', 'observed_steps', 'diverged',
              'stop_reason', 'bodies', 'wall_ms_per_step')
    print({field: report[field] for field in fields}, flush=True)
