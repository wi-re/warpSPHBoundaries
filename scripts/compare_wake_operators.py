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


def measure(control, output):
    run = probe.run
    generic_spatial = control == 'sun-viscosity-and-diffusion'
    generic_sampling = generic_spatial or control in ('sun-generic-sampling', 'sun-generic-sampling-shift')
    generic_shift = generic_spatial or control in ('sun-generic-shift', 'sun-generic-sampling-shift')
    generic_pressure = generic_spatial or control == 'sun-generic-pressure-kernel'

    def run_control(case, **kwargs):
        if control == 'generic-symplectic':
            kwargs['integrationScheme'] = 'symplecticEuler'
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

    sun = control != 'generic-symplectic'
    with ExitStack() as stack:
        stack.enter_context(patch.object(probe, 'run', run_control))
        if generic_spatial or control == 'sun-generic-continuity':
            use_generic_continuity(stack)
        report = probe.measure('circleBox', 1100, 'cuda:0', 'off', True,
                               video_root=str(output / 'float32'), target_dt=0.00025,
                               sound_speed=26, cylinder_wake=True, trace_density=True,
                               freely_decaying=True, closeup=True, sun2017=sun, symplectic=sun)
    report['control'] = control
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', choices=('generic-symplectic', 'sun-generic-continuity',
                                            'sun-generic-sampling', 'sun-generic-shift',
                                            'sun-generic-pressure-kernel',
                                            'sun-generic-sampling-shift',
                                            'sun-viscosity-and-diffusion'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'results' / 'step13-decaying-wake' / 'sun2017' / 'causes')
    args = parser.parse_args()
    output = args.output / args.control
    output.mkdir(parents=True, exist_ok=True)
    report = measure(args.control, output)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ('scheme', 'integration_scheme', 'time', 'observed_steps', 'diverged',
              'stop_reason', 'bodies', 'wall_ms_per_step')
    print({field: report[field] for field in fields}, flush=True)
