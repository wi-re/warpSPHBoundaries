"""Compare sampled and element discs in the registered periodic freestream wake."""

import argparse
import csv
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import torch

from warpSPH.cases.wallBounded.cylinderWake import cylinderWakeCase
from warpSPH.runner import RunConfiguration, run
from warpSPHCore.math import periodic_difference


def measure(variant, output, end_time, *, energy_audit=False, local_only=False, kernel=None, pressure_model=None,
            additional_wall_terms=(), box_diameters=None, measure_loads=False, plot_interval=40,
            morris_nu=None, configuration=None, closeup=True):
    output.mkdir(parents=True, exist_ok=True)
    if configuration is None:
        document = RunConfiguration(
            cylinderWakeCase.name, variant=variant,
            simulation=dict(tLimit=end_time, integrationScheme='symplecticEuler',
                            precision='float32', device='cuda:0', cudaGraph=False,
                            plot=True, video=True, show=False, quiet=True, progress=True,
                            plotBackend='vispy', plotInterval=plot_interval, store=False,
                            exportRoot=str(output), stallProgress=1e-3, velocityAlarmPlotInterval=1),
            params=dict(soundSpeed=26.0, targetDt=0.00025),
            solver=dict(mdbcNoPenShiftMode='off'),
        )
        if kernel is not None:
            document.simulation['kernel'] = kernel
        if morris_nu is not None:
            document.params.update(inviscid=False, nu=morris_nu)
            document.solver['diffusionParams'] = {'viscousTerm': 'morris1997'}
        if box_diameters is not None:
            length_d, height_d = box_diameters
            diameter = 2*cylinderWakeCase.params['obstacleSize']
            length = length_d*diameter
            dx = cylinderWakeCase.defaults['L']/cylinderWakeCase.defaults['nx']
            document.simulation.update(L=length, nx=round(length/dx))
            cx, cy = cylinderWakeCase.params['obstacleOffset']
            inlet_distance = cylinderWakeCase.defaults['L']/2 + cx
            document.params.update(Ly=height_d*diameter, obstacleOffset=[inlet_distance-length/2, cy])
    else:
        document = replace(configuration, simulation={**configuration.simulation, 'tLimit': end_time,
                                                      'exportRoot': str(output)})
        if document.variant != variant:
            raise ValueError('Run configuration and measured variant differ')
    if pressure_model == 'mirror':
        document = replace(document, solver={**document.solver, 'elementMirrorPressure': True,
                                              'pressureForceTerm': 'nonConservative'})
    document.save(output / 'launch.json')
    spec = document.resolve(cylinderWakeCase)
    initialized = {}
    accepted = []
    close_plotter = None
    energy = None
    if energy_audit:
        from cylinder_wake_energy import WakeEnergy

        energy = WakeEnergy(output)

    def initialize(ctx, system):
        cylinderWakeCase.initialConditions(ctx, system)
        if measure_loads:
            from warpSPH.rigidBody.loads import BodyLoadChannel

            step = ctx.stepFunction
            channels = [BodyLoadChannel.pressure, BodyLoadChannel.viscous]

            def measure_stage(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
                result = step(system, dt, config, schemeConfig, verbose, stageIndex)
                state, loads = result[2], result[-1]
                force = loads.bodies[0, channels, :2]
                ctx.scratch['cylinderForces'] = (*force.flatten(), system.t, *loads.measured[0, channels])
                if variant == 'elementDisc':
                    pressure, viscous = result[5:7]
                    masses = state.masses[:, None]
                    reaction = torch.stack([-(masses * a).sum(0, dtype=torch.float64) for a in (pressure, viscous)])
                    ctx.scratch['cylinderReactionError'] = (force - reaction).abs().amax()
                return result

            ctx.bundle = replace(ctx.bundle, stepFunction=measure_stage)
        state = system.state
        if additional_wall_terms:
            from warpSPHBoundaries import fluxbridge as fb
            fb.require_terms(state.rigidBodies, additional_wall_terms, ctx.config.kernel, ctx.config.domain)
        body, = state.rigidBodies
        boundary, = ctx.schemeConfig.boundaryConditions
        assert (body.discretization is not None) == (variant == 'elementDisc')
        assert boundary.dirichletFunctions.keys() == {'velocities'} and not boundary.forcingFunctions
        assert ctx.schemeConfig.mdbcNoPenShiftMode == 'off'
        assert not state.bodyVelocities.any() and body.kind.name == 'noSlip'
        if kernel is not None and ctx.config.kernel.name != kernel:
            raise ValueError(f'Expected {kernel}, resolved {ctx.config.kernel.name}')
        fluid = state.kinds == 0
        initialized.update(
            fluid=int(fluid.sum()), wall_and_ghost=int((~fluid).sum()),
            dt=float(ctx.config.dt), c0=ctx.schemeConfig.fluid.fixedSoundSpeed,
            rho0=ctx.schemeConfig.fluid.restDensity, speed=ctx.param('U_target'),
            diameter=2*ctx.param('obstacleSize'), dx=float(ctx.config.dx),
            fluid_sha256={name: sha256(getattr(state, name)[fluid].cpu().numpy().tobytes()).hexdigest()
                          for name in ('positions', 'velocities', 'masses', 'supports', 'densities')},
        )
        ctx.scratch['monitorCentre'] = state.positions.new_tensor(ctx.param('obstacleOffset'))
        print(f'{variant} initialized {initialized}', flush=True)

    def observe(ctx, system):
        state = system.state
        domain = ctx.config.domain
        local = periodic_difference(state.positions, ctx.scratch['monitorCentre'],
                                    domain.periodic, domain.max - domain.min)
        gap = local.square().sum(dim=1).sqrt() - ctx.param('obstacleSize')
        fluid = state.kinds == 0
        density = state.densities / ctx.schemeConfig.fluid.restDensity
        inside = fluid & (gap < 0)
        fields = (
            gap.masked_fill(~fluid, torch.inf).min() / ctx.config.dx,
            inside.sum(),
            density.masked_fill(~fluid, 0).sum() / initialized['fluid'],
            density.masked_fill(~fluid, torch.inf).min(),
            density.masked_fill(~fluid, -torch.inf).max(),
            state.velocities.square().sum(dim=1).masked_fill(~fluid, 0).max().sqrt(),
        )
        keys = ('gap_dx', 'inside', 'rho_mean', 'rho_min', 'rho_max', 'maxVelocity')
        if measure_loads and 'cylinderForces' in ctx.scratch:
            fields += ctx.scratch['cylinderForces']
            keys += (*force_columns[:4], 'force_time', 'pressure_measured', 'viscous_measured')
            if 'cylinderReactionError' in ctx.scratch:
                fields += (ctx.scratch['cylinderReactionError'],)
                keys += ('force_balance_error',)
        row = dict(zip(keys, torch.stack(fields).tolist(), strict=True))
        if 'pressure_measured' in row:
            for channel in ('pressure', 'viscous'):
                if not row.pop(f'{channel}_measured'):
                    del row[f'{channel}_drag'], row[f'{channel}_lift']
            force_writer.writerow({key: row.get(key) for key in force_columns})
            if len(accepted) % 128 == 1:
                force_stream.flush()
        if energy is not None:
            row.update(energy.observe(ctx, system, local, gap, fluid, row['inside']))
        if pressure_model is not None:
            accepted.append(dict(row, t=ctx.readTime(system), step=len(accepted) - 1))
        return row

    def accept(ctx, system, step):
        energy.accept(ctx, system, step, cylinderWakeCase.acceptedStep)

    def setup_plot(ctx, system):
        nonlocal close_plotter
        main = cylinderWakeCase.setupPlot(ctx, system)
        close_plotter = setup_close(replace(ctx, imagePath=str(close_frames)), system)
        return main

    def update_plot(ctx, system, main, step):
        cylinderWakeCase.updatePlot(ctx, system, main, step)
        update_close(replace(ctx, imagePath=str(close_frames)), system, close_plotter, step)

    case = replace(cylinderWakeCase, initialConditions=initialize, diagnostics=observe)
    if closeup:
        from plot_wake_closeup import wake_closeup
        setup_close, update_close = wake_closeup()
        close_frames = output / 'closeup-frames'
        close_frames.mkdir(exist_ok=True)
        case = replace(case, setupPlot=setup_plot, updatePlot=update_plot)
    else:
        from warpSPH.cases.common.plotting import Field, particlePlot
        speed_plot = particlePlot([Field('velocities', 'Speed (m/s)', mapping='L2Norm')], figsize=(14, 8))
        case = replace(case, setupPlot=speed_plot[0], updatePlot=speed_plot[1])
    if energy is not None:
        case = replace(case, acceptedStep=accept)
    remote = None
    registration = {}
    if not local_only:
        try:
            from warpsph_remote.publisher import SimulationPublisher

            remote = SimulationPublisher(f'Cylinder wake | {variant} | t={end_time:g}', measurements=True)
            registration = dict(run_id=remote.id, endpoint=remote.info['endpoint'])
            case = remote.bind_case(case)
        except Exception as exc:
            registration = dict(error=f'{type(exc).__name__}: {exc}')
    print(f'Viewer {registration}', flush=True)

    force_columns = ('pressure_drag', 'pressure_lift', 'viscous_drag', 'viscous_lift',
                     'force_balance_error', 'force_time')
    start = perf_counter()
    try:
        previous_profile = sys.getprofile()
        if energy is not None:
            sys.setprofile(energy.trace)
        try:
            with ((output/'forces.csv').open('w', newline='') if measure_loads else nullcontext()) as force_stream:
                if measure_loads:
                    force_writer = csv.DictWriter(force_stream, fieldnames=force_columns)
                    force_writer.writeheader()
                result = run(case, spec)
        finally:
            if energy is not None:
                sys.setprofile(previous_profile)
        if remote is not None:
            remote.finish(result.ctx, result.state, result.nSteps)
    except BaseException as error:
        if accepted:
            (output / 'trajectory.json').write_text(json.dumps(accepted))
            (output / 'failure.json').write_text(json.dumps(dict(
                pressure_model=pressure_model, kernel=kernel, initialized=initialized, final=accepted[-1],
                error=f'{type(error).__name__}: {error}'), indent=2))
        if remote is not None:
            remote.close(status='failed')
        raise
    else:
        if remote is not None:
            remote.close(status='failed' if result.diverged else 'completed', message=result.stopReason or '')
    close_video = None
    if closeup:
        from warpSPH.runner.media import encodeFrames
        close_video = encodeFrames(str(close_frames), framerate=30, gif=False)

    series = result.trajectory
    crossings = [row for row in series if row['inside'] > 0]
    nonfinite = [row for row in series if any(not math.isfinite(row[key])
                 for key in ('rho_min', 'rho_max', 'maxVelocity', 'gap_dx'))]
    receipt = dict(
        variant=variant, initialized=initialized, viewer=registration, steps=result.nSteps,
        stop_reason=result.stopReason, diverged=result.diverged, wall_seconds=result.wallTime,
        elapsed_seconds=perf_counter() - start, average_step_ms=float(result.series('stepTime_ms')[1:].mean()),
        first_crossing=crossings[0] if crossings else None,
        steps_with_crossings=len(crossings),
        maximum_inside=max(row['inside'] for row in series),
        deepest_crossing=min(series, key=lambda row: row['gap_dx']),
        first_nonfinite=nonfinite[0] if nonfinite else None,
        peak_speed=max(row['maxVelocity'] for row in series if math.isfinite(row['maxVelocity'])),
        initial=series[0], final=series[-1], video=result.videoPath, closeup=str(close_video) if close_video else None,
    )
    (output / 'summary.json').write_text(json.dumps(receipt, indent=2))
    (output / 'trajectory.json').write_text(json.dumps(series))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('default', 'elementDisc'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--configuration', type=Path, help='Saved cylinderWake run configuration')
    parser.add_argument('--end-time', type=float, help='Override the configured end time')
    parser.add_argument('--energy-audit', action='store_true')
    parser.add_argument('--measure-loads', action='store_true', help='Record the available cylinder reactions')
    parser.add_argument('--no-closeup', action='store_true', help='Only render the registered case view')
    parser.add_argument('--local-only', action='store_true', help='Keep measurements and video on disk')
    args = parser.parse_args()
    configuration = RunConfiguration.load(args.configuration) if args.configuration else None
    end_time = args.end_time
    if end_time is None:
        end_time = configuration.simulation.get('tLimit', 2.0) if configuration else 2.0
    measure(args.variant, args.output.resolve(), end_time, energy_audit=args.energy_audit,
            local_only=args.local_only, measure_loads=args.measure_loads, configuration=configuration,
            closeup=not args.no_closeup)
