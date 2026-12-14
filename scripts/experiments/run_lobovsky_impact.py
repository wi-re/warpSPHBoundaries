"""Measure the 300 mm Lobovský dam-break impact with the current δ-SPH walls."""

import argparse
from bisect import bisect_left
import csv
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_mirrored_hydrostatic_tank import tank_system
from dualsphysics.stock_options import stock_options
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.runner import CaseSpec, run
from warpSPH.enumTypes import EquationOfState
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPHCore import get_torch_precision
from warpSPH.runner.media import encodeFrames


TANK_WIDTH = 1.61
TANK_HEIGHT = 0.60
FILL_HEIGHT = 0.30
RESERVOIR_WIDTH = 0.60
GAUGE_HEIGHTS = (0.003, 0.015, 0.030, 0.080)
GAUGE_RADIUS = 0.0021


def configure(ctx, stock_physics=False, boundary=None):
    dambreakCase.configureScheme(ctx)
    if stock_physics or ctx.spec.scheme == 'DualSPHysics':
        # Water properties from the Lobovský reference input.
        ctx.schemeConfig.fluid.restDensity = 1000.
        ctx.schemeConfig.fluid.polytropicExponent = 7.
        if ctx.spec.scheme == 'deltaSPH':
            ctx.schemeConfig.fluid.eosType = EquationOfState.stiffTait
            ctx.schemeConfig.diffusionParams.approachOnly = True
    if boundary is not None:
        boundary.configure(ctx.schemeConfig)
    # Phase the regular lattice so the nominal tank and reservoir faces lie
    # between rows. The published geometry and probe positions stay fixed.
    ctx.config.domain.min += ctx.config.dx / 2
    ctx.config.domain.max += ctx.config.dx / 2


def record_native_probes(case, output, frame_times, velocity_stride=None):
    """Measure P1 and the bed front at native output times without storing a full trajectory."""
    from compare_lobovsky_reference import wall_probe, containment

    with frame_times.open() as stream:
        expected = [float(r['TimeStep [s]']) for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    rows = []

    def observe(ctx, system):
        time = ctx.readTime(system)
        if len(rows) < len(expected) and time >= expected[len(rows)] - 1e-12:
            if abs(time - expected[len(rows)]) > 1e-11:
                raise ValueError(f'Particle output time {time} differs from native time {expected[len(rows)]}')
            state = system.state
            fluid = state.kinds == 0
            xy = (state.positions[fluid] - ctx.scratch['interiorDomain'].min).detach().cpu().numpy()
            rho = state.densities[fluid].detach().cpu().numpy()
            dx = ctx.config.dx
            mass = ctx.schemeConfig.fluid.restDensity * dx**2
            support = dx * ctx.spec.n_h
            pressure, coverage = wall_probe(xy, rho, mass, support, ctx.schemeConfig.fluid.fixedSoundSpeed)
            front = xy[xy[:, 1] <= 2*dx, 0].max() + dx/2
            crossed = containment(xy, dx)
            part = len(rows)
            if velocity_stride and (part % velocity_stride == 0 or part == len(expected) - 1):
                import numpy as np
                np.savez(output / f'velocity-{part:04d}.npz', time=time, positions=xy,
                         velocities=state.velocities[fluid].detach().cpu().numpy())
            rows.append((time, pressure, coverage, front, crossed['end_max_incursion_mm'],
                         crossed['end_fluid_centres_outside_by_one_spacing']))
        return case.diagnostics(ctx, system)

    def save():
        with (output / 'p1-front.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(('time_s', 'pressure_Pa', 'coverage', 'bed_front_m', 'max_depth_mm', 'outside_one_spacing'))
            writer.writerows(rows)
        if len(rows) != len(expected):
            raise ValueError(f'Collected {len(rows)} of {len(expected)} native output frames')

    return replace(case, diagnostics=observe), save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('--stock-deck', type=Path,
                        help='Read physical solver options from a generated DualSPHysics XML for the named comparison')
    parser.add_argument('--stock-ghosts', type=Path, help='Use the recorded static reference ghost positions at matched wall sites')
    parser.add_argument('--stock-initial-densities', type=Path, help='Use recorded release densities at matched fluid sites')
    parser.add_argument('--stock-timesteps', type=Path, help='Advance on the recorded DualSPHysics accepted steps')
    parser.add_argument('--probe-output-times', type=Path, help='Measure P1 at times in the native RunPARTs.csv')
    parser.add_argument('--velocity-stride', type=int,
                        help='Save fluid positions and velocities every N probe outputs and at the endpoint')
    parser.add_argument('--nx', type=int, help='Particle spacings over the tank height')
    parser.add_argument('--until', type=float)
    parser.add_argument('--case-spec', type=Path, help='Use a saved warpSPH CaseSpec for a sensitivity run')
    parser.add_argument('--progress', action='store_true')
    parser.add_argument('--record', action='store_true', help='Record velocity video and particle states')
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument('--dualsphysics', action='store_true', help='Run the stock H300 input on the reference scheme')
    solver.add_argument('--base-delta', action='store_true', help='Run the stock H300 input on base delta-SPH')
    args = parser.parse_args()
    if args.velocity_stride is not None and (args.velocity_stride < 1 or not args.probe_output_times):
        parser.error('--velocity-stride requires a positive interval and --probe-output-times')
    if args.probe_output_times and not args.stock_timesteps:
        parser.error('--probe-output-times requires the recorded native timesteps')
    stock_physics = args.dualsphysics or args.base_delta
    if stock_physics and (args.walls != 'sampled' or args.case_spec):
        parser.error('The stock H300 benchmark uses its sampled-wall input')
    if args.stock_deck and not args.dualsphysics:
        parser.error('--stock-deck applies to the --dualsphysics comparison')
    boundary = stock_options(ET.parse(args.stock_deck).getroot()) if args.stock_deck else None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'

    setup = {}
    if args.stock_timesteps:
        with args.stock_timesteps.open() as stream:
            recorded = list(csv.DictReader(stream))
        times = [float(row['time_s']) for row in recorded]
        steps = [float(row['dt_s']) for row in recorded]
        assert times[0] == 0 and all(dt > 0 for dt in steps)
        assert all(t + dt == following for t, dt, following in zip(times, steps, times[1:]))
        assert [int(row['step']) for row in recorded] == list(range(len(steps)))
        times.append(times[-1] + steps[-1])
        # The runner requests the next step even after it reaches the final time.
        steps.append(min(float(recorded[-1][key]) for key in ('predictor_limit_s', 'corrector_limit_s')))

        def recorded_timestep(ctx, system):
            t = ctx.readTime(system)
            i = bisect_left(times, t - 1e-12)
            if i == len(times) or abs(t - times[i]) > 1e-12:
                raise ValueError(f'Accepted time {t} is absent from the reference schedule')
            return steps[i]

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        if args.stock_timesteps:
            ctx.config.dt = steps[0]
        state = system.state
        fluid = state.kinds == 0
        interval = ctx.scratch['interiorDomain']
        if args.stock_initial_densities:
            import numpy as np
            with args.stock_initial_densities.open() as stream:
                release = np.loadtxt((line for line in stream if line.startswith('PAIR,0,0,')
                                      and line.split(',', 5)[4] == '0'), delimiter=',', usecols=(6, 7, 10))
            coords = (state.positions[fluid] - interval.min).cpu().numpy()
            def cells(points):
                return np.rint(points / ctx.config.dx - 0.5).astype(int)
            lookup = {tuple(site): i for i, site in enumerate(cells(release[:, :2]))}
            order = [lookup[tuple(site)] for site in cells(coords)]
            assert len(order) == len(set(order)) == len(release)
            np.testing.assert_allclose(coords, release[order, :2], atol=2e-7, rtol=0)
            rho = state.densities.new_tensor(release[order, 2].astype('float32'))
            state.densities[fluid] = rho
            if state.pressures is not None:
                state.pressures[fluid] = weaklyCompressibleEOS(state, ctx.schemeConfig)[fluid]
        if args.stock_ghosts:
            from lobovsky_wall_fit import install_stock_ghosts
            setup['stock_ghosts'] = install_stock_ghosts(state, interval.min, ctx.config.dx, args.stock_ghosts)
            system.adjacency = None
        setup.update(
            walls=args.walls,
            dx_m=float(ctx.config.dx),
            fluid_particles=int(fluid.sum()),
            tank_min_m=interval.min.tolist(),
            tank_max_m=interval.max.tolist(),
            fluid_min_m=state.positions[fluid].amin(0).tolist(),
            fluid_max_m=state.positions[fluid].amax(0).tolist(),
            gauge_heights_m=ctx.param('pressureProbeHeights'),
            gauge_radius_m=ctx.param('pressureProbeDiscRadius'),
            wall_impulse=ctx.schemeConfig.mdbcNoPenShiftMode,
            shifting=ctx.schemeConfig.shiftProperties.active,
            sound_speed_m_s=float(ctx.schemeConfig.fluid.fixedSoundSpeed),
            initial_fluid={
                key: sha256(getattr(state, key)[fluid].detach().cpu().numpy().tobytes()).hexdigest()
                for key in ('positions', 'velocities', 'densities', 'masses', 'supports')
            },
        )
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')

    case = replace(
        dambreakCase, configureScheme=partial(configure, stock_physics=stock_physics, boundary=boundary), initialConditions=initialize,
        buildSystem=partial(tank_system, split_rectangles=True) if analytic else dambreakCase.buildSystem,
    )
    if args.stock_timesteps:
        case = replace(case, timestep=recorded_timestep)
    # Keep the current wall model and use Lobovský's geometry and gauges by
    # default. A saved CaseSpec can vary the existing solver controls.
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        device='cuda:0', precision='float32', cudaGraph=False,
        L=TANK_HEIGHT, nx=120, kernel='Wendland4', tLimit=0.70,
        params=dict(W=TANK_WIDTH, fillRatio=FILL_HEIGHT / TANK_HEIGHT,
                    fluidWidth=RESERVOIR_WIDTH / TANK_WIDTH, alignBoundaryLattice=False,
                    semiPeriodic=False, fullyPeriodic=False, wallPeriodic=False,
                    obstacleActive=False, hydrostaticInit=True, machTarget=0.1,
                    wallBC='noSlip', shifting=True,
                    pressureProbeHeights=list(GAUGE_HEIGHTS), pressureProbeDiscRadius=GAUGE_RADIUS),
        schemeOverrides=({'elementMirrorPressure': analytic} if args.dualsphysics else
                         dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative')),
    )
    if stock_physics:
        overrides = dict(mdbcNoPenShiftMode=boundary.contact if boundary else 'off')
        if args.base_delta:
            overrides['pressureForceTerm'] = 'nonConservative'
        spec = spec.merged(scheme='DualSPHysics' if args.dualsphysics else 'deltaSPH',
                           kernel='Wendland2', cflFactor=.2,
                           precision=str(get_torch_precision()).removeprefix('torch.'),
                           params=dict(shifting=False, alpha=.01, pressureProbeDiscRadius=0.,
                                       wallBC=boundary.velocity if boundary else 'noSlip'),
                           schemeOverrides=overrides)
    if args.case_spec:
        spec = CaseSpec.load(args.case_spec)
    nx = spec.nx if args.nx is None else args.nx
    end_time = spec.tLimit if args.until is None else args.until
    frame_stride = max(1, round(nx / 5))
    frames = []
    if args.record:
        speed = Field('velocities', f'{args.walls.capitalize()} walls · Speed (m/s)',
                      mapping='L2Norm', vMin=0.)
        setup_plot, update_plot = particlePlot([speed], figsize=(24, 10))
        case = replace(case, setupPlot=setup_plot, updatePlot=update_plot)
    if args.record and analytic:
        from warpSPHPlotting.export import export_particles_vtp, write_time_series_pvd

        # The runner's HDF5 trajectory requires mass and inertia for every
        # body. Static analytic walls have neither. Use the VTK particle export.
        def record(ctx, system):
            state = system.state
            time = ctx.readTime(system)
            path = output / 'particles' / f'frame_{len(frames):05d}.vtp'
            export_particles_vtp(path, state, dict(kind=state.kinds, mass=state.masses,
                                                  density=state.densities, velocity=state.velocities),
                                 metadata=dict(time=time))
            frames.append((time, path))

        diagnostic_count = 0

        def observe(ctx, system):
            nonlocal diagnostic_count
            if diagnostic_count % frame_stride == 0:
                record(ctx, system)
            diagnostic_count += 1
            return dambreakCase.diagnostics(ctx, system)

        case = replace(case, diagnostics=observe)
    spec = spec.merged(
        nx=nx, tLimit=end_time,
        plot=args.record, video=False, show=False, plotBackend='vispy',
        plotInterval=frame_stride, store=args.record and not analytic,
        storeMode='trajectory', exportInterval=0.00025 if stock_physics or spec.scheme == 'DualSPHysics' else 0.001, progress=args.progress,
        exportRoot=str(output),
        params={'markerSize': 3} if args.record else {},
    )
    spec.save(output / 'caseSpec.json')
    if args.probe_output_times:
        case, save_probes = record_native_probes(case, output, args.probe_output_times, args.velocity_stride)
    result = run(case, spec)
    if args.probe_output_times:
        save_probes()
    rows = result.trajectory
    (output / 'trajectory.json').write_text(json.dumps(rows) + '\n')
    samples = [row for row in rows if row['step'] >= 0]
    if args.stock_timesteps:
        assert len(samples) == len(times) - 1
        assert all(abs(row['t'] - t) <= 1e-12 for row, t in zip(samples, times[1:], strict=True))
    for row in samples:
        for gauge in range(len(setup['gauge_heights_m'])):
            if f'pProbe{gauge}Star' not in row:
                raise RuntimeError(f"Missing pressure for gauge {gauge + 1} at step {row['step']}")
    summary = dict(**setup, steps=result.nSteps, end_time_s=rows[-1]['t'],
                   diverged=result.diverged, stop_reason=result.stopReason,
                   pressure_samples=len(samples),
                   max_penetrating=max(row.get('nPenetrating', 0) for row in rows))
    if frames:
        if frames[-1][0] != rows[-1]['t']:
            record(result.ctx, result.state)
        write_time_series_pvd(output / 'particles' / 'trajectory.pvd', frames)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    if args.record and not encodeFrames(result.ctx.imagePath, str(output), gif=False):
        raise RuntimeError('The runner did not encode a velocity video')
    return int(result.diverged)


if __name__ == '__main__':
    sys.exit(main())
