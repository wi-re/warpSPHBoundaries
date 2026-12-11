"""Compare no-slip wall reactions in an obstacle-free periodic δ+-SPH channel.

Run once for each wall model, writing each run to a same-named subdirectory,
then pass their parent directory to plot_channel_drag.py. Reactions are
streamwise forces on the walls per unit depth, positive with the flow.

For the Re=10 startup use ``sampled --poiseuille`` and plot_poiseuille.py.
Use ``--shifting`` to enable the standard shift in that preset.
Add ``--shift-corrections`` to enable its density and velocity corrections
and set the field-projection flag.
For the read-only paper wall evaluation use ``scalar --poiseuille
--frozen-wall-probes``. That command uses the same case setup and lattice.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

from run_pcbi_tank import experiment_solver


def run_channel(output, model, nx, end_time, steps, video, *, shifting=True, audit_transverse=False,
                poiseuille=False, frozen_probe=False, shift_corrections=False, contact='impulse',
                dualsphysics=False, kernel=None, contact_probe=None, device='cuda:0'):
    import torch
    from check_mirrored_hydrostatic_tank import filled_strip, fixed_tank_walls
    from warpSPH.cases.boundaries.channelFlow import openFlowCase
    from warpSPH.cases.common.plotting import Field, particlePlot
    from warpSPH.cases.freeSurface.dambreak import dambreakTimestep, prepareRegions
    from warpSPH.configurations.region import BCType, RegionType
    from warpSPH.enumTypes import EquationOfState
    from warpSPH.initializers import initializeWeaklyCompressibleSimulation
    from warpSPH.modules.deltaSPH.elementWall import requireAffineViscosityWall
    from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
    from warpSPH.modules.deltaSPH.wp_viscosityDelta import alphaToNu
    from warpSPH.rigidBody import attachRigidBodies
    from warpSPH.rigidBody.loads import BodyLoadChannel
    from warpSPH.runner import CaseSpec, run
    from warpSPHBoundaries import fluxbridge as fb
    from warpSPHCore import OperationDirection, get_torch_precision

    audit = None
    if audit_transverse:
        from cylinder_wake_energy import WakeEnergy

        audit = WakeEnergy(output)
    previous_transverse = None
    output.mkdir(parents=True, exist_ok=True)
    # Chiron et al. §8.2 defines the fluid, gap and forcing. The streamwise
    # period follows the same Re=10 test in Eirís et al. §5.4.
    gap, period, initial_bulk = (1., .5, 0.) if poiseuille else (.0625, .125, .25)
    poiseuille_nu, poiseuille_acceleration = .1, .8
    # The artificial-viscosity coefficient is proportional to alpha * H.
    # Keep that product at the 16-row value when changing resolution.
    alpha_at_reference_spacing = .01
    reference_rows = 16
    overrides = dict(mdbcNoPenShiftMode=contact, elementMirrorPressure=True,
                     pressureForceTerm='nonConservative')
    if poiseuille:
        overrides['diffusionParams'] = {'viscousTerm': 'morris1997'}
    if dualsphysics:
        overrides['timeCentredContinuity'] = False
        overrides['diffusionParams'] = {'densityDiffusionTerm': 'dualsphysicsDDT1', 'viscousTerm': 'dualsphysicsLaminar'}
        if kernel == 'CubicSpline':
            overrides['pressureForceTerm'] = 'dualsphysicsCubic'
    base = CaseSpec(caseName=openFlowCase.name, scheme=openFlowCase.scheme,
                    params=dict(openFlowCase.params)).merged(**openFlowCase.defaults)
    spec = base.merged(
        caseName='poiseuille' if poiseuille else 'channel-drag', nx=nx, L=gap, tLimit=end_time, nSteps=steps,
        device=device, precision=str(get_torch_precision()).removeprefix('torch.'),
        kernel=kernel or ('Wendland2' if poiseuille else 'Wendland4'), cudaGraph=False,
        exportRoot=str(output), plot=video, video=video, plotBackend='vispy', show=False,
        plotInterval=max(1, round((100 if poiseuille else 180) * nx / (50 if poiseuille else reference_rows))),
        progress=True, quiet=True, store=False,
        stallProgress=1e-3,
        velocityAlarmPlotInterval=1,
        params=dict(W=period, band=5, fillRatio=1., fluidWidth=1., semiPeriodic=True,
                    fullyPeriodic=False, hydrostaticInit=False, enableNoise=False,
                    enableFreestream=False, enableKolmogorovForcing=False, obstacleActive=False,
                    disableGravity=True, alignBoundaryLattice=False, shifting=shifting, wallBC='noSlip',
                    referenceVelocity=1., machTarget=.1,
                    inviscid=not poiseuille, nu=poiseuille_nu if poiseuille else 0.,
                    alpha=alpha_at_reference_spacing * nx / reference_rows),
        schemeOverrides=overrides,
    )
    if dualsphysics:
        # Padding adds an endpoint row to each sampled wall. Four interior
        # padding bands therefore give the five GenCase wall rows.
        spec = spec.merged(dt=1 / 1024, adaptiveDt=False, params={'shiftScheme': 'dualsphysicsFull', 'band': 4})
    setup = {}
    profiles = []
    profile_times = iter((0., .5, 1., 2., 5., 10.)) if poiseuille else iter(())
    next_profile_time = next(profile_times, None)
    profile_speeds = iter(()) if poiseuille else iter((.35, .40))
    next_profile_speed = next(profile_speeds, None)
    channels = [BodyLoadChannel.pressure, BodyLoadChannel.viscous]

    def configure(ctx):
        openFlowCase.configureScheme(ctx)
        if shift_corrections:
            ctx.schemeConfig.shiftProperties.correctdrhodt = True
            ctx.schemeConfig.shiftProperties.correctdvdt = True
            ctx.schemeConfig.shiftProperties.projectQuantities = True
        if poiseuille:
            ctx.schemeConfig.fluid.eosType = EquationOfState.stiffTait
            ctx.schemeConfig.fluid.polytropicExponent = 7.
        ctx.config.domain.periodic[1] = False
        # The nonperiodic sampler includes endpoints. An extra half cell of
        # padding on each side puts both physical walls between lattice rows.
        ctx.config.domain.min[1] -= ctx.config.dx / 2
        ctx.config.domain.max[1] += ctx.config.dx / 2

    def build(ctx):
        regions = prepareRegions(ctx)
        if model != 'sampled':
            regions = [region for region in regions if region.type == RegionType.Fluid]
        ctx.config.regions = ctx.schemeConfig.regions = regions
        system = initializeWeaklyCompressibleSimulation(
            regions, ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False)
        if model == 'sampled':
            system.state = attachRigidBodies(system.state, regions)
        else:
            domain = ctx.config.domain
            interior = ctx.scratch['interiorDomain']
            walls = []
            for y, outer in ((interior.min[1], domain.min[1]), (interior.max[1], domain.max[1])):
                start = torch.stack((domain.min[0], y))
                end = torch.stack((domain.max[0], y))
                outer_start = torch.stack((domain.min[0], outer))
                outer_end = torch.stack((domain.max[0], outer))
                segments = round(period / (2 * ctx.config.dx))
                triangles, exposed = filled_strip(start, end, outer_start, outer_end, segments)
                walls.append(fb.Discretization('triangles', triangles, exposed_edges=exposed))
            system.state = fixed_tank_walls(system.state, walls)
        return system

    def initialize(ctx, system):
        openFlowCase.initialConditions(ctx, system)
        if dualsphysics:
            ctx.config.dt = ctx.spec.dt
        state = system.state
        fluid = state.kinds == 0
        heights = state.positions[:, 1] / gap + .5
        profile = heights * (1 - heights)
        mass = state.masses[fluid].sum()
        profile_mean = (state.masses[fluid] * profile[fluid]).sum() / mass
        state.velocities[fluid, 0] = initial_bulk * profile[fluid] / profile_mean

        support = float(state.supports[fluid][0])
        c0 = ctx.schemeConfig.fluid.fixedSoundSpeed
        alpha = ctx.schemeConfig.diffusionParams.inviscidAlpha
        # Use the same finite drive in all runs. This conversion sets its
        # scale, independent of the kernel packing factor in the actual law.
        drive_scale = poiseuille_nu if poiseuille else alphaToNu(alpha, c0, support, 2)
        acceleration = poiseuille_acceleration if poiseuille else 12 * drive_scale * initial_bulk / gap**2
        ctx.schemeConfig.bodyForce = (acceleration, 0.)
        if model == 'projected':
            requireAffineViscosityWall(state, ctx.config, ctx.schemeConfig, projected=True)

        assert ctx.config.domain.periodic.tolist() == [True, False]
        assert not ctx.schemeConfig.surfaceDetectionConfig.active
        assert all(body.kind.name == 'noSlip' for body in state.rigidBodies)
        expected_count = nx * round(period / ctx.config.dx)
        assert int(fluid.sum()) == expected_count, (int(fluid.sum()), expected_count, ctx.config.dx)
        setup.update(model=model, period=period, gap=gap, dx=ctx.config.dx, support=support,
                     contact=ctx.schemeConfig.mdbcNoPenShiftMode,
                     shifting=ctx.schemeConfig.shiftProperties.active,
                     shift_corrections=shift_corrections,
                     viscosity_term=('artificial' if ctx.schemeConfig.diffusionParams.inviscid
                                     else ctx.schemeConfig.diffusionParams.viscousTerm.name),
                     eos=ctx.schemeConfig.fluid.eosType.name,
                     rest_density=ctx.schemeConfig.fluid.restDensity,
                     fluid_count=int(fluid.sum()), fluid_mass=float(mass), initial_bulk=initial_bulk,
                     body_acceleration=acceleration, drive=float(mass) * acceleration,
                     drive_scale_nu=drive_scale, c0=c0, alpha=alpha, initial_dt=float(ctx.config.dt),
                     fluid_initial_sha256={name: sha256(getattr(state, name)[fluid].cpu().numpy().tobytes()).hexdigest()
                                           for name in ('positions', 'velocities', 'masses', 'supports', 'densities')})
        if not contact_probe and (dualsphysics or (poiseuille and not video)):
            from warpSPH.runner import resolvedConfiguration
            manifest = resolvedConfiguration(ctx)
            (output / 'resolvedConfiguration.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if dualsphysics and not contact_probe:
            import numpy as np
            physical = state.kinds != 2   # Ghost evaluation sites have no DualSPHysics particle ID.
            np.savez(output / 'initial.npz', **{
                key: getattr(state, key)[physical].detach().cpu().numpy()
                for key in ('positions', 'velocities', 'densities', 'masses', 'supports', 'kinds')})
            setup.update(kernel=ctx.config.kernel.name, density_diffusion=ctx.schemeConfig.diffusionParams.densityDiffusionTerm.name,
                         shift_scheme=ctx.schemeConfig.shiftProperties.scheme.name, dualsphysics=True)
        if not contact_probe:
            print(json.dumps(setup), flush=True)

        # Same stage-load tap as the cylinder benchmark. Keep the device values
        # until the case diagnostics read them together with the accepted state.
        step = ctx.stepFunction
        ctx.scratch['dragSampleDue'] = True

        def measure_stage(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            if audit is not None and ctx.scratch['dragSampleDue']:
                old_profile = sys.getprofile()
                try:
                    sys.setprofile(audit.trace)
                    result = step(system, dt, config, schemeConfig, verbose, stageIndex)
                finally:
                    sys.setprofile(old_profile)
                ctx.scratch['transverseKickDt'] = 2 * dt  # full symplectic Euler kick from its midpoint stage
            else:
                result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            loads = result[-1]
            if model == 'sampled':
                if not ctx.scratch['dragSampleDue']:
                    return result
                # Replay only the boundary-to-fluid subset of the stage's
                # usual viscosity operation. Sampled viscosity has no load
                # channel in the solver. Negate the fluid's wall force.
                _, adjacency, state = result[:3]
                acceleration = computeVelocityDiffusion(
                    state, config, schemeConfig, adjacency, operationMode=OperationDirection.BoundaryToFluid,
                    boundaryVelocitiesPrepared=True, wallKinds=(BCType.noSlip,), time=system.t)
                reaction = -(state.masses * acceleration[:, 0]).masked_fill(state.kinds != 0, 0).sum()
                pressure = loads.bodies[:, BodyLoadChannel.pressure, 0].sum()
                force_x = torch.stack((pressure, reaction))[None, :]
                measured = loads.measured[:, BodyLoadChannel.pressure].all()
            else:
                force_x = loads.bodies[:, channels, 0]
                measured = loads.measured[:, channels].all()
            ctx.scratch.setdefault('initialWallDrag', force_x)
            ctx.scratch['wallDrag'] = (force_x, measured, system.t)
            return result

        ctx.bundle = replace(ctx.bundle, stepFunction=measure_stage)

    def observe(ctx, system):
        nonlocal next_profile_speed, next_profile_time, previous_transverse
        state = system.state
        fluid = state.kinds == 0
        x_velocity, y_velocity = state.velocities[fluid].unbind(dim=1)
        masses = state.masses[fluid]
        y = state.positions[fluid, 1]
        speed = state.velocities[fluid].norm(dim=1)
        fields = [(masses * x_velocity).sum() / masses.sum(), y.abs().max(), speed.max(),
                  y_velocity.square().mean().sqrt()]
        keys = ['bulk_speed', 'max_abs_y', 'maxVelocity', 'rms_crossflow']
        distance = gap / 2 - y.abs()
        for key, mask in (('wall_band', distance <= setup['support']), ('central_half', distance >= gap / 4)):
            weights = masses * mask
            fields.append(((weights * y_velocity.square()).sum() / weights.sum()).sqrt())
            keys.append(f'rms_crossflow_{key}')
        sample = ctx.scratch.pop('wallDrag', None)
        if sample is not None:
            force, measured, stage_time = sample
            pressure, viscous = force.sum(dim=0)
            fields.extend((pressure, viscous, measured, stage_time))
            keys.extend(('pressure_drag', 'viscous_drag', 'loads_measured', 'force_time'))
            if force.shape[0] == 2:
                fields.extend(force[:, 1].unbind())
                keys.extend(('bottom_viscous_drag', 'top_viscous_drag'))
        if audit is not None:
            if audit.stage is not None and previous_transverse is not None:
                # Kinetic work of the full kick, using the mean of the two
                # accepted velocities. The closure includes any contact impulse.
                stage = audit.stage
                mean_v = .5 * (y_velocity + previous_transverse)
                if model == 'sampled':
                    # Sampled walls are already part of both particle operators.
                    pressure_y = stage['dvdt_pressure'][fluid, 1]
                    viscous_y = stage['dvdt_diss'][fluid, 1]
                    accepted_y = (y_velocity - previous_transverse) / ctx.scratch['transverseKickDt']
                    for label, acceleration in (('pressure', pressure_y), ('viscosity', viscous_y),
                                                ('accepted', accepted_y)):
                        fields.append((masses * mean_v * acceleration).sum() / masses.sum())
                        keys.append(f'transverse_power_{label}')
                    fields.append((accepted_y - pressure_y - viscous_y).abs().max())
                    keys.append('transverse_acceleration_closure_max')
                else:
                    midpoint_y = stage['currentState'].positions[:, 1]
                    weights = masses * (gap / 2 - midpoint_y.abs() <= setup['support'])
                    wall_pressure = stage['wallPressure'][:, 1]
                    wall_viscosity = stage['wallViscosity'][:, 1]
                    accelerations = (stage['dvdt_pressure'][:, 1] - wall_pressure, wall_pressure,
                                     stage['dvdt_diss'][:, 1] - wall_viscosity, wall_viscosity,
                                     (y_velocity - previous_transverse) / ctx.scratch['transverseKickDt'])
                    fields.extend((weights * mean_v * acceleration).sum() / weights.sum()
                                  for acceleration in accelerations)
                    keys.extend(('wall_band_power_fluid_pressure', 'wall_band_power_wall_pressure',
                                 'wall_band_power_fluid_viscosity', 'wall_band_power_wall_viscosity',
                                 'wall_band_power_total'))
                audit.stage = None
            previous_transverse = y_velocity
        values = dict(zip(keys, torch.stack(fields).tolist(), strict=True))
        if not values.pop('loads_measured', True):
            raise RuntimeError('Pressure or viscosity did not measure the wall reaction')
        if next_profile_speed is not None and values['bulk_speed'] >= next_profile_speed:
            record_profile(ctx, system, reference_speed=next_profile_speed,
                           bulk_speed=values['bulk_speed'])
            next_profile_speed = next(profile_speeds, None)
        if next_profile_time is not None and ctx.readTime(system) >= next_profile_time:
            record_profile(ctx, system, reference_time=next_profile_time, bulk_speed=values['bulk_speed'])
            next_profile_time = next(profile_times, None)
        return values

    def accept(ctx, system, step):
        ctx.scratch['dragSampleDue'] = step % 32 == 0

    def record_profile(ctx, system, **label):
        state = system.state
        fluid = state.kinds == 0
        samples = torch.column_stack((state.positions[fluid, 1], state.velocities[fluid, 0],
                                      state.masses[fluid])).tolist()
        if poiseuille:
            label['uids'] = state.UIDs[fluid].tolist()
        profiles.append(dict(t=ctx.readTime(system), samples=samples, **label))

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm')],
                                figsize=(7, 10) if poiseuille else (12, 6))
    case = replace(openFlowCase, configureScheme=configure, buildSystem=build,
                   initialConditions=initialize, timestep=None if dualsphysics else dambreakTimestep, diagnostics=observe,
                   setupPlot=plot, updatePlot=update, acceptedStep=accept, extraData=None)
    if contact_probe:
        from replay_poiseuille_contact import replay_contact
        replay_contact(case, spec, *contact_probe, output)
        return False
    if frozen_probe:
        from probe_poiseuille_walls import probe_sampled_viscosity, probe_walls
        from warpSPH.runner.runner import prepareContext

        ctx = prepareContext(case, spec)
        system = case.buildSystem(ctx)
        case.initialConditions(ctx, system)
        if model == 'sampled':
            probe_sampled_viscosity(output, system, ctx, setup)
        else:
            probe_walls(output, system.state, ctx.config, setup)
        return False
    viewer = None
    try:
        from warpsph_remote.publisher import SimulationPublisher

        viewer = SimulationPublisher(f'Periodic channel drag | {model}', measurements=True)
        registration = dict(run_id=viewer.id, endpoint=viewer.info['endpoint'])
        case = viewer.bind_case(case)
    except Exception as error:
        registration = dict(error=f'{type(error).__name__}: {error}')
    print(f'Viewer {registration}', flush=True)

    try:
        result = run(case, spec)
        if viewer is not None:
            viewer.finish(result.ctx, result.state, result.nSteps)
    except BaseException:
        if viewer is not None:
            viewer.close(status='failed')
        raise
    else:
        if viewer is not None:
            viewer.close(status='failed' if result.diverged else 'completed', message=result.stopReason or '')
    record_profile(result.ctx, result.state, step=result.nSteps)
    report = dict(**setup, steps=result.nSteps, wall_seconds=result.wallTime, diverged=result.diverged,
                  stop_reason=result.stopReason, video=result.videoPath, viewer=registration,
                  initial_wall_drag=result.ctx.scratch['initialWallDrag'].tolist())
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'trajectory.json').write_text(json.dumps(result.trajectory) + '\n')
    (output / 'profiles.json').write_text(json.dumps(profiles) + '\n')
    print(json.dumps(dict(report, final=result.trajectory[-1])), flush=True)
    return result.diverged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('model', choices=('scalar', 'projected', 'sampled'))
    parser.add_argument('--nx', type=int, help='Fluid particle rows across the gap (16, or 50 for Poiseuille)')
    parser.add_argument('--until', type=float, help='End time in seconds (3, or 20 for Poiseuille)')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--shifting', action=argparse.BooleanOptionalAction,
                        help='Control the existing δ+ particle shift (off by default for Poiseuille)')
    parser.add_argument('--contact', choices=('impulse', 'finalize', 'off'),
                        help='Select the existing runner contact policy for the channel comparison')
    parser.add_argument('--shift-corrections', action='store_true',
                        help='Enable the density, velocity and field-projection flags for shifting')
    parser.add_argument('--audit-transverse', action='store_true', help='Measure transverse work of the stage forces on sampled kicks')
    parser.add_argument('--poiseuille', action='store_true', help='Start the published Re=10 benchmark from rest')
    parser.add_argument('--dualsphysics', action='store_true',
                        help='Run the sampled Poiseuille control with DDT1, full shifting, fixed dt and optional contact')
    parser.add_argument('--kernel', choices=('Wendland2', 'CubicSpline'))
    parser.add_argument('--device', default='cuda:0', help='Warp execution device')
    parser.add_argument('--replay-contact', nargs=2, type=Path, metavar=('DUAL_OFF_RUN', 'DUAL_ON_RUN'),
                        help='Replay two DualSPHysics one-step outputs from the same evolved channel state')
    parser.add_argument('--frozen-wall-probes', action='store_true',
                        help='Evaluate the sampled viscosity or analytic reference terms on the frozen Poiseuille lattice')
    args = parser.parse_args()
    if args.replay_contact and not args.dualsphysics:
        parser.error('--replay-contact requires --dualsphysics')
    if args.dualsphysics:
        if args.model != 'sampled' or args.shift_corrections or args.nx not in (None, 50):
            parser.error('--dualsphysics requires the 50-row sampled channel without shift transport corrections')
        if args.contact == 'impulse':
            parser.error('DualSPHysics contact uses --contact finalize. Use --contact off for the control.')
        args.poiseuille = True
    if args.frozen_wall_probes and (not args.poiseuille or args.model == 'projected'):
        parser.error('--frozen-wall-probes requires sampled or scalar --poiseuille')
    nx = args.nx if args.nx is not None else (50 if args.poiseuille else 16)
    until = args.until if args.until is not None else (20. if args.poiseuille else 3.)
    shifting = (args.dualsphysics or args.shift_corrections or not args.poiseuille) if args.shifting is None else args.shifting
    changes = ['projected-wall-viscosity.patch'] if args.model == 'projected' else []
    with experiment_solver(changes=changes):
        return run_channel(args.output.resolve(), args.model, nx, until, args.steps, not args.no_video,
                           shifting=shifting,
                           audit_transverse=args.audit_transverse, poiseuille=args.poiseuille,
                           frozen_probe=args.frozen_wall_probes, shift_corrections=args.shift_corrections,
                           contact=args.contact or ('off' if args.dualsphysics else 'impulse'),
                           dualsphysics=args.dualsphysics, kernel=args.kernel, contact_probe=args.replay_contact,
                           device=args.device)


if __name__ == '__main__':
    sys.exit(main())
