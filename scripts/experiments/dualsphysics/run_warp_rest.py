"""Run registered warpSPH schemes on sampled native rest and sloshing states."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from stock_options import stock_options


def native_state(run, tools, output, case, boundary):
    if case == 'sloshing':
        subprocess.run([str(tools/'PartVTK_linux64'), '-dirdata', str(run/'data'), '-last:0',
                        '-savecsv', str(output/'release'), '-vars:-all,+idp,+type,+rhop,+vel'],
                       check=True, stdout=subprocess.DEVNULL)
        path, header = output/'release_0000.csv', 4
    else:
        path, header = run/'data/PartCsv_0000.csv', 1
    state = np.loadtxt(path, delimiter=';', skiprows=header, usecols=(0, 2, 3, 4, 6, 7, 8))
    state = state[np.argsort(state[:, 2])]
    walls = state[:, -1] != 3
    normals = None
    if boundary is None or boundary.density != 'dualsphysicsDBC':
        raw = (run/'CfgInit_NormalsGhost.vtk').read_bytes()
        coordinates = re.search(rb'POINTS (\d+) float\n', raw)
        n = int(coordinates[1])
        wp = np.frombuffer(raw, dtype='>f4', offset=coordinates.end(), count=3*n).reshape(n, 3)[:, (0, 2)]
        ids = re.search(rb'SCALARS Idp int\nLOOKUP_TABLE default\n', raw)
        wi = np.frombuffer(raw, dtype='>i4', offset=ids.end(), count=n)
        normals = re.search(rb'Normal 3 \d+ float\n', raw)
        wn = np.frombuffer(raw, dtype='>f4', offset=normals.end(), count=3*n).reshape(n, 3)[:, (0, 2)]
        order = np.argsort(wi)
        np.testing.assert_array_equal(state[walls, 2], wi[order])
        np.testing.assert_allclose(state[walls, :2], wp[order], atol=2e-7, rtol=0)
        normals = wn[order].astype('f8')
    return state[~walls], state[walls], normals


def run_case(args):
    import torch
    from warpSPH.cases.freeSurface.sloshingTank import sloshingTankCase
    from warpSPH.configurations.region import ParticleRegion, RegionType, BCType
    from warpSPH.enumTypes import EquationOfState
    from warpSPH.geometry import ParticleSet
    from warpSPH.initializers import initializeWeaklyCompressibleSimulation
    from warpSPH.math.interpolation import RegularGridInterpolator
    from warpSPH.regions.domainSDF import sampleDomainSDF
    from warpSPH.rigidBody import attachRigidBodies, withRoster
    from warpSPH.runner import CaseSpec, run
    from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS

    output = args.output.resolve()
    output.mkdir(parents=True)
    native = args.native.resolve()
    xml = ET.parse(native.parent/('TC10.xml' if args.case == 'sloshing' else 'Case.xml')).getroot()
    boundary = stock_options(xml) if args.scheme == 'DualSPHysics' else None
    constants = xml.find('execution/constants')
    props = {k: float(constants.find(k).get('value')) for k in ('dp', 'h', 'rhop0', 'b', 'gamma', 'massfluid', 'massbound')}
    fluid, walls, normals = native_state(native, args.tools.resolve(), output, args.case, boundary)
    tracked = None
    if args.track_native_id is not None:
        matches = np.flatnonzero(fluid[:, 2] == args.track_native_id)
        if len(matches) != 1:
            raise ValueError(f'Expected one fluid particle with native ID {args.track_native_id}')
        tracked = int(matches[0])
    dp, support, rho0, gamma = (props[k] for k in ('dp', 'h', 'rhop0', 'gamma'))
    support *= 2
    c0 = (gamma*props['b']/rho0)**.5
    periodic = args.case in ('ferrand-pipe', 'periodic-hydrostatic')
    sloshing = args.case == 'sloshing'
    physical = sloshing and args.drive == 'physical'
    pipe = args.case == 'ferrand-pipe'
    if sloshing:
        lower, upper, duration, dt = (-.45, 0.), (.45, .508), 7.2, .2*(support/2)/c0
        measured = np.loadtxt(args.motion, skiprows=1, usecols=(0, 2, 3, 4))
        measured[:, 1:] = np.deg2rad(measured[:, 1:])
    elif pipe:
        lower, upper, duration, dt = (-.05, 0.), (.05, .21), .25, .0002
    elif periodic:
        lower, upper, duration, dt = (-2., 0.), (2., 2.), 2., .00015775583433864392
    else:
        lower, upper, duration, dt = (-1.2, 0.), (1.2, 1.2), 4., .2*(support/2)/c0
    if args.until is not None:
        duration = args.until
    intervals = .002 if sloshing else (.0002 if pipe else .01)
    next_record = 0.
    setup = {}
    recorded = []
    last_snapshot = {}
    gravity = 0. if pipe else 9.81

    def configure(ctx):
        sloshingTankCase.configureScheme(ctx)
        domain = ctx.config.domain
        interior = ctx.scratch['interiorDomain']
        interior.min, interior.max = domain.min.new_tensor(lower), domain.max.new_tensor(upper)
        domain.periodic[:] = torch.tensor((periodic, False), device=ctx.device)
        domain.min = interior.min - domain.min.new_tensor((0 if periodic else .30, .35))
        domain.max = interior.max + domain.max.new_tensor((0 if periodic else .30, .26))
        ctx.config.dx = dp
        sc = ctx.schemeConfig
        sc.fluid.restDensity = rho0
        sc.fluid.fixedSoundSpeed = c0
        if boundary is None:
            sc.fluid.eosType = EquationOfState.stiffTait
            sc.diffusionParams.approachOnly = True
        else:
            boundary.configure(sc)
        sc.fluid.polytropicExponent = gamma
        sc.surfaceDetectionConfig.active = not pipe
        sc.gravityConfig.magnitude = gravity
        sc.gravityConfig.direction = domain.min.new_tensor((0., -1.))
        if sloshing:
            table = domain.min.new_tensor(measured)
            ctx.scratch['motionInterpolant'] = RegularGridInterpolator(
                (table[:, 0],), table[:, 1:], bounds_error=False, fill_value=None)

    def sampled_region(ctx, rows, kind, mass, sdf, wall_kind=BCType.constant):
        data = torch.as_tensor(rows, dtype=ctx.dtype, device=ctx.device)
        positions = data[:, :2].contiguous()
        rho = data[:, 5].contiguous()
        supports = torch.full_like(rho, support)
        points = ParticleSet(positions, supports, torch.full_like(rho, mass/rho0), rho)
        return ParticleRegion(sdf, kind, points, initialConditions=dict(densities=rho, velocities=data[:, 3:5]),
                              kind=wall_kind)

    def build(ctx):
        interior = ctx.scratch['interiorDomain']
        sdf = lambda x: sampleDomainSDF(x, interior, invert=False)
        if boundary is not None:
            mode = BCType[boundary.velocity]
        else:
            mode = BCType.constant if sloshing or args.case == 'english-wedge' else (
                BCType.freeSlip if args.case.startswith('english-') else BCType.noSlip)
        regions = [
            sampled_region(ctx, fluid, RegionType.Fluid, props['massfluid'], sdf),
            sampled_region(ctx, walls, RegionType.Boundary, props['massbound'], sdf, mode),
        ]
        ctx.config.regions = ctx.schemeConfig.regions = regions
        system = initializeWeaklyCompressibleSimulation(regions, ctx.config, ctx.schemeConfig, ctx.SimulationSystem,
                                                       ctx.SimulationState, verbose=False, ghostPlacement='simple')
        state = system.state
        if normals is not None:
            target = torch.where(state.kinds == 1)[0]
            ghost = state.ghostIndices[target]
            offset = state.positions.new_tensor(normals)
            state.positions[ghost] = state.positions[target]+offset
            state.ghostOffsets[target], state.ghostOffsets[ghost] = -offset, offset
        if physical:
            state = attachRigidBodies(state, regions)
            acceleration_curve = ctx.scratch['motionInterpolant']

            def roll_acceleration(time, like):
                time = torch.as_tensor(time, dtype=like.dtype, device=like.device)
                alpha = acceleration_curve(time.reshape(1))[2]
                return torch.stack((alpha.new_zeros(()), alpha.new_zeros(()), alpha))

            body, centre = state.rigidBodies[0], state.bodyPoses[0, :2]
            body = replace(body, particlePositions=body.particlePositions+centre,
                           ghostParticlePositions=body.ghostParticlePositions+centre,
                           prescribedAcceleration=roll_acceleration)
            system.state = withRoster(state, [body], bodyPoses=torch.zeros_like(state.bodyPoses),
                                      bodyVelocities=state.bodyVelocities, bodyAccelerations=state.bodyAccelerations)
        return system

    def initialize(ctx, system):
        ctx.config.dt = dt
        state = system.state
        for field in ('positions', 'velocities', 'densities'):
            if getattr(state, field).dtype != getattr(torch, args.precision):
                raise ValueError(f'{field} does not use requested {args.precision}')
        setup['precision'] = args.precision
        setup.update(fluid_count=len(fluid), wall_count=len(walls), dp_m=dp, dt_s=dt, support_m=support,
                     c0_m_s=c0, rest_density=rho0, drive=args.drive if sloshing else None,
                     surface_detection=ctx.schemeConfig.surfaceDetectionConfig.active,
                     density_diffusion=ctx.schemeConfig.diffusionParams.densityDiffusionTerm.name,
                     density_delta=ctx.schemeConfig.diffusionParams.densityDelta,
                     viscosity_alpha=ctx.schemeConfig.diffusionParams.inviscidAlpha,
                     wall_density=ctx.schemeConfig.mdbcDensityScheme,
                     wall_velocity=ctx.config.regions[1].kind.name,
                     eos=ctx.schemeConfig.fluid.eosType.name, pressure_force=ctx.schemeConfig.pressureForceTerm.name,
                     initial_sha256={k: sha256(getattr(state, k).detach().cpu().numpy().tobytes()).hexdigest()
                                     for k in ('positions', 'velocities', 'masses', 'densities', 'supports', 'ghostOffsets')})
        (output/'setup.json').write_text(json.dumps(setup, indent=2)+'\n')

    def excitation(ctx, system, step):
        # Advance the standard sloshing effective-gravity input on accepted times.
        lookup = ctx.scratch['motionInterpolant']
        time = torch.as_tensor(system.t, dtype=ctx.dtype, device=ctx.device)
        theta = lookup(time.reshape(1))[0]
        ctx.schemeConfig.gravityConfig.direction.copy_(-torch.stack((theta.sin(), theta.cos())))

    def checkpoint(ctx, system, completed):
        if sloshingTankCase.acceptedStep is not None:
            sloshingTankCase.acceptedStep(ctx, system, completed)
        if completed in args.checkpoint_steps:
            from warpSPH.io.export import exportSimulationSystem
            exportSimulationSystem(output, f'step_{completed}', ctx.scheme, system,
                                   extraData={'completed_steps': completed}, acceptedTime=ctx.readTime(system))

    def observe(ctx, system):
        nonlocal next_record, last_snapshot
        time = ctx.readTime(system)
        if not args.every_step and time + 1e-10 < next_record:
            return {}
        next_record += intervals
        state = system.state
        pos, mass, rho, velocity = (getattr(state, key)[:len(fluid)] for key in
                                    ('positions', 'masses', 'densities', 'velocities'))
        pressure = weaklyCompressibleEOS(state, ctx.schemeConfig)[:len(fluid)]
        if physical:
            theta = system.state.bodyPoses.reshape(-1, 3)[0, 2]
            c, s = theta.cos(), theta.sin()
            x, z = pos.unbind(dim=1)
            pos = torch.stack((c*x+s*z, c*z-s*x), dim=1)
        else:
            theta = rho.new_zeros(())
        x, z = pos.unbind(dim=1)
        gap = z if not periodic else (torch.minimum(z, .21-z) if pipe else z)
        if not periodic:
            gap = torch.minimum(gap, upper[0]-x.abs())
            if sloshing:
                gap = torch.minimum(gap, upper[1]-z)
            elif args.case not in ('english-flat-archive',):
                slope = .24/.2773 if args.case.endswith('archive') else 1.
                wedge = .24 - slope*x.abs()
                gap = torch.minimum(gap, torch.where(wedge > 0, (z-wedge)/(1+slope*slope)**.5, z))
        speed2 = velocity.square().sum(dim=1)
        values = [theta, (mass/rho).sum(), speed2.mean().sqrt(), speed2.max().sqrt(),
                  .5*(mass*speed2).sum(), gap.min(), (gap < 0).sum()]
        for height in (.093, .091) if sloshing else ():
            probe = pos.new_tensor((-.45, height))
            q = ((pos-probe).norm(dim=1)/support).clamp(max=1.)
            weights = (mass/rho) * (7/(torch.pi*support**2)) * (1-q)**4 * (1+4*q)
            sw = weights.sum()
            values.append(torch.where(sw >= .01, (weights*pressure).sum()/sw, sw.new_zeros(())))
        keys = ['theta_rad', 'volume_m2', 'rms_speed_m_s', 'maxVelocity', 'kinetic_energy',
                'min_clearance_m', 'outside_count']
        if sloshing:
            keys.extend(('gauge93_pa', 'gauge91_pa'))
        if tracked is not None:
            values.extend((x[tracked], z[tracked], gap[tracked], velocity[tracked, 0],
                           velocity[tracked, 1], rho[tracked], pressure[tracked]))
            keys.extend(('tracked_x_m', 'tracked_z_m', 'tracked_gap_m',
                         'tracked_world_vx_m_s', 'tracked_world_vz_m_s', 'tracked_density_kg_m3',
                         'tracked_pressure_pa'))
        row = dict(zip(keys, torch.stack(values).tolist(), strict=True))
        if tracked is not None:
            # Fluid is initialized in sorted native ID order and keeps its UID.
            tracked_uid, worst_uid = torch.stack((state.UIDs[tracked], state.UIDs[gap.argmin()])).tolist()
            assert tracked_uid == tracked
            row['tracked_native_id'] = args.track_native_id
            row['worst_native_id'] = int(fluid[worst_uid, 2])
        recorded.append(dict(time_s=time, **row))
        last_snapshot = dict(x=x.detach(), z=z.detach(), pressure=pressure.detach())
        return row

    case = replace(sloshingTankCase, configureScheme=configure, buildSystem=build, initialConditions=initialize,
                   acceptedStep=checkpoint if args.checkpoint_steps else sloshingTankCase.acceptedStep,
                   postStep=excitation if sloshing and not physical else None, diagnostics=observe)
    spec = CaseSpec(caseName=case.name, scheme=args.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(scheme=args.scheme, device=args.device, precision=args.precision, kernel='Wendland2',
                       nx=round((upper[0]-lower[0])/dp), L=upper[0]-lower[0], n_h=4., tLimit=duration,
                       adaptiveDt=False, dt=dt, cudaGraph=args.graph, pipelineOutputs=False,
                       plot=False, video=False, store=False, progress=True, exportRoot=str(output),
                       params=dict(rollDataFile=str(args.motion.resolve()), shifting=False, noPenShift=boundary.contact if boundary else 'off',
                                   inviscid=True, alpha=.01),
                       schemeOverrides={'pressureForceTerm': 'nonConservative'} if args.scheme == 'deltaSPH' else {})
    if args.resume is not None:
        import h5py
        with h5py.File(args.resume, 'r') as saved:
            completed = int(saved.attrs['completed_steps'])
            next_record = float(saved.attrs['time'])
        setup.update(resumed_from=str(args.resume.resolve()), start_time_s=next_record, start_step=completed)
        spec = spec.merged(resumeFrom=str(args.resume.resolve()), resumeStepOffset=completed)
    spec.save(output/'caseSpec.json')
    if args.trace_stages:
        from trace_sloshing_stage import record_stages
        if tracked is None or not physical:
            raise ValueError('Stage tracing requires a tracked particle in the physically moving tank')
        with record_stages(output/'stages.json', tracked):
            result = run(case, spec)
    else:
        result = run(case, spec)
    if not recorded or recorded[-1]['time_s'] < float(result.state.t):
        next_record = float(result.state.t)
        observe(result.ctx, result.state)
    if last_snapshot:
        endpoint = {k: v.cpu().numpy() for k, v in last_snapshot.items()}
        final = result.state.state
        # Fluid is the first region and is initialized in sorted native ID order.
        fluid_uids = final.UIDs[:len(fluid)].detach().cpu().numpy()
        np.testing.assert_array_equal(np.sort(fluid_uids), np.arange(len(fluid)))
        endpoint['native_id'] = fluid[fluid_uids, 2].astype(np.int64)
        endpoint['velocity_m_s'] = final.velocities[:len(fluid)].detach().cpu().numpy()
        if final.surfaceIndicators is not None:
            endpoint['surface'] = final.surfaceIndicators[:len(fluid)].bool().detach().cpu().numpy()
        np.savez_compressed(output/'endpoint.npz', **endpoint)
    (output/'trajectory.json').write_text(json.dumps(recorded, indent=2, allow_nan=False)+'\n')
    summary = dict(**setup, scheme=args.scheme, frames=len(recorded), steps=result.nSteps, wall_seconds=result.wallTime,
                   end_time_s=float(result.state.t), stop_reason=result.stopReason, diverged=result.diverged)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('case', choices=('sloshing', 'ferrand-pipe', 'periodic-hydrostatic', 'english-wedge',
                                         'english-wedge-archive', 'english-flat-archive'))
    parser.add_argument('scheme', choices=('deltaSPH', 'DualSPHysics'))
    parser.add_argument('--warp-source', type=Path, required=True)
    parser.add_argument('--tools', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--motion', type=Path,
                        default=Path('../warpSPH/examples/sloshingTank/SPHERIC_TestCase10/data_files/lateral_water_1x.txt'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--drive', choices=('effective-gravity', 'physical'), default='effective-gravity')
    parser.add_argument('--until', type=float)
    parser.add_argument('--checkpoint-steps', nargs='+', type=int, default=(), help='Save accepted full states at these completed steps')
    parser.add_argument('--resume', type=Path, help='Start from a saved full state of this benchmark')
    parser.add_argument('--every-step', action='store_true', help='Record each accepted step during short replays')
    parser.add_argument('--trace-stages', action='store_true', help='Measure the tracked particle force and density-rate terms')
    parser.add_argument('--track-native-id', type=int, help='Record one fluid particle and the least wall clearance at each sample')
    parser.add_argument('--graph', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    sys.meta_path[:] = [finder for finder in sys.meta_path if type(finder).__module__ != '_warpSPH_editable']
    sys.path.insert(0, str(args.warp_source.resolve()/'src'))
    import warpSPH
    assert Path(warpSPH.__file__).is_relative_to(args.warp_source.resolve())
    run_case(args)
