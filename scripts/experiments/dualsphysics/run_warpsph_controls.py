"""Run sampled warpSPH controls from existing native DualSPHysics release files."""

import argparse
from bisect import bisect_left
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import torch

from run_dambreak import GEOMETRIES
from warpSPHCases.dualsphysics import stock_options
from run_obstacle_wakes import CASES
from warpSPH.cases.common.weaklyCompressible import shapeSdf
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.cases.wallBounded.movingObstacle import _freestreamBoundary
from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.configurations.region import BCType, ParticleRegion, RegionType
from warpSPH.enumTypes import EquationOfState
from warpSPH.geometry import ParticleSet
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.rigidBody import attachRigidBodies
from warpSPH.rigidBody.loads import BodyLoadChannel
from warpSPH.runner import CaseSpec, run
from warpSPH.utils import buildDomainDescription
from warpSPHCore import get_torch_precision


def native_ghost_offsets(path):
    """Read fixed-particle IDs and signed offsets from the native legacy VTK dump."""
    contents = path.read_bytes()
    marker = re.search(rb'\nPOINTS (\d+) float\n', contents)
    if marker is None:
        raise ValueError(f'Missing native VTK positions in {path}')
    count = int(marker[1])
    positions = np.frombuffer(contents, offset=marker.end(), dtype='>f4', count=3*count).reshape(count, 3)
    ids_marker = b'\nSCALARS Idp int\nLOOKUP_TABLE default\n'
    offset = contents.index(ids_marker)+len(ids_marker)
    ids = np.frombuffer(contents, offset=offset, dtype='>i4', count=count)
    normal_marker = f'\nNormal 3 {count} float\n'.encode()
    offset = contents.index(normal_marker)+len(normal_marker)
    normal = np.frombuffer(contents, offset=offset, dtype='>f4', count=3*count).reshape(count, 3)
    if len(np.unique(ids)) != count or not np.isfinite(normal).all():
        raise ValueError(f'Invalid native VTK normals in {path}')
    return {int(i): np.r_[p[[0,2]], n[[0,2]]] for i,p,n in zip(ids,positions,normal,strict=True)}


def read_native(root, case, partvtk, output, scheme):
    stock_run = root / 'run'
    if not (stock_run / 'Run.csv').is_file():
        stock_run = root / 'run-complete'
    with (stock_run / 'Run.csv').open() as stream:
        receipt = next(csv.DictReader(stream, delimiter=';'))
    file_name = receipt['#RunName']
    boundary = stock_options(ET.parse(root / f'{file_name}.xml').getroot()) if scheme == 'DualSPHysics' else None
    deck = ET.parse(root / f'{file_name}_Def.xml')
    constants = deck.find('casedef/constantsdef')
    parameters = {node.get('key'): node.get('value') for node in deck.findall('execution/parameters/parameter')}
    spacing = float(deck.find('casedef/geometry/definition').get('dp'))
    if case in CASES:
        options = ['-filedata', root / f'{file_name}.bi4']
        initial = output / 'release.csv'
    else:
        options = ['-dirdata', stock_run/'data', '-first:0', '-last:0']
        initial = output / 'release_0000.csv'
    with (output/'release.log').open('w') as log:
        subprocess.run([partvtk.resolve(), *options, '-savecsv', output/'release',
                        '-vars:-all,+vel,+rhop,+idp,+mk,+type'], stdout=log, stderr=subprocess.STDOUT, check=True)
    data = np.loadtxt(initial, delimiter=';', skiprows=4, usecols=(0, 2, 4, 6, 7, 8, 9, 3))
    settings = dict(
        dx=spacing, support=2*float(receipt['H']), end=float(parameters['TimeMax']),
        rho0=float(constants.find('rhop0').get('value')), grace_bounds=case == 'cruchaga',
        c0=float(constants.find('speedsound').get('value')),
        cfl=float(constants.find('cflnumber').get('value')), viscosity=float(parameters['Visco']),
        artificial=parameters['ViscoTreatment'] == '1',
        free_slip=parameters.get('SlipMode', '1') == '3', native_boundary=int(parameters.get('Boundary', 1)),
        fixed_dt=float(parameters.get('DtFixed', 0.)),
    )
    use_mdbc = boundary.density != 'dualsphysicsDBC' if boundary else settings['native_boundary'] == 2
    ghosts = native_ghost_offsets(stock_run/'CfgInit_NormalsGhost.vtk') if use_mdbc else None
    return settings, data, ghosts, boundary


def geometry(case):
    if case in GEOMETRIES:
        width, height, _, _ = GEOMETRIES[case]
        return width, height, None
    if case == 'stokes-array':
        return 1., 1., (0., 0., .2)
    width, height, centre = CASES[case][:3]
    return width, height, (centre-width/2, 0., .5)


def make_sdf(case, width, height, body, mark):
    if body is not None:
        x, y, radius = body
        if case.startswith('square'):
            return shapeSdf('box', args=[[radius, radius]], offset=(x, y))
        return shapeSdf('circle', args=[radius], offset=(x, y))
    if case == 'cruchaga' and mark == 13:
        return shapeSdf('box', args=[[.0285, .0285]], offset=(.285, .0285))
    axes = {10: (1, 0., 1.), 11: (0, 0., 1.), 12: (0, width, -1.), 13: (1, height, -1.)}
    axis, face, direction = axes[mark]

    def plane(x):
        normals = torch.zeros_like(x)
        normals[:, axis] = direction
        return direction * (x[:, axis]-face), normals

    return plane


def measure(case, scheme, out, settings, release, ghosts, boundary, duration, device, graph, clocks):
    if clocks is not None:
        with clocks.open() as stream:
            recorded = np.loadtxt((line.removeprefix('ACCEPTED_DT,') for line in stream
                                   if line.startswith('ACCEPTED_DT,')), delimiter=',')
        starts, increments = recorded[:, 1:3].T
        np.testing.assert_array_equal(recorded[:,0], np.arange(len(starts)))
        np.testing.assert_array_equal(starts[:-1]+increments[:-1], starts[1:])
        times = [*starts, starts[-1]+increments[-1]]
        increments = [*increments, min(recorded[-1,3:5])]
        if get_torch_precision() != torch.float64:
            raise ValueError('Native adaptive timestep replay requires FP64')
    dx, support = settings['dx'], settings['support']
    width, height, body = geometry(case)
    is_wake = case in CASES
    is_dam = body is None
    native_kind = settings['native_boundary']
    match_dt = settings['fixed_dt']
    samples = []
    next_sample = 0.
    forces = {}
    observed_initial = {}
    stock_wall = release[release[:,5] != 3]
    stock_wall = stock_wall[np.argsort(stock_wall[:,6], kind='stable')]
    ghost_offsets = None
    if ghosts is not None:
        verified = np.stack([ghosts[int(i)] for i in stock_wall[:,7]])
        np.testing.assert_allclose(stock_wall[:,:2], verified[:,:2], atol=2.e-6, rtol=0)
        ghost_offsets = verified[:,2:]
        if boundary is None and np.linalg.norm(ghost_offsets, axis=1).min() == 0:
            raise ValueError('At least one native boundary site has no normal')
    if not is_dam:
        release[:, 0] -= width/2
        if case == 'stokes-array':
            release[:, 1] -= height/2
        elif is_wake:
            release[release[:, 5] == 3, 2] = 1.

    def configure(ctx):
        domain = buildDomainDescription(width, 2, not is_dam, ctx.device, ctx.dtype)
        if is_dam:
            lo, hi = (-5*dx, -5*dx), (width+5*dx, max(height+5*dx, 1.2 if settings['grace_bounds'] else 0.))
        else:
            lo, hi = (-width/2, -height/2), (width/2, height/2)
        domain.min[:], domain.max[:] = domain.min.new_tensor(lo), domain.max.new_tensor(hi)
        ctx.config.domain = domain
        ctx.config.dx = dx
        model = ctx.schemeConfig
        model.fluid.restDensity = settings['rho0']
        model.fluid.fixedSoundSpeed = settings['c0']
        if boundary is None:
            model.fluid.eosType = EquationOfState.stiffTait
            model.diffusionParams.inviscid = settings['artificial']
            if settings['artificial']:
                model.diffusionParams.inviscidAlpha = settings['viscosity']
                model.diffusionParams.approachOnly = True
            else:
                model.diffusionParams.viscidNu = settings['viscosity']
        else:
            boundary.configure(model)
        model.fluid.polytropicExponent = 7.
        model.surfaceDetectionConfig.active = is_dam
        model.shiftProperties.active = False
        model.gravityConfig.active = is_dam or case == 'stokes-array'
        model.gravityConfig.type = GravityType.Directional
        model.gravityConfig.direction = [0., -1.] if is_dam else [1., 0.]
        model.gravityConfig.magnitude = 9.81 if is_dam else .03
        if is_wake:
            model.boundaryConditions = [_freestreamBoundary(width/2, support, 1.)]

    def build(ctx):
        data = torch.as_tensor(release, device=ctx.device, dtype=ctx.dtype)
        fluid = data[:, 5] == 3
        wall = ~fluid
        if not fluid.any() or not wall.any():
            raise ValueError('Native release must contain fluid and fixed wall sites')

        def region(rows, sdf, kind):
            p = data[rows]
            density = p[:, 4].contiguous()
            position = p[:, :2].contiguous()
            particles = ParticleSet(position, torch.full_like(density, support),
                                    torch.full_like(density, dx**2), density)
            fields = {'velocities': p[:, 2:4].contiguous(), 'densities': density}
            if boundary is None:
                pressure = settings['rho0']*settings['c0']**2/7*((density/settings['rho0'])**7-1)
                fields['pressures'] = lambda _: pressure
            category = RegionType.Fluid if kind is None else RegionType.Boundary
            return ParticleRegion(sdf, category, particles, None, fields, kind or BCType.zeros)

        void = shapeSdf('box', args=[[2*width, 2*height]], offset=(0., 0.))
        regions = [region(fluid, void, None)]
        kind = BCType[boundary.velocity] if boundary else (BCType.freeSlip if settings['free_slip'] else BCType.noSlip)
        for mk in sorted(set(release[release[:, 5] != 3, 6].astype(int))):
            regions.append(region(wall & (data[:, 6] == mk), make_sdf(case, width, height, body, mk), kind))
        ctx.config.regions = ctx.schemeConfig.regions = regions
        ctx.scratch['regions'] = regions
        return initializeWeaklyCompressibleSimulation(regions, ctx.config, ctx.schemeConfig,
                                                       ctx.SimulationSystem, ctx.SimulationState)

    def initialize(ctx, system):
        # Keep the release arrays from PartVTK. The sampled body roster carries
        # the normal wall fields and produces the solver's own load returns.
        state = system.state
        if boundary is not None:
            state.pressures = weaklyCompressibleEOS(state, ctx.schemeConfig)
        observed_initial['native_ghost_sites'] = 0
        if ghost_offsets is not None:
            wall = torch.nonzero(state.kinds == 1).flatten()
            ghost = state.ghostIndices[wall]
            expected = stock_wall[:,:2].copy()
            if not is_dam:
                expected[:,0] -= width/2
                if case == 'stokes-array':
                    expected[:,1] -= height/2
            torch.testing.assert_close(state.positions[wall], state.positions.new_tensor(expected),
                                       atol=2.e-6, rtol=0)
            assert torch.all(state.kinds[ghost] == 2) and torch.equal(state.ghostIndices[ghost], wall)
            offsets = state.positions.new_tensor(ghost_offsets)
            state.positions[ghost] = state.positions[wall]+offsets
            state.ghostOffsets[ghost] = offsets
            state.ghostOffsets[wall] = -offsets
            observed_initial['native_ghost_sites'] = len(ghost)
        system.state = attachRigidBodies(state, ctx.scratch['regions'])
        state = system.state
        if ghost_offsets is not None:
            error = state.positions[ghost]-state.positions[wall]-offsets
            observed_initial['native_ghost_offset_max_error_m'] = float(error.abs().max())
            torch.testing.assert_close(error, torch.zeros_like(error), atol=2.e-6, rtol=0)
            torch.testing.assert_close(state.ghostOffsets[ghost], offsets, atol=2.e-6, rtol=0)
            torch.testing.assert_close(state.ghostOffsets[wall], -offsets, atol=2.e-6, rtol=0)
        ctx.config.dt = (increments[0] if clocks is not None else
                         match_dt or settings['cfl']*support/2/settings['c0'])
        fluid = state.kinds == 0
        observed_initial.update(fluid=int(fluid.sum()), wall=int((state.kinds == 1).sum()),
                                wall_model=(boundary.density if boundary else 'sampled mDBC'), native_wall_model=native_kind)
        observed_initial['fluid_sha256'] = {name: sha256(getattr(state, name)[fluid].cpu().numpy().tobytes()).hexdigest()
                                             for name in ('positions','velocities','masses','densities','supports')}
        if body is None:
            return
        step = ctx.stepFunction
        forces['last'] = state.positions.new_zeros((2, 2))
        forces['measured'] = torch.zeros(2, device=ctx.device, dtype=torch.bool)
        channels = slice(BodyLoadChannel.pressure, BodyLoadChannel.viscous+1)

        def loads(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            forces['last'].copy_(result[-1].bodies[0, channels, :2])
            forces['measured'].copy_(result[-1].measured[0, channels])
            return result

        ctx.bundle = replace(ctx.bundle, stepFunction=loads)

    def post_step(ctx, system, step):
        if is_wake:
            from warpSPH.modules.boundaryConditions import enforceDirichlet
            enforceDirichlet(system, system.t, ctx.config.dt, ctx.config, ctx.schemeConfig)

    def observe(ctx, system):
        nonlocal next_sample
        t = ctx.readTime(system)
        if t + 1.e-10 < next_sample:
            return {}
        next_sample += .005 if is_dam else .25
        state = system.state
        fluid = state.kinds == 0
        x, z = state.positions[fluid].T
        m, rho = state.masses[fluid], state.densities[fluid]
        u = state.velocities[fluid, 0]
        area = m/rho
        row = dict(time_s=t, fluid=int(fluid.sum()), area_m2=float(area.sum()),
                   x_momentum=float((m*u).sum()), mean_u=float((area*u).sum()/(width*height)))
        if is_dam:
            row.update(front_m=float(x.max()), jet_m=float(z.max()))
            if case == 'cruchaga':
                row['stage_m'] = [float(z[(x-station).abs() <= 2*dx].max()+dx/2) if ((x-station).abs() <= 2*dx).any()
                                  else None for station in (0., .285, .420)]
                depth = torch.minimum(torch.minimum(x-.2565, .3135-x), torch.minimum(z, .057-z))
                row['inside_sill'] = int((depth > 0).sum())
                outside = torch.maximum(-z, torch.maximum(-x, x-width))
            else:
                outside = torch.maximum(torch.maximum(-z, z-height), torch.maximum(-x, x-width))
            row.update(outside=int((outside > dx).sum()), max_outside_m=max(float(outside.max()), 0.))
        else:
            bx, _, radius = body
            x, z = torch.remainder(x+width/2, width)-width/2, torch.remainder(z+height/2, height)-height/2
            clearance = (torch.maximum((x-bx).abs(), z.abs()) if case.startswith('square')
                         else torch.hypot(x-bx, z))-radius
            row.update(min_clearance_m=float(clearance.min()), centres_inside=int((clearance < 0.).sum()))
            if is_wake:
                row['wake_neighbours'] = int((torch.hypot(x-bx-3, z) < support).sum())
            if 'last' in forces:
                row['loads_N_m'] = forces['last'].tolist()
                row['loads_measured'] = forces['measured'].tolist()
        samples.append(row)
        if len(samples) == 1 or len(samples) % 40 == 0:
            print(f'{case} {scheme}: {t:.4f} s, {row["fluid"]} fluid centres', flush=True)
        return {}

    from warpSPH.modules.timestep.weaklyCompressible import computeTimestep
    def timestep(ctx, system):
        if clocks is not None:
            t = ctx.readTime(system)
            index = bisect_left(times, t-1.e-10)
            if index >= len(times) or abs(times[index]-t)>1.e-10:
                raise ValueError(f'Time {t:.17g} is absent from the native step schedule')
            return increments[index]
        return match_dt or computeTimestep(system, ctx.config, ctx.schemeConfig, dt=ctx.config.dt,
                                           systemUpdate=ctx.scratch.get('lastStageUpdate'))

    model = replace(dambreakCase, supportedSchemes=(scheme,), configureScheme=configure,
                    buildSystem=build, initialConditions=initialize, diagnostics=observe,
                    timestep=timestep, postStep=post_step, extraData=None)
    spec = CaseSpec(caseName=model.name, scheme=scheme, params=dict(model.params)).merged(**model.defaults)
    spec = spec.merged(device=device, precision=str(get_torch_precision()).removeprefix('torch.'),
                       L=width, nx=round(width/dx), n_h=support/dx, kernel='Wendland2',
                       integrationScheme='symplecticEuler', cflFactor=settings['cfl'], dt=match_dt or None,
                       tLimit=duration or settings['end'], periodic=not is_dam, quiet=True,
                       plot=False, show=False, video=False, progress=False, store=False, cudaGraph=graph,
                       pipelineOutputs=False,
                       exportRoot=str(out), schemeOverrides=dict(mdbcNoPenShiftMode=boundary.contact if boundary else 'off'))
    spec.save(out/'caseSpec.json')
    result = run(model, spec)
    summary = dict(case=case, scheme=scheme, settings=settings, release=observed_initial,
                   steps=result.nSteps, end_s=result.trajectory[-1]['t'],
                   native_times=str(clocks) if clocks is not None else None,
                   stopped=result.stopReason, diverged=result.diverged, samples=samples)
    replay = result.ctx.scratch.get('stepGraph')
    if replay is not None:
        summary['step_graph'] = {key: getattr(replay, key) for key in ('captures','replays','fallbacks','disabled')}
    (out/'comparison-input.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('martin-moyce', 'cruchaga', *CASES, 'stokes-array'))
    parser.add_argument('scheme', choices=('deltaSPH', 'DualSPHysics'))
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--duration', type=float)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cuda-graph', action='store_true')
    parser.add_argument('--native-step-log', type=Path)
    parser.add_argument('--partvtk', type=Path, default=Path('../DualSPHysics/bin/linux/PartVTK_linux64'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings, release, ghosts, boundary = read_native(args.native, args.case, args.partvtk, args.output, args.scheme)
    measure(args.case, args.scheme, args.output, settings, release, ghosts, boundary, args.duration,
            args.device, args.cuda_graph, args.native_step_log)
