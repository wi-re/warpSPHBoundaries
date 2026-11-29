"""Coupled solver stages for stationary and moving analytic bodies."""
from importlib import import_module

from wall_traces import disc_gradient, rectangle_gradient

import pytest
import torch
import warp as wp

from warpSPH.cases.common.weaklyCompressible import (
    WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS, buildRegionSystem, fluidRegion, shapeSdf,
)
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.runner import Case, run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore.type_config import get_torch_precision


def rotating_square_case(aligned=False, *, layout='single', fully_periodic=False, shapes=('triangle','triangle')):
    centers = [[.125, -.0625] if aligned else [.09375, -.09375]]
    if layout in ('multiple', 'moving-pair'):
        centers = ([[-.375, -.0625], [.375, .0625]] if aligned
                   else [[-.34375, -.03125], [.34375, .03125]])
    elif layout == 'periodic':
        centers = [[.9995, -.09375]]
    elif layout in ('periodic-multiple','periodic-mixed-moving'):
        centers = ([[.9995, -.125], [-.375, .0625]] if aligned
                   else [[.9995, -.09375], [-.34375, .03125]])
    periodic = fully_periodic or layout.startswith('periodic')

    def tensor(ctx, value):
        return torch.tensor(value, dtype=ctx.dtype, device=ctx.device)

    def configure(ctx):
        config, scheme = ctx.config, ctx.schemeConfig
        config.dx = ctx.spec.L / ctx.spec.nx
        config.domain.min = tensor(ctx, [-1., -1.])
        config.domain.max = tensor(ctx, [1., 1.])
        config.domain.periodic.fill_(fully_periodic)
        if periodic:
            config.domain.periodic[0] = True
        config._hasBoundaryParticles = False
        scheme.gravityConfig.active = False
        scheme.surfaceDetectionConfig.active = layout != 'single'
        if scheme.surfaceDetectionConfig.active:
            from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme
            scheme.surfaceDetectionConfig.scheme = SurfaceDetectionScheme.Barecasco
        scheme.shiftProperties.active = False
        scheme.diffusionParams.inviscid = False
        scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        scheme.diffusionParams.viscidNu = .012
        scheme.wallViscosityClosure = 'noslipMoment'
        scheme.fluxbridgeWallBC = 'noSlip'
        coords = tensor(ctx, [[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]])
        elements = coords[torch.tensor([[0, 1, 2], [0, 2, 3]], device=ctx.device)].contiguous()
        sides = torch.tensor([0, 1, 4, 5], dtype=torch.int32, device=ctx.device)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(ctx.device))) if ctx.device.type == 'cuda' else wp.ScopedDevice('cpu'):
            geometries = []
            for i, shape in enumerate(shapes[:len(centers)]):
                if shape == 'polygon':
                    edges = torch.stack((coords,coords.roll(-1,dims=0)),dim=1)
                    geometry = Geometry.polygon(wp.from_torch(edges))
                elif shape == 'disc':
                    geometry = Geometry.discs(wp.from_torch(tensor(ctx,[[0.,0.]])),wp.from_torch(tensor(ctx,[.25])))
                elif i == 0:
                    geometry = Geometry(wp.from_torch(elements),2,boundary_sides=wp.from_torch(sides))
                else:
                    vertices = torch.cat((coords,tensor(ctx,[[0.,0.]])))
                    fans = torch.tensor([[0,1,4],[1,2,4],[2,3,4],[3,0,4]],device=ctx.device)
                    second_sides = torch.tensor([0,3,6,9],dtype=torch.int32,device=ctx.device)
                    geometry = Geometry(wp.from_torch(vertices[fans].contiguous()),2,boundary_sides=wp.from_torch(second_sides))
                geometries.append(geometry)
            # Rigid bodies supply their own geometry; there are no fixed walls.
            ctx.scratch['bodyGeometry'] = geometries

    def build(ctx):
        outer = shapeSdf('box', args=[[1. if layout != 'single' else .75, 1. if fully_periodic else .75]])
        images = tuple(shapeSdf('circle',size=.25,offset=[x+dx,y]) if shape == 'disc'
                       else shapeSdf('box',args=[[.25,.25]],offset=[x+dx,y])
                       for (x,y),shape in zip(centers,shapes) for dx in ((-2.,0.,2.) if periodic else (0.,)))

        def fluid_outline(p):
            distance, normal = outer(p)
            for square in images:
                square_distance, square_normal = square(p)
                normal = torch.where((-square_distance > distance)[:,None],-square_normal,normal)
                distance = torch.maximum(distance,-square_distance)
            return distance, normal

        return buildRegionSystem(ctx, [fluidRegion(ctx, fluid_outline)])

    def initialize(ctx, system):
        scheme, state = ctx.schemeConfig, system.state
        state.densities[:] = 1. + .001 * (state.positions[:, 0] + .5)
        state.velocities.zero_()
        empty = state.positions[:0]
        scalars = state.masses[:0]
        indices = state.kinds[:0]
        bodies = []
        for index, center in enumerate(centers):
            if index == 0:
                linear, spin = ([.5, -.025] if periodic else [.04, -.025]), .7
            elif layout in ('moving-pair','periodic-mixed-moving'):
                linear, spin = [-.03,.05], -.5
            else:
                linear, spin = [0.,0.], 0.
            body = RigidBody(
                centerOfMass=tensor(ctx, center), orientation=tensor(ctx, 0.),
                angularVelocity=tensor(ctx, spin), linearVelocity=tensor(ctx, linear),
                mass=tensor(ctx,.5), inertia=tensor(ctx,.5*.25**2/2 if shapes[index]=='disc' else .5*.5**2/6),
                particlePositions=empty, particleVelocities=empty, particleMasses=scalars,
                particleUIDs=indices, particleIndices=indices, particleBoundaryDistances=scalars,
                particleBoundaryNormals=empty, ghostParticlePositions=empty, ghostParticleIndices=indices,
                ghostParticleUIDs=indices, ghostParticleBoundaryDistances=scalars, ghostParticleBoundaryNormals=empty,
                sdf=None, dynamic=index == 0 or layout in ('moving-pair','periodic-mixed-moving'),
                representation=ctx.scratch['bodyGeometry'][index],
            )
            bodies.append(body)
        scheme.rigidBodies = bodies

    def diagnostics(ctx, system):
        return {'maxVelocity': float(system.state.velocities.norm(dim=-1).max())}

    return Case(name='rotatingTriangleRegression', scheme='deltaSPH',
                description='Viscous transfer between fluid and a free rotating square',
                configureScheme=configure, buildSystem=build, initialConditions=initialize, diagnostics=diagnostics,
                defaults=WEAKLY_COMPRESSIBLE_DEFAULTS, params={**WEAKLY_COMPRESSIBLE_PARAMS, 'soundSpeed': 10.})


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('aligned', [False, True], ids=['staggered', 'aligned'])
def test_rotating_triangle_applies_morris_and_pressure_to_fluid_and_body(device, aligned, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    case = rotating_square_case(aligned)
    dt = .00025
    observed = []
    diagnostics = case.diagnostics
    delta = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    book = delta.bookWallLoads
    fluid_forces = []

    def observe_fluid_operator(operator):
        def observed_operator(state, *args, **kwargs):
            acceleration = operator(state, *args, **kwargs)
            fluid_forces.append((state.masses[:, None] * acceleration).sum(0))
            return acceleration

        return observed_operator

    for module, name in (
        ('warpSPH.modules.pressure.surfaceAware', 'computePressureSurfaceAwareWarp'),
        ('warpSPH.modules.deltaSPH.velocityDissipation', 'computeVelocityDiffusionDeltaSPH'),
    ):
        owner = import_module(module)
        monkeypatch.setattr(owner, name, observe_fluid_operator(getattr(owner, name)))

    def capture(wall, state, scheme, wall_viscosity):
        book(wall, state, scheme, wall_viscosity)
        body = scheme.rigidBodies[0]
        stage_load = wall.rigid_loads[:, 0]
        assert state.positions.dtype == body.centerOfMass.dtype == dtype
        assert int(wall.status.numpy()[0]) == 0
        force = state.masses[:, None] * torch.stack((wall.output_views['pressure'], wall.output_views['viscosity']))
        lever = state.positions - body.centerOfMass
        expected = torch.cat((-force.sum(1), -(lever[:, 0] * force[..., 1] - lever[:, 1] * force[..., 0]).sum(1)[:, None]), dim=1)
        torch.testing.assert_close(stage_load, expected, atol=budget, rtol=budget)
        relative = state.velocities - (body.linearVelocity + body.angularVelocity * torch.stack((-lever[:, 1], lever[:, 0]), dim=1))
        viscous_power = ((force[1] * state.velocities).sum()
                         + stage_load[1, :2] @ body.linearVelocity + stage_load[1, 2] * body.angularVelocity)
        torch.testing.assert_close(viscous_power, (force[1] * relative).sum(), atol=budget, rtol=budget)
        old_linear, old_angular = body.linearVelocity, body.angularVelocity
        loads = stage_load.sum(0)
        assert len(fluid_forces) == 2
        fluid_impulse = dt * (fluid_forces[0] + fluid_forces[1])
        fluid_forces.clear()
        observed.append({
            'body_linear': old_linear + dt * loads[:2] / body.mass,
            'fluid_impulse': fluid_impulse,
            'body_angular': old_angular + dt * loads[2] / body.inertia,
            'viscous_power': float(viscous_power),
            'force_error': float((stage_load[:, :2] - expected[:, :2]).abs().max()),
            'torque_error': float((stage_load[:, 2] - expected[:, 2]).abs().max()),
        })

    monkeypatch.setattr(delta, 'bookWallLoads', capture)

    from dataclasses import replace

    expected_momentum = None

    def check_advance(ctx, system):
        nonlocal expected_momentum
        state = system.state
        body = ctx.schemeConfig.rigidBodies[0]
        momentum = (state.masses[:, None] * state.velocities).sum(0) + body.mass * body.linearVelocity
        if expected_momentum is None:
            expected_momentum = momentum
        else:
            row = observed[-1]
            expected_momentum = expected_momentum + row['fluid_impulse']
            torch.testing.assert_close(momentum, expected_momentum, atol=budget, rtol=budget)
            torch.testing.assert_close(body.linearVelocity, row['body_linear'], atol=budget, rtol=budget)
            torch.testing.assert_close(body.angularVelocity, row['body_angular'], atol=budget, rtol=budget)
        return diagnostics(ctx, system)

    case = replace(case, diagnostics=check_advance)
    spec = CaseSpec(scheme='deltaSPH', params=case.params).merged(**case.defaults).merged(
        nx=32, L=2., nSteps=8, dt=dt, n_h=4., precision=precision, device=device, kernel='Wendland2',
        integrationScheme='forwardEuler', execution='eager', cudaGraph=False, adaptiveDt=False, tLimit=None,
        plot=False, store=False, show=False, progress=False, quiet=True,
    )
    completed = run(case, spec)
    assert not completed.diverged and completed.nSteps == 8 and len(observed) == 8
    wall = completed.ctx.schemeConfig._fluxbridgeWall
    wall.check()
    body = completed.ctx.schemeConfig.rigidBodies[0]
    assert 0. < float(body.angularVelocity) < .7
    assert all(row['viscous_power'] < 0. for row in observed)

    # A velocity-only update changes wall flux at the same pose. The published
    # body load must survive another evaluation of the stage buffers.
    from copy import copy
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _stream

    state = copy(completed.state.state)
    accepted_load = body.load.clone()
    with _stream(state):
        wall.update(state)
        wall.prepare_rigid_rhs(state)
        continuity = wall.output_views['continuity'].clone()
        def unexpected_rebuild(*args,**kwargs):
            pytest.fail('single-body velocity-only update launched a new geometry snapshot')
        monkeypatch.setattr(type(wall.evaluator),'launch',unexpected_rebuild)
        state.rigidVelocity = state.rigidVelocity.clone()
        state.rigidVelocity[0, 0] += .125
        wall.update_body_velocities(state)
        wall.prepare_rigid_rhs(state)
        assert float((wall.output_views['continuity']-continuity).abs().max()) > budget
        torch.testing.assert_close(body.load, accepted_load, rtol=0., atol=0.)

    print(precision, device, 'wall power and residuals',
          max(row['viscous_power'] for row in observed),
          max(row['force_error'] for row in observed),
          max(row['torque_error'] for row in observed),
          'final angular velocity', float(body.angularVelocity))


def _boundary_reference(levers,state,shapes):
    """Closed-form boundary traces for pressure and moving continuity."""
    import numpy as np

    supports = state.supports.detach().cpu().numpy().astype(float)
    pressure = state.pressures.detach().cpu().numpy().astype(float)
    density = state.densities.detach().cpu().numpy().astype(float)
    masses = state.masses.detach().cpu().numpy().astype(float)
    surface = state.surfaceIndicators.detach().cpu().numpy()
    scale = masses * (np.maximum(pressure, 0.) + np.where((pressure >= 0.) | (surface == 1), pressure, -pressure)) / density
    result = []
    continuity = np.zeros_like(density)
    fluid_velocity = state.velocities.detach().cpu().numpy().astype(float)
    for pose,velocity,lever,shape in zip(state.rigidPose,state.rigidVelocity,levers,shapes):
        world = lever.detach().cpu().numpy().astype(float)
        angle = float(pose[2])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c,-s],[s,c]])
        local = world @ rotation
        gradient = np.zeros_like(local)
        if shape == 'disc':
            for i, (point, h) in enumerate(zip(local, supports)):
                distance = np.linalg.norm(point)
                if distance:
                    gradient[i] = point/distance * disc_gradient(distance, .25, h)
        else:
            for i, (point, h) in enumerate(zip(local, supports)):
                gradient[i] = -np.asarray(rectangle_gradient(point, h, (-.25,-.25), (.25,.25)))
        gradient = gradient @ rotation.T
        body_velocity = velocity[:2].detach().cpu().numpy().astype(float)
        point_velocity = body_velocity + float(velocity[2])*world[:,[1,0]]*[-1.,1.]
        continuity += 2.*density*((fluid_velocity-point_velocity)*gradient).sum(1)
        reaction = gradient*scale[:,None]
        force = reaction.sum(0)
        torque = (world[:,0]*reaction[:,1]-world[:,1]*reaction[:,0]).sum()
        result.append([force[0],force[1],torque])
    return tuple(torch.as_tensor(a,dtype=state.positions.dtype,device=state.positions.device)
                 for a in (result,continuity))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('layout', ['multiple', 'moving-pair', 'periodic', 'periodic-multiple'])
@pytest.mark.parametrize('integrator', ['forwardEuler', 'rungeKutta2', 'rungeKutta4', 'symplecticEuler'])
def test_body_load_ownership_and_periodic_source_levers(device, layout, integrator, monkeypatch):
    _check_body_loads(device,layout,integrator,monkeypatch,('triangle','triangle'))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_mixed_body_loads_and_periodic_source_levers(device,monkeypatch):
    _check_body_loads(device,'periodic-mixed-moving','rungeKutta2',monkeypatch,('polygon','disc'))


def _check_body_loads(device,layout,integrator,monkeypatch,shapes):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    precision = 'float32' if dtype == torch.float32 else 'float64'
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    records = []
    dt = .00025
    case = rotating_square_case(layout=layout,shapes=shapes)
    from dataclasses import replace
    tableau_weights = {'forwardEuler': (1.,), 'rungeKutta2': (0.,1.),
                       'rungeKutta4': (1/6,1/3,1/3,1/6), 'symplecticEuler': (0.,1.)}[integrator]
    committed = None
    diagnostic = case.diagnostics
    delta = import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    book = delta.bookWallLoads

    def capture(wall, state, scheme, wall_viscosity):
        book(wall, state, scheme, wall_viscosity)
        bodies = scheme.rigidBodies
        if committed is not None:
            for body, (_, _, previous_load) in zip(bodies, committed):
                if previous_load is None:
                    assert body.load is None
                else:
                    torch.testing.assert_close(body.load, previous_load, atol=0., rtol=0.)
        points = state.positions
        levers, distances = [], []
        for pose,shape in zip(state.rigidPose,shapes):
            lever = points - pose[:2]
            if layout.startswith('periodic'):
                lever[:,0] -= 2*torch.round(lever[:,0]/2)
            levers.append(lever)
            c, s = torch.cos(pose[2]), torch.sin(pose[2])
            x, y = lever.unbind(1)
            if shape == 'disc':
                distances.append(lever.norm(dim=1)-.25)
            else:
                local = torch.stack((c*x+s*y,-s*x+c*y),1).abs()-.25
                distances.append(local.clamp_min(0).norm(dim=1) + local.amax(1).clamp_max(0))
        assert int(wall.status.numpy()[0]) == 0
        distance = torch.stack(distances)
        pressure_loads = wall.rigid_loads[0]
        pressure_reference, continuity_reference = _boundary_reference(levers,state,shapes)
        continuity = wall.output_views['continuity']
        torch.testing.assert_close(continuity, continuity_reference, atol=budget, rtol=budget)
        torch.testing.assert_close(pressure_loads, pressure_reference, atol=budget, rtol=budget)
        selected = distance.abs().argmin(0)
        viscosity = -state.masses[:,None]*wall.output_views['viscosity']
        power = torch.zeros((),dtype=dtype,device=device)
        for i, lever in enumerate(levers):
            chosen = selected == i
            loads = viscosity[chosen]
            selected_levers = lever[chosen]
            moment = (selected_levers[:,0]*loads[:,1]-selected_levers[:,1]*loads[:,0]).sum()
            expected = torch.cat((loads.sum(0),moment.reshape(1)))
            viscous_load = wall.rigid_loads[1, i]
            torch.testing.assert_close(viscous_load, expected, atol=budget, rtol=budget)
            power += viscous_load @ state.rigidVelocity[i]
        power -= (viscosity*state.velocities).sum()
        assert float(power) < 0.
        records.append((float(state.rigidPose[0,0]), bool(((distance < state.supports).sum(0) > 1).any()),
                        float((pressure_loads-pressure_reference).abs().max()), float(power),
                        wall.rigid_loads.transpose(0, 1).clone(),
                        float((continuity-continuity_reference).abs().max()), state.rigidVelocity.clone()))

    def accepted(ctx, system):
        nonlocal committed
        bodies = ctx.schemeConfig.rigidBodies
        if records:
            stages = records[-len(tableau_weights):]
            expected = sum(weight*stage[4] for weight,stage in zip(tableau_weights,stages))
            for i, body in enumerate(bodies):
                pose, velocity, _ = committed[i]
                torch.testing.assert_close(body.load,expected[i],atol=budget,rtol=budget)
                accepted_pose = torch.cat((body.centerOfMass, body.orientation.reshape(1)))
                accepted_velocity = torch.cat((body.linearVelocity, body.angularVelocity.reshape(1)))
                speed = (.5*(velocity+accepted_velocity) if integrator == 'symplecticEuler'
                         else sum(weight*stage[6][i] for weight,stage in zip(tableau_weights,stages)))
                torch.testing.assert_close(accepted_pose, pose+dt*speed, atol=budget, rtol=budget)
                if body.dynamic:
                    load = expected[i].sum(0)
                    torch.testing.assert_close(body.angularVelocity,velocity[2]+dt*load[2]/body.inertia,
                                               atol=budget,rtol=budget)
                    torch.testing.assert_close(body.linearVelocity,velocity[:2]+dt*load[:2]/body.mass,
                                               atol=budget,rtol=budget)
        committed = tuple((torch.cat((b.centerOfMass, b.orientation.reshape(1))),
                           torch.cat((b.linearVelocity, b.angularVelocity.reshape(1))),
                           None if b.load is None else b.load.clone()) for b in bodies)
        return diagnostic(ctx, system)

    monkeypatch.setattr(delta, 'bookWallLoads', capture)
    case = replace(case, diagnostics=accepted)
    spec = CaseSpec(scheme='deltaSPH', params=case.params).merged(**case.defaults).merged(
        nx=32, L=2., nSteps=8, dt=dt, n_h=4., precision=precision, device=device, kernel='Wendland2',
        integrationScheme=integrator, execution='eager', cudaGraph=False, adaptiveDt=False, tLimit=None,
        plot=False, store=False, show=False, progress=False, quiet=True,
    )
    result = run(case, spec)
    assert result.nSteps == 8 and not result.diverged
    wall = result.ctx.schemeConfig._fluxbridgeWall
    wall.check()
    if len(result.ctx.schemeConfig.rigidBodies)>1 and layout!='moving-pair':
        assert any(row[1] for row in records)
    if 'multiple' in layout:
        stationary = result.ctx.schemeConfig.rigidBodies[1]
        assert float(stationary.linearVelocity.norm()) == 0.
        assert float(stationary.angularVelocity) == 0.
        assert float(stationary.load.norm()) > 0.
    if layout.startswith('periodic'):
        assert records[0][0] < 1. < records[-1][0]
    print(layout, integrator, precision, device, 'pressure wrench error',
          max(row[2] for row in records), 'least viscous dissipation', max(row[3] for row in records),
          'continuity error', max(row[5] for row in records))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_penetration_correction_uses_contact_owner_and_image(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels

    dtype = get_torch_precision()
    k = _kernels('float32' if dtype == torch.float32 else 'float64', rigid_motion=True)
    def tensor(values):
        return torch.tensor(values,dtype=dtype,device=device)
    def view(values, warp_dtype=None):
        return wp.from_torch(tensor(values),dtype=warp_dtype)

    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))) if device.startswith('cuda') else wp.ScopedDevice('cpu'):
        distance = view([0.]*3)
        normals = view([[1.,0.,0.]]*3,k.vec)
        owners = wp.from_torch(torch.tensor([0,1,0],dtype=torch.int32,device=device))
        wall_velocity = view([[.5,0.,0.],[1.25,0.,0.],[-1.,0.,0.]],k.vec)
        velocity = view([[0.,0.],[.5,0.],[0.,0.]])
        output = wp.empty((3,2),dtype=k.real,device=device)
        terms = k.Terms()
        terms.occupancy = view([1.]*3)
        wp.launch(k.impulse,3,[velocity,distance,normals,owners,terms,k.real(1.),k.real(.1),
                               wall_velocity,output],device=device)
        torch.testing.assert_close(wp.to_torch(output),tensor([[.5,0.],[.75,0.],[0.,0.]]))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('mode', ['iisph', 'dfsph', 'dfsphPredictor', 'dfsphShift'])
@pytest.mark.parametrize('layout,shapes',[
    ('moving-pair',('triangle','triangle')),
    ('periodic-multiple',('triangle','triangle')),
    ('periodic-mixed-moving',('polygon','disc')),
],ids=['moving-pair','periodic-multiple','periodic-polygon-disc'])
def test_projected_bodies_exchange_pressure_and_viscous_impulse(device,mode,layout,shapes,monkeypatch):
    from copy import copy
    from dataclasses import replace
    from warpSPH.caseUtils.incompressible import relaxLattice
    from warpSPH.caseUtils.projection import initializeProjectionDensity
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import updateFluxBridgeWall
    from warpSPH.modules.incompressible.stages import projectionBodies

    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    dtype = get_torch_precision()
    budget = 1.e-5 if dtype == torch.float32 else 1.e-10
    dt = .002
    case = rotating_square_case(True,layout=layout,fully_periodic=True,shapes=shapes)
    old_pose = old_velocity = old_momentum = None
    physical_momentum = None
    pressure_seen = False
    physical_solves = []

    def configure(ctx):
        case.configureScheme(ctx)
        ctx.schemeConfig.iisph.boundaryPressure = 'self'
        ctx.schemeConfig.complementMoments = True
        ctx.schemeConfig.surfaceDetectionConfig.active = False

    def momentum(state):
        return (state.masses.double()[:, None]*state.velocities.double()).sum(0)

    if mode == 'iisph':
        solver = import_module('warpSPH.schemes.incompressible.iisph')
        name = 'solveIISPH'
    elif mode == 'dfsph':
        solver = import_module('warpSPH.schemes.incompressible.dfsph')
        name = 'solveDFSPHProjection'
    else:
        solver = import_module('warpSPH.modules.dfsph.composition')
        name = 'solveDFSPHProjection'
    solve = getattr(solver, name)

    def record_pressure(*args, **kwargs):
        result = solve(*args, **kwargs)
        if result.rigidPressureLoad is not None:
            physical_solves.append((result.termination, result.error))
        return result

    monkeypatch.setattr(solver, name, record_pressure)

    if mode == 'dfsphShift':
        module = import_module('warpSPH.modules.dfsph.composition')
        geometry = module.geometry

        def record_physical_momentum(system, config, scheme, *, dt=None):
            nonlocal physical_momentum
            if dt is None:
                physical_momentum = momentum(system.state)
            return geometry(system, config, scheme, dt=dt)

        monkeypatch.setattr(module, 'geometry', record_physical_momentum)

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        if shapes[0] == 'triangle':
            relaxLattice(ctx,system,steps=8,dt=dt,jitter=0.)
        initializeProjectionDensity(ctx, system)
        state = system.state
        if mode != 'iisph':
            return
        # Closed-form boundary traces check both actions on the same
        # initial poses, including for particles within reach of two bodies.
        wall = updateFluxBridgeWall(state, ctx.config, ctx.schemeConfig)
        ratio = state.densities/ctx.schemeConfig.fluid.restDensity
        coupling = projectionBodies(wall, state, ratio)
        pressure = .7 + .15 * state.positions[:, 0]
        probe = copy(state)
        probe.velocities = torch.zeros_like(state.velocities)
        probe.pressures = .5*pressure*state.densities/ratio.square()
        probe.surfaceIndicators = torch.zeros_like(state.kinds)
        levers = [state.positions-pose[:2] for pose in state.rigidPose]
        levers = [lever-2*torch.round(lever/2) for lever in levers]
        loads, continuity = _boundary_reference(levers,probe,shapes)
        volume_factor = state.masses[0]/ctx.config.dx**2
        measured = coupling.reaction(pressure).clone()
        torch.testing.assert_close(measured, volume_factor*loads, atol=budget, rtol=budget)
        rate = coupling.density_rate(state.rigidVelocity)
        torch.testing.assert_close(rate, volume_factor*continuity/(2*state.densities), atol=budget, rtol=budget)
        torch.testing.assert_close((measured*state.rigidVelocity).sum(),
            -(rate*state.masses*pressure/ratio.square()).sum(), atol=budget, rtol=budget)
        diagonal = coupling.diagonal().clone()
        row = diagonal.argmin()
        point = torch.zeros_like(pressure)
        point[row] = 1.
        assert float(diagonal[row]) < -budget
        torch.testing.assert_close(coupling.pressure_response(point)[row], diagonal[row], atol=budget, rtol=budget)

    def diagnostics(ctx, system):
        nonlocal old_pose, old_velocity, old_momentum, pressure_seen
        state = system.state
        bodies = ctx.schemeConfig.rigidBodies
        pose = torch.stack([torch.cat((b.centerOfMass, b.orientation.reshape(1))) for b in bodies])
        velocity = torch.stack([torch.cat((b.linearVelocity, b.angularVelocity.reshape(1))) for b in bodies])
        if old_pose is not None:
            loads = torch.stack([b.load for b in bodies])
            assert bool(torch.isfinite(loads).all())
            pressure_seen |= bool((loads[:,0].abs().max(dim=1).values > budget).all())
            torch.testing.assert_close(pose, old_pose+dt*velocity, atol=budget, rtol=budget)
            for row, body in enumerate(bodies):
                mass = torch.stack((body.mass, body.mass, body.inertia))
                expected = old_velocity[row] + dt*loads[row].sum(0)/mass if body.dynamic else old_velocity[row]
                torch.testing.assert_close(velocity[row], expected, atol=budget, rtol=budget)
            after_physical = physical_momentum if mode == 'dfsphShift' else momentum(state)
            # Includes the reaction on a prescribed body, whose motion is
            # maintained by its external actuator.
            torch.testing.assert_close(after_physical-old_momentum,
                -dt*loads[:, :, :2].double().sum((0,1)), atol=budget, rtol=budget)
        old_pose, old_velocity, old_momentum = pose, velocity, momentum(state)
        return case.diagnostics(ctx, system)

    test = replace(case, configureScheme=configure, initialConditions=initialize, diagnostics=diagnostics)
    controls = ({'iisph': {'relaxationFactor': .25}} if mode == 'iisph' else
        {'dfsph': {'density': {'relaxationFactor': .25}, 'divergence': {'relaxationFactor': .25}}})
    spec = CaseSpec(scheme=mode, params=case.params).merged(**case.defaults).merged(
        schemeOverrides=controls, nx=32, L=2., nSteps=5, dt=dt, n_h=4., calibrateNormalization=True,
        precision=str(dtype).removeprefix('torch.'), device=device, kernel='Wendland2',
        integrationScheme='semiImplicitEuler', execution='eager', cudaGraph=False, adaptiveDt=False, tLimit=None,
        plot=False, store=False, show=False, progress=False, quiet=True)
    result = run(test, spec)
    assert result.nSteps == 5 and not result.diverged and pressure_seen
    assert len(result.velocityAlarms) == 0
    assert len(physical_solves) == (5 if mode in ('iisph', 'dfsphShift') else 10)
    assert all(termination == 'converged' for termination, _ in physical_solves), physical_solves
    if layout.startswith('periodic'):
        assert float(result.ctx.schemeConfig.rigidBodies[0].centerOfMass[0]) > 1.
    result.ctx.schemeConfig._fluxbridgeWall.check()
