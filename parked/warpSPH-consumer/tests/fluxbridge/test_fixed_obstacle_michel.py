"""Fixed compact obstacles in Michel shifting and the registered wake."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from wall_traces import edge_trace
import torch
import warp as wp

from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPHBoundaries import Body
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore import KernelFunctions


def reference(shape, query, h, v, radius, free):
    """Independent angular maximum on a circle or the four clipped segments."""
    speed = np.linalg.norm
    corners = radius*np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    if shape == 'disk':
        d = speed(query)
        if d >= radius+h:
            return 0.
        normal = query/d
        v = -2*np.dot(v, normal)*normal if free else -2*v + np.dot(v, normal)*normal
        if d <= radius:
            return speed(v)
        aperture = (math.asin(radius/d) if d*d-radius*radius <= h*h else
                    math.acos((h*h+d*d-radius*radius)/(2*d*h)))
        axis = math.atan2(query[1], query[0])
        angle = math.atan2(v[1], v[0])
        line = (angle-axis+math.pi/2)%math.pi-math.pi/2
        return speed(v)*math.cos(max(0., abs(line)-aperture))

    # Integrate the C2 trace independently over each face. The integral
    # gradient supplies the reflected direction, including near corners.
    clipped = []
    gradient = np.zeros(2)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        tangent = (b-a)/speed(b-a)
        n = np.array([-tangent[1], tangent[0]])
        offset = a-query
        height = offset@n
        if abs(height) >= h:
            continue
        chord = math.sqrt(h*h-height*height)
        start = max(0., -offset@tangent-chord)
        end = min(speed(b-a), -offset@tangent+chord)
        if end <= start:
            continue
        foot = offset@tangent
        gradient += n*edge_trace(height, start+foot, end+foot, h)
        clipped.append((offset, tangent, start, end))
    if not clipped:
        return 0.
    n = gradient/speed(gradient)
    v = -2*np.dot(v, n)*n if free else -2*v+np.dot(v, n)*n
    if np.max(np.abs(query)) <= radius:
        return speed(v)
    best = 0.
    for offset, tangent, a, b in clipped:
        def projection(t):
            ray = offset+t*tangent
            return v@ray/speed(ray)
        best = max(best, abs(projection(a)), abs(projection(b)))
        # An interior extremum occurs when the ray is parallel to the velocity.
        cross = tangent[0]*v[1] - tangent[1]*v[0]
        if cross:
            t = (offset[1]*v[0] - offset[0]*v[1])/cross
            if a <= t <= b:
                return speed(v)
    return best


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('precision,budget', [('float32',1e-5), ('float64',1e-10)])
@pytest.mark.parametrize('shape,radius', [('disk',.25),('disk',.09375),('square',.25)])
@pytest.mark.parametrize('free', [True, False])
def test_live_obstacle_characteristic(device, precision, budget, shape, radius, free):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    wp.init()
    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)
    origin = data([.0625,.5])
    h = .1875
    # A partial circular cap, tangent visible within h, oblique face, corner,
    # empty support, and the same query in another world image.
    local = [[.34375,.03125],[.265625,.03125],[.3125,.25],[.28125,.28125],[.625,.25],[.34375,.03125]]
    if radius < h:
        local = [[.25,.015625],[.125,.03125],[.140625,.125],[.0625,.0625],[.5,.25],[.25,.015625]]
    pos = data(local)+origin
    pos[-1,0] += 2
    vel = data([[.21,.9],[-.6,.08],[.5,-.47],[.17,.68],[.1,.2],[.21,.9]])
    vertices = [[-radius,-radius],[radius,-radius],[radius,radius],[-radius,radius]]
    if shape == 'disk':
        geom = Geometry.discs(wp.from_torch(data([[0.,0.]])), wp.from_torch(data([radius])))
    else:
        geom = Geometry.polygon(wp.from_torch(data(list(zip(vertices, vertices[1:]+vertices[:1])))))
    n=len(local)
    state = SimpleNamespace(positions=pos, velocities=vel, supports=data([h]*n),
                            densities=data([1.]*n), masses=data([.046875**2]*n))
    scheme = SimpleNamespace(fluxbridgeBodies=(Body(geom, centre=tuple(origin.tolist())),),
        fluxbridgeWallBC='freeSlip' if free else 'noSlip', wallViscosityClosure='mirror',
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.),
        gravityConfig=SimpleNamespace(active=False,type=GravityType.Directional,direction=(0.,-1.),magnitude=0.),
        diffusionParams=SimpleNamespace(inviscid=False,inviscidAlpha=.1,viscidNu=.01,viscousTerm=ViscosityTerm.morris1997),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    config=SimpleNamespace(kernel=KernelFunctions.Wendland2,dx=.046875,domain=SimpleNamespace(
        min=data([0.,0.]),max=data([2.,1.5]),periodic=torch.tensor([True,True],device=device)))
    wall=resolveFluxBridgeWall(state,config,scheme)
    base=data([.015,.015,.015,.015,.7,.015])
    result=torch.empty_like(base)
    for scale in (1., -.375, 0.):
        state.velocities=scale*vel
        if scale<0:
            state.positions[1,0]+=.03125
            local[1][0]+=.03125
            wall.update(state)
        result.copy_(base)
        assert wall.characteristic(state,fluid=result) is result
        wall.check()
        values=state.velocities.cpu().double().tolist()
        ref=[reference(shape,np.array(p),h,np.array(v),radius,free) for p,v in zip(local,values)]
        expected=torch.maximum(base,data(ref))
        torch.testing.assert_close(result,expected,rtol=budget,atol=budget)
        assert result[-1]==result[0] and result[-2]==base[-2]

    # Publish a larger search bound beyond the old case tag's limit.
    state.supports = data([.4375]*n)
    del scheme._fluxbridgeWall
    wall = resolveFluxBridgeWall(state, config, scheme)
    state.velocities = vel
    result.copy_(base)
    wall.characteristic(state,fluid=result)
    ref = [reference(shape, np.array(p), .4375, np.array(v), radius, free)
           for p, v in zip(local, state.velocities.cpu().double().tolist())]
    torch.testing.assert_close(result, torch.maximum(base, data(ref)), rtol=budget, atol=budget)


@pytest.mark.parametrize('box', [True, False])
def test_wake_initial_velocity_matches_wall_and_far_field(box):
    from warpSPH.cases.boundaries.cylinderWake import _initialVelocity

    points = torch.tensor([[.5, 0.], [0., .5], [0., 0.], [1.5, .25], [.125, -1.5],
                           [.875, .25], [.75, .875], [.25, -.875]], dtype=torch.float64)
    def velocity(x):
        return _initialVelocity(x, 1., 1., 1., box=box)

    field = velocity(points)
    torch.testing.assert_close(field[:3], torch.zeros_like(field[:3]), rtol=0., atol=0.)
    torch.testing.assert_close(field[3:5], points.new_tensor([[1., 0.], [1., 0.]]),
                               rtol=0., atol=0.)
    assert field[6, 1] < 0.
    # The continuous field must route around the body without compressing it.
    step = 1e-5
    dx, dy = step * torch.eye(2, dtype=points.dtype)
    samples = points[5:]
    div = (velocity(samples+dx)[:, 0] - velocity(samples-dx)[:, 0]
           + velocity(samples+dy)[:, 1] - velocity(samples-dy)[:, 1]) / (2*step)
    torch.testing.assert_close(div, torch.zeros_like(div), rtol=0., atol=1e-8)


def test_registered_wake_uses_streamwise_dirichlet_and_physical_loads():
    from dataclasses import replace
    from warpSPH.cases.boundaries.cylinderWake import cylinderWakeCase as case
    from warpSPH.runner import run
    from warpSPH.runner.caseSpec import CaseSpec
    params=case.params|{'Ly':4.,'xb':3.,'U':1.25}
    spec=CaseSpec(scheme=case.scheme,params=params).merged(**case.defaults).merged(
        L=6.,nx=60,nSteps=3,tLimit=None,device='cpu',precision='float32',plot=False,store=False,
        progress=False,video=False,show=False,quiet=True)
    def diagnostics(ctx, system):
        from warpSPH.math import getPeriodicPositions
        state = system.state
        positions = getPeriodicPositions(state.positions, ctx.config.domain)
        x = positions[:, 0]
        buffer = (x < .4) | (x > 5.6)
        assert buffer.any() and (~buffer).any()
        assert torch.all(state.velocities[buffer, 0] == 1.25)
        return case.diagnostics(ctx, system)

    result=run(replace(case, diagnostics=diagnostics),spec)
    st=result.state.state
    sc=result.ctx.schemeConfig
    assert len(result.trajectory)==4 and not result.diverged
    assert st.positions.shape[0]<60*40 and st.kinds.eq(0).all()
    assert sc.bodyForce is None and 'f' not in case.params
    assert len(sc.boundaryConditions) == 1
    config = result.ctx.config
    assert bool(config.domain.periodic.all())
    assert result.ctx.scratch['blockage'] == pytest.approx(1/4)

    # Cross the streamwise seam in either direction. Rows near the transverse
    # seams but outside the streamwise buffer are unaffected.
    from warpSPH.modules.boundaryConditions import enforceDirichlet
    points = st.positions.new_tensor([[-.2, 2.], [6.2, 2.], [3., .01], [3., 3.99]])
    velocity = st.velocities.new_tensor([[.5, .2], [.6, -.2], [.7, .3], [.8, -.3]])
    state = SimpleNamespace(positions=points, velocities=velocity.clone())
    enforceDirichlet(state, 0., config.dt, config, sc)
    velocity[:2, 0] = 1.25
    torch.testing.assert_close(state.velocities, velocity, rtol=0., atol=0.)
    end=result.trajectory[-1]
    assert end['dragCoefficient']>0 and end['dragViscousCoefficient']>0
    for axis in ('drag','lift'):
        assert end[axis+'Coefficient']==pytest.approx(end[axis+'PressureCoefficient']+end[axis+'ViscousCoefficient'],abs=1e-5)


def test_wake_rejects_an_unknown_obstacle():
    from warpSPH.cases.boundaries.cylinderWake import cylinderWakeCase as case
    from warpSPH.runner import prepareContext
    from warpSPH.runner.caseSpec import CaseSpec
    spec=CaseSpec(scheme=case.scheme,params=case.params|{'shape':'triangle'}).merged(**case.defaults).merged(device='cpu')
    with pytest.raises(ValueError,match='shape=disk or shape=square'):
        prepareContext(case,spec)
