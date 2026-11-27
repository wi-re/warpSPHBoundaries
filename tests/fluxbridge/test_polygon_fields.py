"""Domain-wide Cartesian polynomials on directed loops; no per-edge controls."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from test_polygon_domain import edges
from test_resident_search import DEVICES, TYPES, search_for, block
from direct_triangle_reference import boundary_oracle
from warpSPHBoundaries.fluxbridge import Geometry, PolynomialField, FieldEvaluator, monomials
from warpSPHBoundaries.validation.polygon_field import boundary_hessian, rectangle_monomials


def prepare(polygon, q, h, coefficients, origin, kernel, precision, device, solid='inside', derivative=(),
            *, differential=False, hessian=False, transpose=False):
    real=getattr(wp,precision)
    g=Geometry.polygon(wp.array(polygon,dtype=real,device=device),solid=solid)
    search,grid=search_for(g,q,h)
    values=wp.array(coefficients[None],dtype=real,device=device)
    center=wp.array(origin,dtype=real,device=device)
    if len(coefficients)==1:
        field=PolynomialField.constant(g,values.reshape((1,)+coefficients.shape[1:]),origin=center)
    else:
        degree = next(d for d in range(1, 10) if len(monomials(2,d)) == len(coefficients))
        field=PolynomialField(g,values,degree=degree,origin=center)
    owner=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=search,
                         derivative=derivative,differential=differential,hessian=hessian)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=owner.evaluator.api.vec,device=device)
    r=wp.array(h,dtype=real,device=device)
    return owner.prepare_device(x,r,pair_capacity=len(q)*len(polygon),transpose=transpose),owner,grid


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('differential',[False,True])
def test_polygon_stream_windows_follow_live_queries_and_controls(device,precision,budget,differential,monkeypatch):
    domain = edges([[0,0],[2,0],[2,2],[0,2]])
    q = np.array([[.25,.75],[1,1],[.125,.125],[2.1,1],[4,4],[2,2],[0.,1]])
    h = np.full(len(q),.375)
    coefficients = np.array([[1.,.25],[.5,-2.],[-1.,.125]])
    resident,owner,grid = prepare(domain,q,h,coefficients,[.25,-.5],'w6',precision,device,
                                  differential=differential,hessian=differential,transpose=True)
    real,vec = resident.evaluator.api.real,resident.evaluator.api.vec
    queries = wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
    supports = wp.array(h,dtype=real,device=device)
    stream = owner.prepare_streamed_device(queries,supports,query_capacity=3,pair_capacity=12,transpose=True)
    assert [len(stream.windows),len(stream.batches)] == [3,2]
    assert all(b.neighbors.reverse.size == b.work.size == b.pairs.size == 0 for b in stream.batches)
    target = resident.results if differential else {'values':resident.values}
    for action in (resident,stream):
        action.launch()
        action.check()
    for key,result in stream.outputs.items():
        np.testing.assert_allclose(result.numpy(),target[key].numpy(),rtol=budget,atol=budget)
    loads = {name:wp.array(np.full(result.numpy().shape,.25),dtype=result.dtype,device=device)
             for name,result in target.items()}
    transpose_loads = loads if differential else loads['values']
    volumes = wp.full(len(q),.5,dtype=real,device=device)
    expected,out = wp.empty_like(owner.coefficients),wp.empty_like(owner.coefficients)
    resident.transpose_device(transpose_loads,volumes,expected)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        stream.transpose_device(transpose_loads,volumes,out)
    np.testing.assert_allclose(out.numpy(),expected.numpy(),rtol=budget,atol=budget)
    work = sum(np.sum(result.numpy().astype(float))*.125 for result in stream.outputs.values())
    np.testing.assert_allclose(np.sum(out.numpy()*coefficients),work,rtol=budget,atol=budget)
    pointers = [a.ptr for a in stream.retained_arrays()]
    owner.update_coefficients_device(wp.array((-coefficients)[None],dtype=real,device=device))
    with pytest.raises(ValueError,match='stale'):
        stream.check()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            stream.launch()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            wp.capture_launch(capture.graph)
    else:
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            stream.launch()
    stream.check()
    assert pointers == [a.ptr for a in stream.retained_arrays()]
    for key,result in stream.outputs.items():
        np.testing.assert_allclose(result.numpy(),-target[key].numpy(),rtol=budget,atol=budget)
    grid.update(q[::-1],h)
    queries.assign(wp.array(np.pad(q[::-1],((0,0),(0,1))),dtype=vec,device=device))
    stream.launch()
    stream.check()
    for key,result in stream.outputs.items():
        np.testing.assert_allclose(result.numpy(),-target[key].numpy()[::-1],rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('mode',['gradient','hessian','bundle'])
@pytest.mark.parametrize('kernel,degree',[
    (kernel,degree) for kernel in ('w2','w4','w6','cubic') for degree in (0,1,2,3)
])
def test_polygon_derivative_coefficient_loads(device,precision,budget,degree,mode,kernel,monkeypatch):
    rectangle = np.array([[0.,0.],[2.,2.]])
    polygon = edges([[0.,0.],[2.,0.],[2.,2.],[0.,2.]])
    q = np.array([[.25,.25],[0.,1.],[2.125,1.],[1.,1.],[1.875,1.875],[3.,4.],[.0625,.125]])
    h = np.array([.375,.25,.375,.25,.375,.25,.375])
    origin = np.array([.25,-.5])
    alphas = monomials(2,degree)
    coefficients = np.array([[.75,-.25],[.5,-2.],[-1.,.125],[.25,.75],[-.125,.375],[.875,-.5],[.125,-.25],[-.25,.125],[.0625,.25],[-.125,.1875]])[:len(alphas)]
    differential = mode=='bundle'
    solid = 'outside' if differential else 'inside'
    derivative = {'gradient':(0,),'hessian':(0,1),'bundle':()}[mode]
    resident,owner,grid = prepare(polygon,q,h,coefficients,origin,kernel,precision,device,solid,
                                  derivative=derivative,differential=differential,hessian=differential,transpose=True)
    def array(values,dtype=resident.evaluator.api.real):
        return wp.array(np.asarray(values),dtype=dtype,device=device)
    x = array(np.pad(q,((0,0),(0,1))),resident.evaluator.api.vec)
    support = array(h)
    stream = owner.prepare_streamed_device(x,support,query_capacity=3,pair_capacity=12,transpose=True)
    if differential and degree==3 and resident.evaluator.device.is_cuda:
        assert len(resident.partial_actions)==2
        assert all(batch.partial_actions is resident.partial_actions for batch in stream.batches)
        assert all(plan.data.ptr in {buffer.ptr for buffer in stream.retained_arrays()} for _,plan in resident.partial_actions)
    for b in [resident,*stream.batches]:
        assert b.pairs.size==b.work.size==b.neighbors.reverse.size==0
        assert b.coefficient_partials.shape[0]<=1
    if differential:
        rng = np.random.default_rng(581)
        host_loads = {key:rng.integers(-8,9,value.numpy().shape)/16.
                      for key,value in resident.results.items()}
        loads = {key:array(host_loads[key],value.dtype) for key,value in resident.results.items()}
        jets = ((),(0,),(1,),(0,0),(0,1),(1,1))
        g = host_loads['gradient'].copy()
        g[:,0,0] += host_loads['divergence']
        g[:,1,1] += host_loads['divergence']
        g[:,1,0] += host_loads['curl']
        g[:,0,1] -= host_loads['curl']
        z = host_loads['hessian']
        jet_loads = (host_loads['interpolation'],g[:,:,0],g[:,:,1],z[:,:,0,0]+host_loads['laplacian'],
                     z[:,:,0,1]+z[:,:,1,0],z[:,:,1,1]+host_loads['laplacian'])
    else:
        host_loads = np.arange(1,1+2*len(q)).reshape(-1,2)/16.-.25
        loads = array(host_loads)
        jets,jet_loads = (derivative,),(host_loads,)

    volume = np.array([.5,1.25,.125,1.,0.,.75,.25])
    volumes = array(volume)
    out_resident, out_stream = wp.empty_like(owner.coefficients), wp.empty_like(owner.coefficients)

    def action():
        if differential:
            resident.launch(loads=loads,volumes=volumes,coefficient_loads=out_resident)
        else:
            resident.launch()
            resident.transpose_device(loads,volumes,out_resident)
        stream.transpose_device(loads,volumes,out_stream)

    def verify(points,radii,multipliers):
        resident.check()
        stream.check()
        expected = np.zeros_like(coefficients)
        host_coefficients = owner.coefficients.numpy()[0]
        forward = []
        for ds,ell in zip(jets,jet_loads):
            def integrate(bounds,order):
                return np.array([rectangle_monomials(bounds,p,r,origin,alphas,kernel,order,ds)
                                 for p,r in zip(points,radii)])
            fine = integrate(rectangle,96)
            np.testing.assert_allclose(integrate(rectangle,64),fine,rtol=1.e-10,atol=1.e-10)
            if solid=='outside':
                fine = integrate([[-8.,-8.],[8.,8.]],96)-fine
            expected += fine.T @ (ell*multipliers[:,None])
            forward.append(fine @ host_coefficients)
        if differential:
            value,gx,gy,xx,xy,yy = forward
            gradient = np.stack((gx,gy),axis=-1)
            hessian = np.stack((np.stack((xx,xy),axis=-1),np.stack((xy,yy),axis=-1)),axis=-2)
            forward_results = dict(interpolation=value,gradient=gradient,hessian=hessian,
                                   laplacian=xx+yy,divergence=gx[:,0]+gy[:,1],curl=gx[:,1]-gy[:,0])
            for name,result in resident.results.items():
                np.testing.assert_allclose(result.numpy(),forward_results[name],rtol=budget,atol=budget)
        else:
            np.testing.assert_allclose(resident.values.numpy(),forward[0],rtol=budget,atol=budget)
        assert np.max(np.abs(expected))>1.e-2
        if differential:
            work = sum(np.sum(value.numpy()*host_loads[key]*multipliers.reshape((-1,)+(1,)*(value.numpy().ndim-1)))
                       for key,value in resident.results.items())
        else:
            work = np.sum(resident.values.numpy()*host_loads*multipliers[:,None])
        np.testing.assert_allclose(work,np.sum(expected*host_coefficients),rtol=budget,atol=budget)
        for out in (out_resident,out_stream):
            applied = out.numpy()[0]
            np.testing.assert_allclose(applied,expected,rtol=budget,atol=budget)
            np.testing.assert_allclose(np.sum(applied*host_coefficients),work,rtol=budget,atol=budget)

    action()
    verify(q,h,volume)
    q2,h2 = q[::-1].copy(),h[::-1].copy()
    changed_volume = volume[::-1].copy()
    grid.update(q2,h2)
    x.assign(array(np.pad(q2,((0,0),(0,1))),x.dtype))
    support.assign(array(h2))
    volumes.assign(array(changed_volume))
    owner.update_coefficients_device(array((-coefficients)[None]))
    with pytest.raises(ValueError,match='stale'):
        stream.check()
    if differential and degree==1:
        with pytest.raises(ValueError,match='available differential result names'):
            resident.transpose_device({'unknown':volumes},volumes,out_resident)
        with pytest.raises(ValueError,match='overlap'):
            resident.transpose_device(loads,volumes,owner.coefficients)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        resident.update_device(x,support)
        action()
    verify(q2,h2,changed_volume)
    if differential and degree==1:
        volumes.assign(array(-changed_volume))
        action()
        assert np.isnan(out_resident.numpy()).all() and np.isnan(out_stream.numpy()).all()
        assert np.isnan(resident.gradient.numpy()).all()
        volumes.assign(array(changed_volume))
        action()
        verify(q2,h2,changed_volume)


def test_polygon_degree_four_derivatives_reject_before_preparation(monkeypatch):
    degree = 4
    domain = edges([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    geometry = Geometry.polygon(wp.array(domain,dtype=wp.float32,device='cpu'))
    controls = wp.ones((1,len(monomials(2,degree)),1),dtype=wp.float32,device='cpu')
    origin = wp.array([.25,.25],dtype=wp.float32,device='cpu')
    field = PolynomialField(geometry,controls,degree=degree,origin=origin)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device('cpu'),True)
        for options in ({'derivative':(0,)},{'differential':True,'hessian':True}):
            with pytest.raises(NotImplementedError,match='polygon derivatives above cubic degree'):
                FieldEvaluator(field,kernel='cubic',precision='float32',device='cpu',**options)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_field_and_coefficient_loads_follow_nonperiodic_frame(device,precision,budget,monkeypatch):
    from warpSPHBoundaries.fluxbridge import DeviceSearch
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots

    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(data,dtype=real):
        return wp.array(np.asarray(data),dtype=dtype,device=device)
    polygon = edges([[0,0],[2,0],[2,2],[0,2]])
    positions = np.array([[.25,.75],[1,1],[.125,.125],[2.125,1],[3,3]])
    supports = array(np.full(len(positions),.375))
    world = array(positions)
    origin = array([.25,-.5])
    controls = array([[[1.,.25],[.5,-2.],[-1.,.125]]])
    geometry = Geometry.polygon(array(polygon))
    domain = SimpleNamespace(dim=2,min=array([-4,-4]),max=array([4,4]),periodic=array([False,False],wp.bool))
    slots = makeHashMapSlots(len(positions),domain,array([.375]),device=device)
    grid = slots.update_device(world,supports)
    center,rotation = array([0,0]),array(np.eye(2))
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                          cell_capacity=512,device=device,frame=(center,rotation))
    status = wp.zeros(1,dtype=int,device=device)
    queries = wp.empty(len(positions),dtype=vec,device=device)
    search.local_queries_device(world,out=queries,status=status)
    field = PolynomialField(geometry,controls,degree=1,origin=origin)
    kwargs = dict(kernel='w6',precision=precision,device=device,search=search)
    owner = FieldEvaluator(field,**kwargs)
    transpose = owner.prepare_streamed_device(queries,supports,query_capacity=2,pair_capacity=8,transpose=True)
    jets = FieldEvaluator(field,differential=True,hessian=True,**kwargs).prepare_device(queries,supports,pair_capacity=20)
    loads = wp.full(jets.values.shape,.25,dtype=real,device=device)
    volumes = wp.full(len(positions),.5,dtype=real,device=device)
    coefficients = wp.empty_like(owner.coefficients)
    def action():
        search.local_queries_device(world,out=queries,status=status)
        jets.update_device(queries,supports)
        jets.launch()
        transpose.transpose_device(loads,volumes,coefficients)
    action()
    jets.check()
    transpose.check()
    previous = {k:v.numpy().copy() for k,v in jets.results.items()}
    previous_loads = coefficients.numpy().copy()
    # Rotate and translate the world geometry, with the queries moving with
    # the frame in reversed order. Body-coordinate tensors keep their basis.
    C = np.array([.5,-.25])
    R = np.array([[0,-1],[1,0]])
    center.assign(array(C))
    rotation.assign(array(R))
    world.assign(array(positions[::-1]@R.T+C))
    slots.update_device(world,supports)
    search.update_frame_device(center,rotation)
    with pytest.raises(ValueError,match='stale'):
        transpose.check()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        action()
    jets.check()
    transpose.check()
    for key,values in jets.results.items():
        np.testing.assert_allclose(values.numpy(),previous[key][::-1],rtol=budget,atol=budget)
    np.testing.assert_allclose(coefficients.numpy(),previous_loads,rtol=budget,atol=budget)


@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('derivative',[(),(0,),(1,)])
def test_affine_polygon_against_frozen_area(precision,budget,device,kernel,derivative):
    fixture=Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json'
    origin=np.array([2.,-.5])
    controls=np.array([[.75,-1.],[1.5,.5],[-.125,2.]])
    for case in json.loads(fixture.read_text())['cases']:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        v=np.array(case['vertices'],dtype=float)
        if np.linalg.det(v[1:]-v[0])<0:v=v[::-1]
        q=np.array([case['query']],dtype=float)
        moments={tuple(r['alpha']):float(value) for r,value in zip(case['requests'],case['values']) if tuple(r['derivative'])==derivative}
        expected=(controls[0]+(q[0]-origin)@controls[1:])*moments[0,0]
        expected+=np.array([moments[1,0],moments[0,1]])@controls[1:]
        batch,_,_=prepare(edges(v),q,[float(case['h'])],controls,origin,kernel,precision,device,derivative=derivative)
        batch.launch();batch.check()
        np.testing.assert_allclose(batch.numpy()[0],expected,rtol=budget,atol=budget)


@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('device',DEVICES)
def test_affine_polygon_hole_updates_and_complement(precision,budget,device,monkeypatch):
    # Split the rectangular arms into independent area triangles for the oracle.
    outer=np.array([[0,0],[2,0],[2,2],[0,2]])
    inner=np.array([[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]])
    domain=np.concatenate((edges(outer),edges(inner[::-1])))
    q=np.array([[.25,.75],[1,1],[.55,.52],[2.1,1],[4,4]])
    h=np.full(len(q),.4)
    origin=np.array([.25,-.5])
    controls=np.array([[1.,.25],[.5,-2.],[-1.,.125]])
    all_space=controls[0]+(q-origin)@controls[1:]
    expected=np.zeros_like(all_space)
    for i,x in enumerate(q):
        for vertices,sign in ((outer,1),(inner,-1)):
            for triangle in vertices[[[0,1,2],[0,2,3]]]:
                z=boundary_oracle(tuple(triangle.ravel()),tuple(x),h[i],4,128)
                expected[i]+=sign*(z[0]*all_space[i]+z[6:8]@controls[1:])
    for solid,target in [('inside',expected),('outside',all_space-expected)]:
        batch,owner,_=prepare(domain,q,h,controls,origin,'w2',precision,device,solid)
        batch.launch();batch.check()
        np.testing.assert_allclose(batch.numpy(),target,rtol=budget,atol=budget)
        updated=wp.array((-controls)[None],dtype=getattr(wp,precision),device=device)
        owner.update_coefficients_device(updated)
        with pytest.raises(ValueError,match='stale'):batch.check()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            batch.launch()
        batch.check()
        np.testing.assert_allclose(batch.numpy(),-target,rtol=budget,atol=budget)

@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('device',DEVICES)
def test_constant_polygon_queries_and_origin(precision,budget,device):
    domain=edges(np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]]))
    q=np.array([[1.,1.],[0.,1.],[3.,1.]])
    h=np.full(3,.25)
    controls=np.array([[3.,-2.]])
    batch,owner,grid=prepare(domain,q,h,controls,[1.,1.],'w2',precision,device)
    batch.check()
    batch.launch()
    batch.check()
    expected=np.array([1.,.5,0.])[:,None]*controls
    np.testing.assert_allclose(batch.numpy(),expected,rtol=budget,atol=budget)
    moved = q[::-1].copy()
    grid.update(moved,h)
    x = wp.array(np.pad(moved,((0,0),(0,1))),dtype=batch.evaluator.api.vec,device=device)
    batch.update_device(x,batch.h)
    with pytest.raises(ValueError,match='stale'):
        batch.check()
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.numpy(),expected[::-1],rtol=budget,atol=budget)
    geometry = owner.evaluator.geometry
    geometry.update_device(wp.array(domain,dtype=getattr(wp,precision),device=device))
    batch.launch()
    with pytest.raises(ValueError):
        batch.check()
    assert np.isnan(batch.numpy()).all()
    owner.evaluator.device_search.rebuild_device()
    owner.update_coefficients_device(wp.array(controls[None],dtype=getattr(wp,precision),device=device))
    batch.update_device(x,batch.h)
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.numpy(),expected[::-1],rtol=budget,atol=budget)
    invalid,owner,_=prepare(domain,q,h,controls,[float('nan'),1.],'w2',precision,device)
    updated=wp.array((-controls)[None],dtype=getattr(wp,precision),device=device)
    owner.update_coefficients_device(updated)
    with pytest.raises(ValueError,match='invalid'):
        invalid.check()

@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('axis',[0,1])
@pytest.mark.parametrize('degree',[0,1])
def test_polygon_gradient_full_half_and_complement(precision,budget,device,axis,degree,monkeypatch):
    domain=edges(np.array([[0.,0.],[2.,0.],[2.,2.],[0.,2.]]))
    q=np.array([[1.,1.],[0.,1.],[3.,1.]])
    h=np.full(3,.4)
    origin=np.array([-.25,.125])
    controls=np.array([[1.,2.],[.3,.5],[-.25,.75]])
    # For a wall along y at x=0, integral of W across the diameter is
    # 2(7/pi)/h * integral_0^1 (1-r)^4(1+4r)dr = 14/(3*pi*h).
    slopes=controls[1:] if degree else np.zeros_like(controls[1:])
    expected=np.array([slopes[axis],.5*slopes[axis],np.zeros(2)])
    if axis==0:
        expected[1]+=14/(3*np.pi*h[1])*(controls[0]+(q[1]-origin)@slopes)
    for solid,target in [('inside',expected),('outside',slopes[axis]-expected)]:
        batch,_,_=prepare(domain,q,h,controls if degree else controls[:1],origin,'w2',
                          precision,device,solid,derivative=(axis,))
        batch.launch()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            batch.launch()
        batch.check()
        np.testing.assert_allclose(batch.numpy(),target,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_affine_field_near_wall_zero_crossing(precision,budget,device):
    # From the 2048² square: the affine value changes sign on the right wall.
    # Directly integrate the C2 mass and right-face kernel for this half plane.
    domain=edges(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    q=np.array([[0.999755859375,0.501220703125]])
    h=float(np.dtype(precision).type(2.6/2048))
    origin=np.array([.5,.5])
    coefficients=np.array([[-.5],[1.],[.75]])
    t=(1-q[0,0])/h
    nodes,weights=np.polynomial.legendre.leggauss(64)
    u=(1+nodes)/2
    def chord(s):
        cap=np.sqrt(1-s*s)
        r=np.hypot(s,cap*u)
        return cap*np.dot(weights,(7/np.pi)*(1-r)**4*(1+4*r))
    mass=.5+.5*t*np.dot(weights,[chord(s*t) for s in u])
    field_on_wall=coefficients[0,0]+(1-origin[0])*coefficients[1,0]+(q[0,1]-origin[1])*coefficients[2,0]
    expected=coefficients[1,0]*mass-field_on_wall*chord(t)/h
    batch,_,_=prepare(domain,q,[h],coefficients,origin,'w2',precision,device,derivative=(0,))
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.numpy()[0,0],expected,rtol=budget,atol=budget)


@pytest.mark.parametrize('device', DEVICES)
def test_cubic_polygon_affine_hessian_flat_and_grazing(device):
    # A resolved wall field close to its zero crossing and the outer-spline
    # tangent chart in the same 512² physical support schedule.
    domain = edges(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]))
    q = np.array([[.9970703125,.4990234375],[.0009765625,.0048828125]],dtype=np.float32)
    h = np.full(len(q),2.6/512,dtype=np.float32)
    origin = np.array([.5,.5])
    coefficients = np.array([[1.,-.5],[.25,1.],[-.5,.75]])
    batch, _, _ = prepare(domain,q,h,coefficients,origin,'cubic','float32',device,
                          differential=True,hessian=True)
    result = batch.launch()
    batch.check()
    args = (domain,q.astype(float),h.astype(float),coefficients,origin,'cubic')
    fine = boundary_hessian(*args,96)
    np.testing.assert_allclose(boundary_hessian(*args,64),fine,rtol=1.e-11,atol=1.e-11)
    np.testing.assert_allclose(result['hessian'].numpy(),np.moveaxis(fine,-1,1),rtol=1.e-5,atol=1.e-5)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6', 'cubic'])
@pytest.mark.parametrize('degree', [0, 1])
def test_polygon_hessians_against_boundary_trace(device, precision, budget, kernel, degree, monkeypatch):
    outer = edges(np.array([[0, 0], [2, 0], [2, 2], [0, 2]]))
    hole = edges(np.array([[.5, .5], [.5, 1.5], [1.5, 1.5], [1.5, .5]]))
    domain = np.concatenate((outer, hole)).astype(precision)
    q = np.array([[0, 1], [.125, .125], [-.125, -.125], [.55, .52], [1, 1],
                  [2.125, 1.75], [4, 4], [0, 0], [.125, 1], [-.125, 1]], dtype=precision)
    h = np.full(len(q), .375, dtype=precision)
    coefficients = np.array([[.75, -.25], [.5, -2], [-1, .125]], dtype=precision)
    if degree == 0:
        coefficients = coefficients[:1]
    origin = np.array([.25, -.5], dtype=precision)
    args = [a.astype(float) for a in (domain, q, h, coefficients, origin)]
    fine = boundary_hessian(*args, kernel, 96)
    np.testing.assert_allclose(boundary_hessian(*args, kernel, 64), fine, rtol=1e-12, atol=1e-12)
    for solid, sign in [('inside', 1), ('outside', -1)]:
        bundle, _, _ = prepare(domain, q, h, coefficients, origin, kernel, precision, device,
                               solid, differential=True, hessian=True)
        results = bundle.launch()
        bundle.check()
        assert bundle.pairs.size == bundle.work.size == 0
        with monkeypatch.context() as patch:
            block(patch, wp.get_device(device), True)
            bundle.launch()
        hessian = results['hessian'].numpy()
        np.testing.assert_allclose(hessian, sign*np.moveaxis(fine, -1, 1), rtol=budget, atol=budget)
        np.testing.assert_array_equal(hessian[:, :, 0, 1], hessian[:, :, 1, 0])
        np.testing.assert_array_equal(results['laplacian'].numpy(), np.trace(hessian, axis1=2, axis2=3))
        gradient = results['gradient'].numpy()
        np.testing.assert_array_equal(results['divergence'].numpy(), gradient[:, 0, 0]+gradient[:, 1, 1])
        np.testing.assert_array_equal(results['curl'].numpy(), gradient[:, 1, 0]-gradient[:, 0, 1])
        for derivative, expected in [((), results['interpolation'].numpy()), ((0,), gradient[:, :, 0]), ((1,), gradient[:, :, 1])]:
            batch, _, _ = prepare(domain, q, h, coefficients, origin, kernel, precision, device,
                                  solid, derivative=derivative)
            batch.launch()
            batch.check()
            np.testing.assert_allclose(batch.numpy(), expected, rtol=budget, atol=budget)
        for derivative in [(0, 1), (0, 0), (1, 1), (1, 0)]:
            batch, _, _ = prepare(domain, q, h, coefficients, origin, kernel, precision, device,
                                  solid, derivative=derivative)
            batch.launch()
            with monkeypatch.context() as patch:
                block(patch, wp.get_device(device), True)
                batch.launch()
            batch.check()
            np.testing.assert_allclose(batch.numpy(), sign*fine[:, derivative[0], derivative[1]],
                                       rtol=budget, atol=budget)
            np.testing.assert_allclose(batch.numpy(), hessian[:, :, derivative[0], derivative[1]],
                                       rtol=budget, atol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('solid', ['inside', 'outside'])
@pytest.mark.parametrize('degree', [0, 1])
def test_polygon_value_coefficient_transpose(device, precision, budget, solid, degree, monkeypatch):
    outer = np.array([[0,0],[2,0],[2,2],[0,2]])
    inner = np.array([[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]])
    domain = np.concatenate((edges(outer),edges(inner[::-1])))
    q = np.array([[.25,.75],[1,1],[.5625,.53125],[2.125,1],[4,4]])
    h = np.full(len(q), .375)
    origin = np.array([.25,-.5])
    coefficients = np.array([[.75,-.25],[.5,-2],[-1,.125]])[:1+2*degree]
    loads = np.array([[.5,-1.25], [.25,.5], [-2,.75], [0,.25], [.5,1.25]])
    volume = np.array([.5,.125,1.5,.25,0.])
    batch, owner, grid = prepare(domain, q, h, coefficients, origin, 'w2', precision, device, solid, transpose=True)
    real = getattr(wp,precision)
    wp_loads, wp_volumes = (wp.array(a,dtype=real,device=device) for a in (loads,volume))
    output = wp.empty_like(owner.coefficients)
    assert batch.pairs.size == 0
    basis = np.zeros((len(q),len(coefficients)))
    for row,x in enumerate(q):
        for vertices,sign in ((outer,1),(inner,-1)):
            for triangle in vertices[[[0,1,2],[0,2,3]]]:
                integral = boundary_oracle(tuple(triangle.ravel()),tuple(x),h[row],4,96)
                basis[row,0] += sign*integral[0]
                if degree:
                    basis[row,1:] += sign*(integral[6:8]+(x-origin)*integral[0])
    if solid == 'outside':
        whole = np.column_stack((np.ones(len(q)),q-origin))
        basis = whole[:,:len(coefficients)]-basis
    expected = basis.T @ (volume[:,None]*loads)

    def action():
        batch.launch()
        batch.transpose_device(wp_loads,wp_volumes,output)

    action()
    with monkeypatch.context() as patch:
        block(patch, wp.get_device(device), True)
        action()
    batch.check()
    np.testing.assert_allclose(output.numpy()[0],expected,rtol=budget,atol=budget)

    for controls in (coefficients, -2*coefficients):
        owner.update_coefficients_device(wp.array(controls[None],dtype=real,device=device))
        action()
        lhs = np.sum(batch.numpy()*volume[:,None]*loads)
        rhs = np.sum(controls*output.numpy()[0])
        np.testing.assert_allclose(lhs,rhs,rtol=budget,atol=budget)
        np.testing.assert_allclose(output.numpy()[0],expected,rtol=budget,atol=budget)
    wp_volumes.fill_(-1.)
    action()
    assert np.isnan(output.numpy()).all()
    with pytest.raises(ValueError,match='coefficient loads'):
        batch.check()
    wp_volumes.assign(volume)
    action()
    batch.check()
    np.testing.assert_allclose(output.numpy()[0],expected,rtol=budget,atol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree', [2, 3])
def test_polygon_higher_values_and_transpose(device, precision, budget, kernel, degree):
    outer = np.array([[0,0],[2,0],[2,2],[0,2]])
    inner = np.array([[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]])
    domain = np.concatenate((edges(outer),edges(inner[::-1])))
    q = np.array([[.25,.75],[1,1],[.5625,.53125],[2.125,1],[4,4]])
    h = np.full(len(q), .375)
    origin = np.array([.25,-.5])
    alphas = monomials(2,degree)
    coefficients = (np.arange(1,1+2*len(alphas)).reshape(-1,2)%7-3)/16
    loads = np.array([[.5,-1.25],[.25,.5],[-2,.75],[0,.25],[.5,1.25]])
    volume = np.array([.5,.125,1.5,.25,0.])
    real = getattr(wp, precision)
    batch, owner, _ = prepare(domain,q,h,coefficients,origin,kernel,precision,device,transpose=True)
    def oracle(order, derivative=()):
        return np.array([rectangle_monomials(outer[[0,2]],x,s,origin,alphas,kernel,order,derivative)
                         -rectangle_monomials(inner[[0,2]],x,s,origin,alphas,kernel,order,derivative)
                         for x,s in zip(q,h)])
    basis = oracle(96)
    np.testing.assert_allclose(oracle(64),basis,rtol=1e-12,atol=1e-12)
    output = wp.empty_like(owner.coefficients)
    batch.launch()
    batch.transpose_device(wp.array(loads,dtype=real,device=device),wp.array(volume,dtype=real,device=device),output)
    batch.check()
    np.testing.assert_allclose(batch.numpy(),basis @ coefficients,rtol=budget,atol=budget)
    np.testing.assert_allclose(output.numpy()[0],basis.T @ (volume[:,None]*loads),rtol=budget,atol=budget)
    differential, _, _ = prepare(domain,q,h,coefficients,origin,kernel,precision,device,
                                 differential=True,hessian=True)
    jets = differential.launch()
    differential.check()
    for derivative in ((0,),(1,),(0,0),(0,1),(1,1)):
        fine = oracle(192,derivative)
        np.testing.assert_allclose(oracle(128,derivative),fine,rtol=1e-11,atol=1e-11)
        actual = jets['gradient'].numpy()[:,:,derivative[0]] if len(derivative)==1 else jets['hessian'].numpy()[:,:,derivative[0],derivative[1]]
        np.testing.assert_allclose(actual,fine @ coefficients,rtol=budget,atol=budget)
        if kernel == 'w6' and precision == 'float32' and derivative in ((0,), (0,1)):
            single, _, _ = prepare(domain,q,h,coefficients,origin,kernel,precision,device,
                                   derivative=derivative)
            single.launch()
            single.check()
            np.testing.assert_allclose(single.numpy(),fine @ coefficients,rtol=budget,atol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ['w2','w4','w6','cubic'])
def test_polygon_cubic_products_through_degree_nine(device, precision, budget, kernel):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    def array(a,dtype=real):
        return wp.array(np.asarray(a),dtype=dtype,device=device)
    rect = np.array([[0.,0.],[1.,1.]])
    directed = edges([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    geo = Geometry.polygon(array(directed))
    origin = np.array([.5,.25])
    alphas = monomials(2,3)
    full = monomials(2,9)
    lhs = (np.arange(40).reshape(-1,2,2)%7-3)/16
    rhs = (np.arange(20).reshape(-1,2)%11-5)/16
    scalar = (np.arange(10)%7-3)/16
    fields = [PolynomialField(geo,array(a[None]),degree=3,origin=array(origin)) for a in (lhs,rhs,scalar)]
    product = fields[0].product(fields[1],action='matmul').product(fields[2])
    assert product.degree == 9 and product.shape == (2,)
    expected = np.zeros((len(full),2))
    for i,(a,b) in enumerate(alphas):
        for j,(c,d) in enumerate(alphas):
            for k,(e,f) in enumerate(alphas):
                expected[full.index((a+c+e,b+d+f))] += scalar[k]*(lhs[i] @ rhs[j])
    np.testing.assert_allclose(product.coefficients.numpy()[0],expected,rtol=budget,atol=budget)
    q = np.array([[.125,.125],[1.125,1.125],[.5,.5],[2.,2.]])
    h = np.full(len(q),.375)
    search, _ = search_for(geo,q,h)
    options = dict(kernel=kernel,precision=precision,device=device,search=search)
    owner = FieldEvaluator(product,**options)
    transpose = kernel == 'w2'
    batch = owner.prepare_device(array(np.pad(q,((0,0),(0,1))),vec),array(h),pair_capacity=32,transpose=transpose)
    batch.launch()
    batch.check()
    reference = np.array([rectangle_monomials(rect,x,r,origin,full,kernel,96) for x,r in zip(q,h)])
    np.testing.assert_allclose(batch.numpy(),reference @ expected,rtol=budget,atol=budget)
    if transpose:
        volumes = np.array([.25,.5,.75,0.])
        loads = np.array([[.25,1.],[-1.,.5],[.75,-1.],[0.,0.]])
        output = wp.empty_like(owner.coefficients)
        batch.transpose_device(array(loads),array(volumes),output)
        batch.check()
        np.testing.assert_allclose(output.numpy()[0],reference.T @ (volumes[:,None]*loads),rtol=budget,atol=budget)
    other_origin = PolynomialField(geo,array(scalar[None]),degree=3,origin=array(origin+.25))
    invalid = fields[2].product(other_origin)
    assert invalid.status.numpy()[0] != 0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('layout',('compact','spanning'))
@pytest.mark.parametrize('kernel', ('w2', 'w4', 'w6', 'cubic'))
def test_periodic_constant_polygon_field_and_loads(device,precision,budget,layout,kernel,monkeypatch):
    from warpSPHBoundaries.fluxbridge import DeviceSearch, Request
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference, whole_support

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    array=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    edges_,seams,rectangles,center,sites=fixture(layout)
    moved,*_ = fixture(layout,shifted_cut=True)
    points=sites.astype(precision)
    moved_points=points[::-1].copy()
    moved_points[::2,0]+=4
    supports=np.full(len(points),.375,dtype=precision)
    short=np.full_like(supports,.34375)
    initial=np.array([[1.375,-.625]],dtype=precision)
    replacement=np.array([[.875,-1.25]],dtype=precision)
    zero=(0,0)
    derivatives=((),(0,),(1,),(0,0),(0,1),(1,1))
    requests=tuple(Request(zero,d) for d in derivatives)
    powers=np.array([r.scale for r in requests])
    full=whole_support(requests,kernel)
    cases=[(points,supports,edges_,initial)]
    if seams is not None:
        cases.append((points,supports,moved,initial))
    cases.append((moved_points,short,moved,replacement))
    references=[]
    for world,h,_,_ in cases:
        exact=periodic_reference(rectangles,world,h,requests,kernel,96)
        coarser=periodic_reference(rectangles,world,h,requests,kernel,72)
        np.testing.assert_allclose(exact,coarser,atol=2.e-11,rtol=2.e-11)
        references.append(exact)

    def field_results(jet,controls):
        values=jet[:,0,None]*controls
        gradient=jet[:,None,1:3]*controls[:,:,None]
        hessian=jet[:,3:][:,None,[0,1,1,2]].reshape((-1,1,2,2))*controls[:,:,None,None]
        return dict(interpolation=values,gradient=gradient,hessian=hessian,
                    laplacian=hessian[:,:,0,0]+hessian[:,:,1,1],
                    divergence=gradient[:,0,0]+gradient[:,1,1],
                    curl=gradient[:,1,0]-gradient[:,0,1])

    for solid in ('inside','outside'):
        folded=points.copy()
        folded[:,0]=(folded[:,0]+2)%4-2
        grid=ParticleHashFixture(folded,supports,precision=precision,device=device,qmin=(-2,-2),
                                 cells=(8,8),width=.5,bound=.4375)
        geometry=Geometry.polygon(array(edges_),solid=solid,periodic_seams=None if seams is None else array(seams,int))
        search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                            frame=(array(center),array(np.eye(2))),periodic=array([True,False],bool),
                            domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
        field=PolynomialField.constant(geometry,array(initial),origin=array([.125,-.25]))
        owner=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=search,
                             differential=True,hessian=True)
        physical=array(points)
        radii=array(supports)
        queries=wp.empty(len(points),dtype=vec,device=device)
        status=wp.empty(1,dtype=int,device=device)
        search.local_queries_device(physical,out=queries,status=status)
        resident=owner.prepare_device(queries,radii,pair_capacity=128,transpose=True)
        windows=owner.prepare_streamed_device(queries,radii,query_capacity=4,pair_capacity=64,transpose=True)
        rng=np.random.default_rng(1742)
        host_loads={key:rng.uniform(-.5,.5,size=value.numpy().shape).astype(precision)
                    for key,value in resident.results.items()}
        loads={key:array(host_loads[key],value.dtype) for key,value in resident.results.items()}
        volume=np.linspace(.0625,.125,len(points),dtype=precision)
        volumes=array(volume)
        force=wp.empty_like(owner.coefficients)
        window_force=wp.empty_like(owner.coefficients)
        resident.launch(loads=loads,volumes=volumes,coefficient_loads=force)
        windows.launch()
        windows.transpose_device(loads,volumes,window_force)
        for step,((world,h,directed,controls),reference) in enumerate(zip(cases,references)):
            if step:
                mapped=world.copy()
                mapped[:,0]=(mapped[:,0]+2)%4-2
                grid.update(mapped,h)
                physical.assign(array(world))
                radii.assign(array(h))
                new_controls=array(controls[:,None,:])
                if seams is not None:
                    geometry.update_device(array(directed))
                    search.rebuild_device()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if step:
                    search.local_queries_device(physical,out=queries,status=status)
                    owner.update_coefficients_device(new_controls)
                    resident.update_device(queries,radii)
                resident.launch(loads=loads,volumes=volumes,coefficient_loads=force)
                windows.launch()
                windows.transpose_device(loads,volumes,window_force)
            assert status.numpy()[0]==0
            resident.check()
            windows.check()
            assert resident.pairs.capacity==resident.work.capacity==0
            assert all(batch.pairs.capacity==batch.work.capacity==0 for batch in windows.batches)
            jet=(reference if solid=='inside' else full-reference)*h.astype(float)[:,None]**powers
            observations=field_results(jet,controls.astype(float))
            basis_work=[]
            for component in range(2):
                unit=field_results(jet,np.eye(2)[component:component+1])
                basis_work.append(sum(np.sum(host_loads[key]*result*volume.reshape((-1,)+(1,)*(result.ndim-1)))
                                      for key,result in unit.items()))
            np.testing.assert_allclose(force.numpy()[0,0],basis_work,atol=budget,rtol=budget)
            np.testing.assert_allclose(window_force.numpy()[0,0],basis_work,atol=budget,rtol=budget)
            product=0.
            work_scale=0.
            for key,expected in observations.items():
                actual=resident.results[key].numpy()
                np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget)
                np.testing.assert_array_equal(windows.outputs[key].numpy(),actual)
                terms=actual*host_loads[key]*volume.reshape((-1,)+(1,)*(actual.ndim-1))
                product+=terms.sum()
                work_scale+=np.abs(terms).sum()
            assert abs(product-(force.numpy()[0,0]*controls[0]).sum())<=budget*work_scale


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('axes',(1,2))
@pytest.mark.parametrize('kernel,degree', (('w2', 1), ('w4', 1), ('w6', 1), ('cubic', 1), ('w2', 2), ('w2', 3)))
def test_periodic_compact_polynomial_follows_each_image(device,precision,budget,axes,degree,kernel,monkeypatch):
    from warpSPHBoundaries.fluxbridge import DeviceSearch
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    array=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    ysize = .5 if axes == 1 else 1.875
    bounds = np.array([[-1.875, -ysize], [1.875, ysize]])
    polygon = edges([[-1.875, -ysize], [1.875, -ysize], [1.875, ysize], [-1.875, ysize]])
    center = np.array([1.75, 0. if axes == 1 else 1.75])
    image_offsets = [[4*x, 4*y] for x in range(-2, 4)
                     for y in ((0,) if axes == 1 else range(-2, 4))]
    origin=np.array([.125,-.25])
    points=np.array([[3.65625,.125],[3.8125,.4375],[3.625,-.375],
                     [-.1875,.5625],[1.5,.25]],dtype=precision)
    if axes == 2:
        points[:, 1] += 3.5
    moved = points[::-1].copy()
    moved[::2, :axes] += 4
    h=np.full(len(points),.375,dtype=precision)
    short=np.full_like(h,.34375)
    controls=np.array([[.75,-.25],[.5,-2.],[-1.,.125]],dtype=precision)
    if degree >= 2:
        controls = np.vstack((controls, [[.125, .25], [-.375, .0625], [.1875, -.125]])).astype(precision)
    if degree == 3:
        controls = np.vstack((controls, [[-.1875, .03125], [.0625, .125], [.125, -.1875],
                                         [-.0625, .09375]])).astype(precision)
    cases=((points,h,controls),(moved,short,-controls))
    derivatives=((),(0,),(1,),(0,0),(0,1),(1,1))
    alphas=monomials(2,degree)
    target=[]
    for world,lengths,_ in cases:
        def reference(order):
            return np.array([[sum(rectangle_monomials(bounds,p-center-image,H,origin,alphas,kernel,order,d)
                                  for image in image_offsets) for p,H in zip(world.astype(float),lengths)]
                             for d in derivatives])
        fine=reference(96)
        np.testing.assert_allclose(reference(72),fine,rtol=2.e-11,atol=2.e-11)
        target.append(fine)

    folded=points.copy()
    folded[:, :axes] = (folded[:, :axes] + 2) % 4 - 2
    grid=ParticleHashFixture(folded,h,precision=precision,device=device,qmin=(-2,-2),
                             cells=(8,8),width=.5,bound=.4375)
    domain=Geometry.polygon(array(polygon))
    search=DeviceSearch(domain,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                        frame=(array(center),array(np.eye(2))),periodic=array([True, axes == 2], bool),
                        domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
    field=PolynomialField(domain,array(controls[None]),degree=degree,origin=array(origin))
    owner=FieldEvaluator(field,differential=True,hessian=True,kernel=kernel,precision=precision,
                         device=device,search=search)
    world=array(points)
    support=array(h)
    local=wp.empty(len(points),dtype=vec,device=device)
    status=wp.empty(1,dtype=int,device=device)
    search.local_queries_device(world,out=local,status=status)
    resident=owner.prepare_device(local,support,pair_capacity=64,transpose=True)
    forward = owner.prepare_device(local, support, pair_capacity=64)
    stream=owner.prepare_streamed_device(local,support,query_capacity=3,pair_capacity=32,transpose=True)
    loads_host={key:np.random.default_rng(410+i).uniform(-.5,.5,size=out.numpy().shape).astype(precision)
                for i,(key,out) in enumerate(resident.results.items())}
    loads={key:array(loads_host[key],out.dtype) for key,out in resident.results.items()}
    volume=np.array([.125,.09375,.1875,.25,.0625],dtype=precision)
    volumes=array(volume)
    out,window_out=wp.empty_like(owner.coefficients),wp.empty_like(owner.coefficients)
    resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    stream.launch()
    stream.transpose_device(loads,volumes,window_out)
    gradients=loads_host['gradient'].astype(float)
    gradients[:,0,0]+=loads_host['divergence']
    gradients[:,1,1]+=loads_host['divergence']
    gradients[:,1,0]+=loads_host['curl']
    gradients[:,0,1]-=loads_host['curl']
    hessians=loads_host['hessian'].astype(float)
    jet_loads=(loads_host['interpolation'],gradients[:,:,0],gradients[:,:,1],
               hessians[:,:,0,0]+loads_host['laplacian'],hessians[:,:,0,1]+hessians[:,:,1,0],
               hessians[:,:,1,1]+loads_host['laplacian'])
    separate = []
    if kernel == 'w6' or degree == 3:
        for j in (0, 1, 4):
            evaluator = FieldEvaluator(field, derivative=derivatives[j], kernel=kernel,
                                       precision=precision, device=device, search=search)
            batch = evaluator.prepare_device(local, support, pair_capacity=64, transpose=True)
            coefficient_load = wp.empty_like(evaluator.coefficients)
            load = array(jet_loads[j])
            batch.launch()
            batch.transpose_device(load, volumes, coefficient_load)
            separate.append((j, evaluator, batch, load, coefficient_load))
    for step,((points,lengths,coeff),reference) in enumerate(zip(cases,target)):
        if step:
            folded=points.copy()
            folded[:, :axes] = (folded[:, :axes] + 2) % 4 - 2
            grid.update(folded,lengths)
            world.assign(array(points))
            support.assign(array(lengths))
            update=array(coeff[None])
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            if step:
                search.local_queries_device(world,out=local,status=status)
                owner.update_coefficients_device(update)
                resident.update_device(local,support)
                forward.update_device(local,support)
            forward.launch()
            resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
            stream.launch()
            stream.transpose_device(loads,volumes,window_out)
        assert status.numpy()[0]==0
        resident.check()
        forward.check()
        stream.check()
        offsets=resident.offsets.numpy()
        shifts=resident.shifts.numpy()
        assert any(len(np.unique(shifts[a:b, 0])) > 1 for a, b in zip(offsets[:-1], offsets[1:]))
        if axes == 2:
            assert any(len(np.unique(shifts[a:b, 1])) > 1 for a, b in zip(offsets[:-1], offsets[1:]))
        assert resident.pairs.capacity==resident.work.capacity==0
        value,gx,gy,xx,xy,yy=reference@coeff.astype(float)
        expected=dict(interpolation=value,gradient=np.stack((gx,gy),axis=-1),
                      hessian=np.stack((np.stack((xx,xy),axis=-1),np.stack((xy,yy),axis=-1)),axis=-2),
                      laplacian=xx+yy,divergence=gx[:,0]+gy[:,1],curl=gx[:,1]-gy[:,0])
        expected_load=sum(jet.T@(load*volume[:,None]) for jet,load in zip(reference,jet_loads))
        for result in (out,window_out):
            np.testing.assert_allclose(result.numpy()[0],expected_load,rtol=budget,atol=budget)
        work=0.
        for name,target_values in expected.items():
            actual=resident.results[name].numpy()
            np.testing.assert_allclose(actual,target_values,rtol=budget,atol=budget,err_msg=name)
            np.testing.assert_array_equal(stream.outputs[name].numpy(), actual)
            np.testing.assert_array_equal(forward.results[name].numpy(), actual)
            weights=volume.reshape((-1,)+(1,)*(actual.ndim-1))
            work+=np.sum(actual.astype(float)*loads_host[name]*weights)
        np.testing.assert_allclose(work,np.sum(out.numpy()[0].astype(float)*coeff),rtol=budget,atol=budget)
        for j, evaluator, batch, load, coefficient_load in separate:
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if step:
                    evaluator.update_coefficients_device(update)
                    batch.update_device(local, support)
                batch.launch()
                batch.transpose_device(load, volumes, coefficient_load)
            batch.check()
            assert batch.pairs.capacity == batch.work.capacity == 0
            result = batch.values.numpy()
            received = coefficient_load.numpy()[0]
            np.testing.assert_allclose(result, reference[j] @ coeff.astype(float),
                                       rtol=budget, atol=budget, err_msg=str(derivatives[j]))
            weighted_load = jet_loads[j].astype(precision).astype(float) * volume[:, None]
            expected = reference[j].T @ weighted_load
            np.testing.assert_allclose(received, expected, rtol=budget, atol=budget)
            np.testing.assert_allclose(np.sum(result * weighted_load), np.sum(received.astype(float) * coeff),
                                       rtol=budget, atol=budget)
