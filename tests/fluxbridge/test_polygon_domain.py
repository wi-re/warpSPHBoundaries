"""Canonical edge domains: independent fixtures, topology and resident updates."""
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceSearch,PolynomialField,ResistanceMaterial
from test_resident_search import DEVICES,TYPES,search_for,block


def edges(points):
    p=np.asarray(points)
    return np.stack((p,np.roll(p,-1,axis=0)),axis=1)


def prepare(vertices,q,h,requests,precision,device,kernel='w2',solid='inside'):
    real=getattr(wp,precision)
    g=Geometry.polygon(wp.array(vertices,dtype=real,device=device),solid=solid)
    s,grid=search_for(g,q,h)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=ev.api.vec,device=device)
    r=wp.array(h,dtype=real,device=device)
    return ev.prepare_device(x,r,pair_capacity=len(q)*len(vertices)),g,grid,x,r


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_polygon_independent_frozen_requests(device,precision,budget,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    for case in cases:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        p=np.asarray(case['vertices']);u=p[1]-p[0];v=p[2]-p[0];cross=u[0]*v[1]-u[1]*v[0]
        if cross<0:p=p[::-1]
        requests=tuple(Request(**r) for r in case['requests'])
        b,g,_,_,_=prepare(edges(p),np.array([case['query']]),[case['h']],requests,precision,device,kernel)
        b.launch();b.check();g.check();expected=np.array(case['values'],float)
        assert max(abs(b.numpy()[0]-expected)/(1+abs(expected)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_concave_holes_complements_and_boundary_limits(device,precision,budget):
    # L-shaped solid and a separate clockwise square hole in its lower arm.
    outer=[[0,0],[4,0],[4,1],[1,1],[1,4],[0,4]]
    hole=[[2,.2],[2,.8],[3,.8],[3,.2]]
    polygon=np.concatenate((edges(outer),edges(hole)))
    q=np.array([[.5,.5],[.5,3],[2.5,.5],[2,2],[6,6],[0,.5],[0,0],[1,1]])
    h=np.full(len(q),.12);requests=(Request((0,0)),Request((0,0),(0,)),Request((1,0),(0,)))
    a,g,_,_,_=prepare(polygon,q,h,requests,precision,device)
    b,_,_,_,_=prepare(polygon,q,h,requests,precision,device,solid='outside')
    a.launch();a.check();b.launch();b.check()
    np.testing.assert_allclose(a.numpy()[:,0],[1,1,0,0,0,.5,.25,.75],atol=budget,rtol=budget)
    from warpSPHBoundaries.fluxbridge._device_polygon import full_moment
    full=np.array([full_moment(r,'w2')*h**r.scale for r in requests]).T
    np.testing.assert_allclose(a.numpy()+b.numpy(),full,atol=budget,rtol=budget)
    assert g.element_count==10 and g.facets.shape[0]==10


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','cubic'])
def test_powered_polygon_gradient_matches_triangle_control(device,precision,budget,kernel):
    p=np.array([[-2.,0.],[2.,0.],[0.,-3.]])[::-1]
    q=np.array([[0.,.2],[0.,-.2],[0.,1.2],[0.,-1.2],[0.,0.]])
    h=np.ones(len(q));requests=tuple(Request((0,0),(j,),profile='kernel_power5') for j in range(2))
    a,_,_,_,_=prepare(edges(p),q,h,requests,precision,device,kernel)
    g=Geometry(wp.array([p],dtype=getattr(wp,precision),device=device),2)
    s,_=search_for(g,q,h);ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=ev.api.vec,device=device)
    r=wp.array(h,dtype=ev.api.real,device=device)
    b=ev.prepare_device(x,r,pair_capacity=len(q))
    a.launch();a.check();b.launch();b.check()
    np.testing.assert_allclose(a.numpy(),b.numpy(),atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','cubic'])
def test_powered_polygon_scalar_independent_oracle(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    p=np.array([[-2.,0.],[2.,0.],[0.,-3.]])[::-1]
    q=np.array([[0.,.2],[0.,-.2],[0.,1.2],[0.,-1.2],[0.,0.]])
    b,_,_,_,_=prepare(edges(p),q,np.ones(len(q)),(Request((0,0),profile='kernel_power5'),),precision,device,kernel)
    b.launch();b.check()
    expected=np.array([scalar_oracle(p,x,48,kernel=kernel) for x in q])
    refined=np.array([scalar_oracle(p,x,72,kernel=kernel) for x in q])
    np.testing.assert_allclose(expected,refined,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(b.numpy()[:,0],refined,atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_cubic_powered_polygon_complete_bundle(device,precision,budget,monkeypatch):
    from warpSPHBoundaries.validation.power5 import fixtures,scalar_oracle
    jets = ((),(0,),(1,),(0,0),(0,1),(1,1),(1,0))
    requests = tuple(Request((0,0),ds,profile='kernel_power5') for ds in jets)
    full = np.zeros(len(jets))
    full[0] = scalar_oracle([[-4.,-4.],[8.,-4.],[-4.,8.]],[0.,0.],96,kernel='cubic')
    for label,vertices,q in fixtures(precision):
        if np.linalg.det(vertices[1:]-vertices[0]) < 0:
            vertices = vertices[::-1]
        reference = np.array([scalar_oracle(vertices,q,96,derivative=ds,kernel='cubic') for ds in jets])
        for solid,expected in (('inside',reference),('outside',full-reference)):
            batch,_,_,_,_ = prepare(edges(vertices),q[None],np.ones(1),requests,precision,device,
                                     'cubic',solid=solid)
            batch.launch()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                batch.values.fill_(wp.nan)
                batch.launch()
            batch.check()
            actual = batch.values.numpy()[0]
            assert batch.work.capacity == batch.pairs.capacity == 0
            assert actual[4] == actual[6]
            np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget,err_msg=label)
            if solid == 'inside' and label.startswith('exterior'):
                np.testing.assert_allclose(actual[0],expected[0],atol=0,rtol=budget,err_msg=label)


def test_unqualified_polygon_powered_bundles_reject_before_preparation():
    from types import SimpleNamespace

    mesh = Geometry.polygon(wp.array(edges([[0,0],[1,0],[0,1]]),dtype=wp.float32,device='cpu'))
    power = Request((0,0),profile='kernel_power5')
    gradient = Request((0,0),(0,),profile='kernel_power5')
    cases = (('w6',[gradient,Request((2,0),(0,))]), ('w6',[gradient,Request((1,0),(0,1))]),
             ('cubic',[power,Request((1,0),(1,1))]))
    for kernel,requests in cases:
        with pytest.raises(NotImplementedError,match=r'polygon W\^5'):
            Evaluator(mesh,requests,kernel=kernel,device='cpu',precision='float32')
    search = SimpleNamespace(periodic_images=True)
    for kernel in ('w2','w4','w6','cubic'):
        with pytest.raises(NotImplementedError,match=r'polygon W\^5'):
            Evaluator(mesh,[power,Request((2,0))],kernel=kernel,device='cpu',precision='float32',search=search)
    with pytest.raises(NotImplementedError,match=r'weighted W\^5'):
        Evaluator(mesh,[Request((2,0),profile='kernel_power5')],kernel='w6',
                  device='cpu',precision='float32')



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('angle', [0.,.418], ids=['axis_aligned','rotated'])
def test_c6_power5_gradient_connected_square(device,precision,budget,angle,monkeypatch):
    from warpSPHBoundaries.validation.power5 import polygon_c6_power5_gradient
    # Match warpSPH's off-centre unit-square fixture and h/dx=3.
    dx = 1/16
    center = np.array([2.5,1.5])
    corners = center + np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    cos, sin = np.cos(angle), np.sin(angle)
    rotate = np.array([[cos,-sin],[sin,cos]])
    domain = edges(corners@rotate.T).astype(precision)
    sites = np.array([center+[.5+(i+.5)*dx,j*dx] for i in range(3) for j in range(1,10)])
    q = (sites@rotate.T).astype(precision)
    h = np.full(len(q),3*dx,dtype=precision)
    requests = tuple(Request((0,0),(axis,),profile='kernel_power5') for axis in (1,0,1))
    def reference(order):
        return np.array([polygon_c6_power5_gradient(domain,p,r,order) for p,r in zip(q,h)],dtype=float)
    contributions = reference(96)
    np.testing.assert_allclose(reference(64),contributions,rtol=1.e-12,atol=1.e-12)
    exact = contributions.sum(axis=1)
    physical_scale = np.sum(abs(contributions),axis=1)
    assert np.max(abs(exact[:,1]))>0 and np.max(abs(exact[:,0]))>0
    for solid,sign in (('inside',1),('outside',-1)):
        batch,_,_,_,_ = prepare(domain,q,h,requests,precision,device,'w6',solid=solid)
        batch.launch()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            batch.values.fill_(wp.nan)
            batch.launch()
        batch.check()
        values = batch.values.numpy()
        np.testing.assert_array_equal(values[:,0],values[:,2])
        assert batch.pairs.capacity==batch.work.capacity==0
        actual = values[:,[1,0]]
        live = physical_scale>0
        assert (abs(actual-sign*exact)[live]/physical_scale[live]).max() <= budget
        np.testing.assert_array_equal(actual[~live],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('angle', [0.,.418], ids=['axis_aligned','rotated'])
def test_c6_power5_scalar_connected_square(device,precision,budget,angle,monkeypatch):
    from warpSPHBoundaries.validation.power5 import rule, scalar_oracle
    center = np.array([2.5,1.5])
    corners = center + np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    dx = 1/16
    cos, sin = np.cos(angle), np.sin(angle)
    rotate = np.array([[cos,-sin],[sin,cos]])
    corners = (corners@rotate.T).astype(precision)
    domain = edges(corners)
    triangles = corners.astype(float)[[[0,1,2],[0,2,3]]]
    sites = np.array([center+[.5+(i+.5)*dx,j*dx] for i in range(3) for j in range(1,10)]
                     + [center,center+[.5-dx,.5-dx],center+[.5,.5],center+[1.,0.]])
    q = (sites@rotate.T).astype(precision)
    h = np.full(len(q),3*dx,dtype=precision)
    next_q = (sites@rotate.T).astype(precision)[::-1].copy()
    next_h = np.full(len(q),2.875*dx,dtype=precision)
    req = Request((0,0),profile='kernel_power5')
    nodes, weights = rule(96)
    shape = np.maximum(1-nodes,0)**40*(1+nodes*(8+nodes*(25+32*nodes)))**5
    pi = np.arccos(np.longdouble(-1))
    full = float(2*pi*(78/(7*pi))**5*(weights@(nodes*shape)))

    def oracle(points,supports,order):
        return np.array([sum(scalar_oracle((triangle-p)/float(r),[0.,0.],order,kernel='w6')
                             for triangle in triangles)*float(r)**req.scale
                         for p,r in zip(points,supports)])

    cases = []
    for points,radii in ((q,h),(next_q,next_h)):
        expected = oracle(points,radii,112)
        np.testing.assert_allclose(expected,oracle(points,radii,80),rtol=2.e-11,atol=1.e-100)
        cases.append((points,radii,expected,full*radii.astype(float)**req.scale))
    for solid in ('inside','outside'):
        batch,_,grid,positions,supports = prepare(domain,q,h,(req,req),precision,device,'w6',solid)
        batch.launch()
        for changed,(points,radii,expected,physical_full) in enumerate(cases):
            if changed:
                positions.assign(wp.array(np.pad(points,((0,0),(0,1))),dtype=positions.dtype,device=device))
                supports.assign(wp.array(radii,dtype=supports.dtype,device=device))
                grid.update(points,radii)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                batch.values.fill_(wp.nan)
                if changed:
                    batch.update_device(positions,supports)
                batch.launch()
            batch.check()
            got = batch.numpy()
            np.testing.assert_array_equal(got[:,0],got[:,1])
            assert batch.pairs.capacity==batch.work.capacity==0
            if solid=='outside':
                expected = physical_full-expected
                assert np.max(abs(got[:,0]-expected)/physical_full) <= budget
            else:
                np.testing.assert_allclose(got[:,0],expected,rtol=budget,atol=0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('angle',[0.,.418],ids=['axis_aligned','rotated'])
def test_c6_power5_hessian_connected_square(device,precision,budget,angle,monkeypatch):
    from warpSPHBoundaries.validation.power5 import polygon_c6_power5_hessian
    center = np.array([2.5,1.5])
    corners = center+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    dx = 1/16
    cos,sin = np.cos(angle),np.sin(angle)
    rotate = np.array([[cos,-sin],[sin,cos]])
    domain = edges((corners@rotate.T).astype(precision))
    sites = np.array([center+[.5+(i+.5)*dx,j*dx] for i in range(3) for j in range(1,10)]
                     + [center,center+[.5-dx,.5-dx],center+[.5,.5],center+[1.,0.]])
    q = (sites@rotate.T).astype(precision)
    h = np.full(len(q),3*dx,dtype=precision)
    selectors = ((1,0),(0,0),(0,1),(1,1))
    requests = tuple(Request((0,0),d,profile='kernel_power5') for d in selectors)
    cases = []
    for points,radii in ((q,h),(q[::-1].copy(),np.full_like(h,2.875*dx))):
        parts = np.array([polygon_c6_power5_hessian(domain,p,r,96) for p,r in zip(points,radii)],dtype=float)
        coarse = np.array([polygon_c6_power5_hessian(domain,p,r,64) for p,r in zip(points,radii)],dtype=float)
        np.testing.assert_allclose(coarse,parts,atol=1.e-10,rtol=3.e-12)
        exact = parts.sum(axis=1)
        scale = np.abs(parts).sum(axis=1)
        assert np.all(np.max(np.abs(exact),axis=0)>0.)
        cases.append((points,radii,exact,scale))
    direction = np.array([.8,-.6])
    work = np.array([direction[0]**2,2*direction[0]*direction[1],direction[1]**2])
    for solid,sign in (('inside',1),('outside',-1)):
        batch,_,grid,positions,supports = prepare(domain,q,h,requests,precision,device,'w6',solid)
        batch.launch()
        for changed,(points,radii,exact,scale) in enumerate(cases):
            if changed:
                positions.assign(wp.array(np.pad(points,((0,0),(0,1))),dtype=positions.dtype,device=device))
                supports.assign(wp.array(radii,dtype=supports.dtype,device=device))
                grid.update(points,radii)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                batch.values.fill_(wp.nan)
                if changed:
                    batch.update_device(positions,supports)
                batch.launch()
            batch.check()
            values = batch.numpy()
            np.testing.assert_array_equal(values[:,0],values[:,2])
            assert batch.pairs.capacity==batch.work.capacity==0
            actual = values[:,[1,0,3]]
            difference = actual-sign*exact
            live = scale>0
            assert np.max(np.abs(difference[live])/scale[live]) <= budget
            assert np.all(np.abs(difference[~live]) <= np.broadcast_to(budget*scale.max(1,keepdims=True),scale.shape)[~live])
            assert np.all(np.abs(difference@work) <= budget*(scale@np.abs(work)))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('angle',[0.,.418],ids=['axis_aligned','rotated'])
@pytest.mark.parametrize('kernel,weighted',[('w6',False),('cubic',False),('w2',True),('w4',True),
                                            ('w6',True),('cubic',True),('w2','hessian'),('w4','hessian'),
                                            ('w6','hessian'),('cubic','hessian')],
                         ids=['w6','cubic','w2-weighted','w4-weighted','w6-weighted','cubic-weighted',
                              'w2-weighted-hessian','w4-weighted-hessian','w6-weighted-hessian',
                              'cubic-weighted-hessian'])
def test_mixed_power5_shift_bundle(device,precision,budget,angle,kernel,weighted,monkeypatch):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    from warpSPHBoundaries.validation.periodic_power5 import unit_profile, whole_support
    z = (0,0)
    gradient = tuple(Request(z,(axis,)) for axis in range(2))
    powered_gradient = tuple(Request(z,(axis,),profile='kernel_power5') for axis in range(2))
    requests = (
        Request(z), *gradient,
        *(Request(alpha,(axis,)) for alpha in ((1,0),(0,1)) for axis in range(2)),
        *(Request(z,(axis,),profile='cone') for axis in range(2)),
        Request(z,(0,0)), Request(z,(1,1)), *powered_gradient, Request(z,profile='support'),
        Request(z,profile='kernel_power5'), Request(z,(1,1),profile='kernel_power5'),
        Request(z,(0,1),profile='kernel_power5'), Request(z,(0,0),profile='kernel_power5'),
        Request(z,(1,0),profile='kernel_power5'), Request((1,0)), Request((0,1)),
    )
    if weighted:
        requests += tuple(Request(alpha,d,profile='kernel_power5')
                          for alpha in ((1,0),(0,1)) for d in ((),(0,),(1,)))
    if weighted=='hessian':
        requests += tuple(Request(alpha,d,profile='kernel_power5')
                          for alpha in ((1,0),(0,1)) for d in ((0,0),(0,1),(1,0),(1,1)))
    center = np.array([2.5,1.5])
    corners = center+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    dx = 1/16
    sites = np.array([[3.03125,1.75],[3.03125,2.0625],[3.09375,2.0625],
                      [3.15625,2.0625],[2.9375,1.9375],[2.5,1.5],[3.,2.]])
    cs,sn = np.cos(angle),np.sin(angle)
    rot = np.array([[cs,-sn],[sn,cs]])
    q = (sites@rot.T).astype(precision)
    vertices = (corners@rot.T).astype(precision)
    domain = edges(vertices)
    h = np.full(len(q),3*dx,dtype=precision)
    def profile(r):
        return unit_profile(kernel,r)

    whole = whole_support(requests,kernel)

    def reference(points,radii,order):
        expected = np.zeros((len(points),len(requests)))
        for i,(p,radius) in enumerate(zip(points,radii)):
            polygon = (vertices.astype(float)-p)/float(radius)
            for profile in ('kernel','cone','support','kernel_power5'):
                for c,r in enumerate(requests):
                    if r.profile==profile:
                        expected[i,c] = scalar_oracle(polygon,[0.,0.],order,kernel=kernel,
                                                      profile=profile,alpha=r.alpha,derivative=r.derivative)
        return expected

    base_cols = tuple(requests.index(r) for r in gradient)
    power_cols = tuple(requests.index(r) for r in powered_gradient)
    exponent = np.array([r.scale for r in requests])
    cases = []
    for points,radii in ((q,h),(q[::-1].copy(),np.full_like(h,2.875*dx))):
        target = reference(points,radii,112)
        np.testing.assert_allclose(reference(points,radii,80),target,atol=2.e-11,rtol=2.e-11)
        assert np.all(np.max(np.abs(target),axis=0)>0)
        cases.append((points,radii,target))
    for solid in ('inside','outside'):
        batch,_,grid,positions,supports = prepare(domain,q,h,requests,precision,device,kernel,solid)
        batch.launch()
        stream = batch.evaluator.prepare_streamed_device(positions,supports,query_capacity=3,pair_capacity=12)
        stream.launch()
        for changed,(points,radii,target) in enumerate(cases):
            if changed:
                positions.assign(wp.array(np.pad(points,((0,0),(0,1))),dtype=positions.dtype,device=device))
                supports.assign(wp.array(radii,dtype=supports.dtype,device=device))
                grid.update(points,radii)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                batch.values.fill_(wp.nan)
                if changed:
                    batch.update_device(positions,supports)
                batch.launch()
                stream.launch()
            batch.check()
            stream.check()
            values = batch.numpy().astype(float)
            assert batch.pairs.capacity==batch.work.capacity==0
            assert all(inner.pairs.capacity==inner.work.capacity==0 for inner in stream.batches)
            np.testing.assert_array_equal(values,stream.values.numpy())
            xy = requests.index(Request(z,(0,1),profile='kernel_power5'))
            yx = requests.index(Request(z,(1,0),profile='kernel_power5'))
            np.testing.assert_array_equal(values[:,xy],values[:,yx])
            if weighted=='hessian':
                for alpha in ((1,0),(0,1)):
                    cross = [i for i,r in enumerate(requests) if r.profile=='kernel_power5'
                             and r.alpha==alpha and len(r.derivative)==2 and sum(r.derivative)==1]
                    np.testing.assert_array_equal(values[:,cross[0]],values[:,cross[1]])
            lengths = radii.astype(float)
            scale = lengths[:,None]**exponent
            expected = target if solid=='inside' else whole-target
            relative = np.abs(values/scale-expected)/(1.+np.abs(expected))
            assert relative.max() <= budget, (np.unravel_index(relative.argmax(),relative.shape),relative.max())
            if weighted=='hessian' and angle:
                corner = len(q)-2 if changed else 1
                linear_hessian = [i for i,r in enumerate(requests) if r.profile=='kernel_power5'
                                  and sum(r.alpha)==1 and len(r.derivative)==2]
                np.testing.assert_allclose((values/scale)[corner,linear_hessian],
                                           expected[corner,linear_hessian],atol=0,rtol=budget)
            # Reproduce the selected kernel form of the existing dimensional shift
            # sum with R=.2. The downstream solver still selects C2.
            ratio = (dx/1.897367)/lengths
            w0 = profile(ratio)/lengths**2
            weight = (.2/(5*w0**4))[:,None]
            wanted = expected*scale
            actual_shift = values[:,base_cols]+weight*values[:,power_cols]
            expected_shift = wanted[:,base_cols]+weight*wanted[:,power_cols]
            difference = lengths[:,None]*(actual_shift-expected_shift)
            physical_scale = 1.+lengths[:,None]*(abs(wanted[:,base_cols])+weight*abs(wanted[:,power_cols]))
            assert np.max(abs(difference)/physical_scale) <= budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_weighted_power5_first_moments(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    vertices = np.array([[2.,1.],[3.,1.],[3.,2.],[2.,2.]])
    points = np.array([[3.03125,1.75],[3.03125,2.0625],[3.09375,2.0625],
                       [3.15625,2.0625],[2.9375,1.9375],[2.5,1.5],[3.,2.]])
    angle = .418
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    vertices = (vertices@rotation.T).astype(precision)
    points = (points@rotation.T).astype(precision)
    h = np.full(len(points),.1875,dtype=precision)
    ax = ((1,0),(0,1),(1,0))
    requests = tuple(Request(a,profile='kernel_power5') for a in ax)
    samples = [(points,h),(points[::-1].copy(),np.full_like(h,.1796875))]
    refs = []
    for queries,lengths in samples:
        def ref(order):
            return np.array([[scalar_oracle((vertices.astype(float)-q)/float(r),[0.,0.],order,
                            kernel=kernel,alpha=a) for a in ax] for q,r in zip(queries,lengths)])
        actual = ref(112)
        np.testing.assert_allclose(ref(80),actual,rtol=3.e-12,atol=1.e-15)
        assert np.all(np.max(np.abs(actual),axis=0)>0)
        refs.append(actual)
    for solid,sign in (('inside',1),('outside',-1)):
        batch,_,grid,positions,support = prepare(edges(vertices),points,h,requests,precision,device,kernel,solid)
        batch.launch()
        for changed,((queries,lengths),reference) in enumerate(zip(samples,refs)):
            if changed:
                positions.assign(wp.array(np.pad(queries,((0,0),(0,1))),dtype=positions.dtype,device=device))
                support.assign(wp.array(lengths,dtype=support.dtype,device=device))
                grid.update(queries,lengths)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if changed:
                    batch.update_device(positions,support)
                batch.values.fill_(wp.nan)
                batch.launch()
            batch.check()
            assert batch.pairs.capacity==batch.work.capacity==0
            values = batch.numpy().astype(float)*lengths.astype(float)[:,None]**7
            np.testing.assert_array_equal(values[:,0],values[:,2])
            expected = sign*reference
            error = np.abs(values-expected)
            assert np.max(error/(1+np.abs(expected))) <= budget
            # Exterior two-wall contacts carry a nonzero signed first moment
            # in both axes even when their scalar support tail is very small.
            j = 3
            np.testing.assert_allclose(values[j],expected[j],rtol=budget,atol=0.0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_weighted_power5_first_gradient_moments(device,precision,budget,monkeypatch,kernel):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    vertices = np.array([[2.,1.],[3.,1.],[3.,2.],[2.,2.]])
    points = np.array([[3.03125,1.75],[3.03125,2.0625],[3.09375,2.0625],
                       [3.15625,2.0625],[2.9375,1.9375],[2.5,1.5],[3.,2.]])
    angle = .418
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    vertices = (vertices@rotation.T).astype(precision)
    points = (points@rotation.T).astype(precision)
    h = np.full(len(points),.1875,dtype=precision)
    ax = ((1,0),(0,1))
    requests = tuple(Request(a,d,profile='kernel_power5') for d in ((),(0,),(1,)) for a in ax)
    scales = np.array([r.scale for r in requests])
    from warpSPHBoundaries.validation.periodic_power5 import whole_support
    full = whole_support(requests,kernel)
    samples = [(points,h),(points[::-1].copy(),np.full_like(h,.1796875))]
    refs = []
    for queries,lengths in samples:
        def ref(order):
            return np.array([[scalar_oracle((vertices.astype(float)-q)/float(r),[0.,0.],order,
                            kernel=kernel,alpha=k.alpha,derivative=k.derivative) for k in requests] for q,r in zip(queries,lengths)])
        actual = ref(112)
        np.testing.assert_allclose(ref(80),actual,rtol=3.e-12,atol=1.e-15)
        assert np.all(np.max(np.abs(actual),axis=0)>0)
        refs.append(actual)
    for solid in ('inside','outside'):
        batch,_,grid,positions,support = prepare(edges(vertices),points,h,requests,precision,device,kernel,solid)
        stream = batch.evaluator.prepare_streamed_device(positions,support,query_capacity=3,pair_capacity=16)
        batch.launch()
        stream.launch()
        for changed,((queries,lengths),reference) in enumerate(zip(samples,refs)):
            if changed:
                positions.assign(wp.array(np.pad(queries,((0,0),(0,1))),dtype=positions.dtype,device=device))
                support.assign(wp.array(lengths,dtype=support.dtype,device=device))
                grid.update(queries,lengths)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if changed:
                    batch.update_device(positions,support)
                batch.values.fill_(wp.nan)
                batch.launch()
                stream.values.fill_(wp.nan)
                stream.launch()
            batch.check()
            stream.check()
            np.testing.assert_array_equal(batch.values.numpy(),stream.values.numpy())
            assert batch.pairs.capacity==batch.work.capacity==0
            assert all(w.pairs.capacity==w.work.capacity==0 for w in stream.batches)
            values = batch.numpy().astype(float)*lengths.astype(float)[:,None]**(-scales)
            np.testing.assert_array_equal(values[:,3],values[:,4])
            expected = reference if solid=='inside' else full-reference
            error = np.abs(values-expected)
            assert np.max(error/(1+np.abs(expected))) <= budget
            if solid=='inside':
                corner = 1 if not changed else len(points)-2
                np.testing.assert_allclose(values[[corner,3],2:],expected[[corner,3],2:],
                                           rtol=budget,atol=0.)
            work = np.array([.64,-.48,-.48,.36])
            work_scale = 1+np.abs(expected[:,2:])@np.abs(work)
            assert np.max(np.abs((values[:,2:]-expected[:,2:])@work)/work_scale)<=budget



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_resident_polygon_updates_and_failure(device,precision,budget,monkeypatch):
    p=edges([[0,0],[2,0],[2,2],[0,2]])
    q=np.array([[.5,.5],[4,4]]);h=np.array([.2,.2]);req=(Request((0,0)),)
    b,g,grid,x,r=prepare(p,q,h,req,precision,device);b.launch();b.check()
    source=wp.array(p,dtype=getattr(wp,precision),device=device)
    pointers=[a.ptr for a in (g.elements,g.facets,b.work,b.pairs,b.values)]
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device))
        owned=Geometry.polygon(source)
        owned.update_device(source)
        search,_=search_for(owned,None,None,grid=grid)
        ev=Evaluator(owned,req,precision=precision,device=device,search=search)
        fresh=ev.prepare_device(x,r,pair_capacity=8);fresh.launch()
    fresh.check();np.testing.assert_allclose(fresh.numpy(),b.numpy(),atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        b.values.fill_(wp.nan);b.update_device(x,r);b.launch()
    np.testing.assert_allclose(b.numpy()[:,0],[1,0],atol=budget,rtol=budget)
    assert pointers==[a.ptr for a in (g.elements,g.facets,b.work,b.pairs,b.values)]
    assert not b.neighbors.build_reverse and b.neighbors.reverse.size==0
    moved=np.array([[4.,4.],[.5,.5]])
    x.assign(wp.array(np.pad(moved,((0,0),(0,1))),dtype=b.evaluator.api.vec,device=device))
    grid.update(moved,h)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        b.update_device(x,r);b.launch()
    b.check();np.testing.assert_allclose(b.numpy()[:,0],[0,1],atol=budget,rtol=budget)
    g.update_device(source);b.launch()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.numpy()).all()
    b.evaluator.device_search.rebuild_device();b.update_device(x,r);b.launch();b.check()
    np.testing.assert_allclose(b.numpy()[:,0],[0,1],atol=budget,rtol=budget)
    bad=p.copy();bad[0,1]=[1,0]
    with pytest.raises(ValueError):Geometry.polygon(wp.array(bad,dtype=source.dtype,device=device)).check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_contact_global_nearest_and_zero_workspace(device,precision,budget,monkeypatch):
    q=np.array([[1,1],[1,-.1],[4,4],[0,1]])
    b,g,_,_,_=prepare(edges([[0,0],[2,0],[2,2],[0,2]]),q,np.full(4,.05),
                     (Request((0,0)),),precision,device,solid='outside')
    d=wp.empty(4,dtype=b.evaluator.api.real,device=device)
    n=wp.empty(4,dtype=b.evaluator.api.vec,device=device);f=wp.empty(4,dtype=int,device=device)
    solid=wp.empty(4,dtype=wp.bool,device=device)
    b.contact_device(d,n,f,solid_support=solid)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        b.contact_device(d,n,f,solid_support=solid)
    b.check()
    np.testing.assert_allclose(d.numpy(),[1,-.1,-np.sqrt(8),0],atol=budget,rtol=budget)
    np.testing.assert_allclose(n.numpy(),[[0,1,0],[0,1,0],[-2**-.5,-2**-.5,0],[1,0,0]],atol=budget,rtol=budget)
    np.testing.assert_array_equal(f.numpy(),[0,0,1,3])
    np.testing.assert_array_equal(solid.numpy(),[False,True,True,True])
    with pytest.raises(ValueError):b.contact_device(b.h,n,f)
    inside,_,_,_,_=prepare(edges([[0,0],[2,0],[2,2],[0,2]]),q,np.full(4,.05),
                     (Request((0,0)),),precision,device,solid='inside')
    inside.contact_device(d,n,f,solid_support=solid)
    np.testing.assert_allclose(d.numpy(),[-1,.1,np.sqrt(8),0],atol=budget,rtol=budget)
    np.testing.assert_array_equal(solid.numpy(),[True,False,False,True])


def rectangle_sector_reference(lo,hi,q,h,angle,half):
    """Independent polar area quadrature of ray/rectangle intersections."""
    from scipy.integrate import quad
    def value(theta):
        d=np.array([np.cos(theta),np.sin(theta)]);first=0.;last=h
        for j in range(2):
            if abs(d[j])<1e-15:
                if not lo[j]<=q[j]<=hi[j]:return 0.
            else:
                a=(lo[j]-q[j])/d[j];b=(hi[j]-q[j])/d[j]
                first=max(first,min(a,b));last=min(last,max(a,b))
        return max(0.,last*last-first*first)/2 if last>first else 0.
    cuts=[angle-half,angle+half]
    for x in (lo[0],hi[0]):
        for y in (lo[1],hi[1]):
            theta=np.arctan2(y-q[1],x-q[0])
            for shift in range(-3,4):
                t=theta+shift*2*np.pi
                if cuts[0]<t<cuts[1]:cuts.append(t)
    # Circle/face crossings are the remaining changes in radial limits.
    for j in range(2):
        for bound in (lo[j],hi[j]):
            v=(bound-q[j])/h
            if abs(v)<1:
                theta=np.arccos(v) if j==0 else np.arcsin(v)
                for t0 in ((theta,-theta) if j==0 else (theta,np.pi-theta)):
                    for shift in range(-3,4):
                        t=t0+shift*2*np.pi
                        if angle-half<t<angle+half:cuts.append(t)
    cuts=sorted(set(cuts))
    return sum(quad(value,a,b,epsabs=1e-13,epsrel=1e-13)[0] for a,b in zip(cuts,cuts[1:]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_sector_independent_area_and_warmed_reuse(device,precision,budget,monkeypatch):
    outer=edges([[0,0],[3,0],[3,3],[0,3]])
    hole=edges([[1,1],[1,2],[2,2],[2,1]])
    p=np.concatenate((outer,hole))
    q=np.array([[.2,.3],[1.5,.8],[1.5,1.5],[0,0],[0,1],[3,3],[4,2],[1,1]])
    h=np.full(8,.9);angles=np.array([-.6,.2,1.5,.4,np.pi,.2,2.6,-.4])
    halves=np.array([.3,1.1,np.pi,.6,1.9,0.,np.pi/2,2.5])
    axis=np.column_stack((np.cos(angles),np.sin(angles),np.zeros(8)))
    b,_,_,_,_=prepare(p,q,h,(Request((0,0),profile='support'),),precision,device)
    axes=wp.array(axis,dtype=b.evaluator.api.vec,device=device)
    half=wp.array(halves,dtype=b.evaluator.api.real,device=device);out=wp.empty_like(half)
    b.sector_area_device(axes,half,out);b.check()
    expected=np.array([rectangle_sector_reference([0,0],[3,3],x,H,a,t)-rectangle_sector_reference([1,1],[2,2],x,H,a,t)
                       for x,H,a,t in zip(q,h,angles,halves)])
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        out.fill_(wp.nan);b.sector_area_device(axes,half,out)
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    c,_,_,_,_=prepare(p,q,h,(Request((0,0),profile='support'),),precision,device,solid='outside')
    c.sector_area_device(axes,half,out);c.check()
    np.testing.assert_allclose(out.numpy()+expected,halves*h*h,atol=budget,rtol=budget)
    half.fill_(-1.);c.sector_area_device(axes,half,out)
    with pytest.raises(ValueError):c.check()
    assert np.isnan(out.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_empty_and_unsupported_contracts(device,precision,budget):
    b,g,grid,_,_=prepare(edges([[0,0],[2,0],[2,2],[0,2]]),np.empty((0,2)),np.empty(0),
                         (Request((0,0)),),precision,device)
    b.launch();b.check();assert b.numpy().shape==(0,1)
    empty=wp.empty(0,dtype=b.evaluator.api.real,device=device)
    vector=wp.empty(0,dtype=b.evaluator.api.vec,device=device);feature=wp.empty(0,dtype=int,device=device)
    b.contact_device(empty,vector,feature);b.sector_area_device(vector,empty,empty)
    with pytest.raises(NotImplementedError):PolynomialField(g,wp.zeros((4,1,1),dtype=g.elements.dtype,device=device),degree=0)
    with pytest.raises(NotImplementedError):ResistanceMaterial(g,None,None)
    with pytest.raises(NotImplementedError):DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
        cell_capacity=128,device=device,periodic=wp.zeros(2,dtype=bool,device=device))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_selected_type_bounded_sector_trigonometry(device,precision,budget):
    from warpSPHBoundaries.fluxbridge._device_polygon import kernels
    api=kernels(precision);trig=api.bounded_trig;real=getattr(wp,precision);v2=wp.types.vector(length=2,dtype=real)
    @wp.kernel(module='unique',enable_backward=False)
    def evaluate(theta:wp.array(dtype=real),out:wp.array(dtype=v2)):
        i=wp.tid();out[i]=trig(theta[i])
    angles=np.linspace(-np.pi,np.pi,1025).astype(precision)
    x=wp.array(angles,dtype=real,device=device);out=wp.empty(len(angles),dtype=v2,device=device)
    wp.launch(evaluate,len(angles),inputs=[x,out],device=device)
    expected=np.column_stack((np.sin(angles.astype(float)),np.cos(angles.astype(float))))
    assert np.max(abs(out.numpy()-expected))<=(3e-7 if precision=='float32' else 1e-15)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('solid,sign', [('inside', 1), ('outside', -1)])
def test_sloping_face_contact_normal(device, precision, budget, solid, sign):
    # Binary-exact points on an inclined tank wall and on either side of it.
    # The nearest point's segment parameter 21/22 rounds in both precisions.
    a = np.array([.125, -.125])
    b = np.array([2.875, 1.25])
    across = np.array([-.5, 1.])
    q = np.array([[2.75, 1.1875 + offset] for offset in (0., 1/1024, -1/1024)])
    batch, *_ = prepare(edges([a, b, b + across, a + across]), q, np.full(3, .1),
                        (Request((0, 0)),), precision, device, solid=solid)
    api = batch.evaluator.api
    distance = wp.empty(3, dtype=api.real, device=device)
    normal = wp.empty(3, dtype=api.vec, device=device)
    feature = wp.empty(3, dtype=int, device=device)
    batch.contact_device(distance, normal, feature)
    batch.check()
    expected_normal = sign * np.array([1., -2., 0.]) / np.sqrt(5.)
    np.testing.assert_allclose(normal.numpy(), np.tile(expected_normal, (3, 1)), atol=budget, rtol=0)
    np.testing.assert_array_equal(feature.numpy(), 0)
    actual = distance.numpy()
    assert actual[0] == 0.
    np.testing.assert_allclose(actual, [0., expected_normal[1]/1024, -expected_normal[1]/1024],
                               atol=budget, rtol=0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_weighted_power5_xy_moment(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    vertices = np.array([[2.,1.],[3.,1.],[3.,2.],[2.,2.]])
    points = np.array([[3.03125,1.75],[3.03125,2.0625],[3.09375,2.0625],
                       [3.15625,2.0625],[2.9375,1.9375],[2.5,1.5],[3.,2.]])
    angle = .418
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    vertices = (vertices@rotation.T).astype(precision)
    points = (points@rotation.T).astype(precision)
    h = np.full(len(points),.1875,dtype=precision)
    ax = ((1,1),(1,1),(1,1))
    requests = tuple(Request(a,profile='kernel_power5') for a in ax)
    samples = [(points,h),(points[::-1].copy(),np.full_like(h,.1796875))]
    refs = []
    for queries,lengths in samples:
        def ref(order):
            return np.array([[scalar_oracle((vertices.astype(float)-q)/float(r),[0.,0.],order,
                            kernel=kernel,alpha=a) for a in ax] for q,r in zip(queries,lengths)])
        actual = ref(112)
        np.testing.assert_allclose(ref(80),actual,rtol=3.e-12,atol=1.e-15)
        assert np.all(np.max(np.abs(actual),axis=0)>0)
        refs.append(actual)
    for solid,sign in (('inside',1),('outside',-1)):
        batch,_,grid,positions,support = prepare(edges(vertices),points,h,requests,precision,device,kernel,solid)
        stream = batch.evaluator.prepare_streamed_device(positions,support,query_capacity=3,pair_capacity=16)
        batch.launch()
        stream.launch()
        for changed,((queries,lengths),reference) in enumerate(zip(samples,refs)):
            if changed:
                positions.assign(wp.array(np.pad(queries,((0,0),(0,1))),dtype=positions.dtype,device=device))
                support.assign(wp.array(lengths,dtype=support.dtype,device=device))
                grid.update(queries,lengths)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if changed:
                    batch.update_device(positions,support)
                batch.values.fill_(wp.nan)
                batch.launch()
                stream.launch()
            batch.check()
            stream.check()
            np.testing.assert_array_equal(batch.values.numpy(),stream.values.numpy())
            assert all(inner.pairs.capacity==inner.work.capacity==0 for inner in stream.batches)
            assert batch.pairs.capacity==batch.work.capacity==0
            values = batch.numpy().astype(float)*lengths.astype(float)[:,None]**6
            np.testing.assert_array_equal(values[:,0],values[:,2])
            expected = sign*reference
            error = np.abs(values-expected)
            assert np.max(error/(1+np.abs(expected))) <= budget
            # Exterior two-wall contacts carry a nonzero signed first moment
            # in both axes even when their scalar support tail is very small.
            j = 3
            np.testing.assert_allclose(values[j],expected[j],rtol=budget,atol=0.0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,precision,budget',[
    (kernel,precision,budget) for kernel in ('w2','w4','w6','cubic')
    for precision,budget in TYPES
])
def test_weighted_power5_first_hessian_moments(device,precision,budget,monkeypatch,kernel):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    vertices = np.array([[2.,1.],[3.,1.],[3.,2.],[2.,2.]])
    points = np.array([[3.03125,1.75],[3.03125,2.0625],[3.09375,2.0625],
                       [3.15625,2.0625],[2.9375,1.9375],[2.5,1.5],[3.,2.]])
    angle = .418
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    vertices = (vertices@rotation.T).astype(precision)
    points = (points@rotation.T).astype(precision)
    h = np.full(len(points),.1875,dtype=precision)
    ax = ((1,0),(0,1))
    requests = tuple(Request(a,d,profile='kernel_power5') for d in ((0,0),(0,1),(1,1),(1,0)) for a in ax)
    scales = np.array([r.scale for r in requests])
    from warpSPHBoundaries.validation.periodic_power5 import whole_support
    full = whole_support(requests,kernel)
    samples = [(points,h),(points[::-1].copy(),np.full_like(h,.1796875))]
    refs = []
    for queries,lengths in samples:
        def ref(order):
            return np.array([[scalar_oracle((vertices.astype(float)-q)/float(r),[0.,0.],order,
                            kernel=kernel,alpha=k.alpha,derivative=k.derivative) for k in requests] for q,r in zip(queries,lengths)])
        actual = ref(112)
        np.testing.assert_allclose(ref(80),actual,rtol=3.e-12,atol=1.e-15)
        assert np.all(np.max(np.abs(actual),axis=0)>0)
        refs.append(actual)
    for solid in ('inside','outside'):
        batch,_,grid,positions,support = prepare(edges(vertices),points,h,requests,precision,device,kernel,solid)
        stream = batch.evaluator.prepare_streamed_device(positions,support,query_capacity=3,pair_capacity=16)
        batch.launch()
        stream.launch()
        for changed,((queries,lengths),reference) in enumerate(zip(samples,refs)):
            if changed:
                positions.assign(wp.array(np.pad(queries,((0,0),(0,1))),dtype=positions.dtype,device=device))
                support.assign(wp.array(lengths,dtype=support.dtype,device=device))
                grid.update(queries,lengths)
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if changed:
                    batch.update_device(positions,support)
                batch.values.fill_(wp.nan)
                batch.launch()
                stream.values.fill_(wp.nan)
                stream.launch()
            batch.check()
            stream.check()
            np.testing.assert_array_equal(batch.values.numpy(),stream.values.numpy())
            assert batch.pairs.capacity==batch.work.capacity==0
            assert all(w.pairs.capacity==w.work.capacity==0 for w in stream.batches)
            values = batch.numpy().astype(float)*lengths.astype(float)[:,None]**(-scales)
            np.testing.assert_array_equal(values[:,2:4],values[:,6:8])
            expected = reference if solid=='inside' else full-reference
            error = np.abs(values-expected)
            assert np.max(error/(1+np.abs(expected))) <= budget
            if solid=='inside':
                corner = 1 if not changed else len(points)-2
                np.testing.assert_allclose(values[[corner,3],0:6],expected[[corner,3],0:6],
                                           rtol=budget,atol=0.)
            work = np.array([.64,0.,-.96,0.,.36,0.])
            work_scale = 1+np.abs(expected[:,:6])@np.abs(work)
            assert np.max(np.abs((values[:,:6]-expected[:,:6])@work)/work_scale)<=budget


