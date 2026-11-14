"""Hard triangle gates: independent controls, no expected-failure acceptance."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import mpmath as mp
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import (
    Geometry, Request, Evaluator, baseline, monomials, PolynomialField,
    FieldEvaluator, ResistanceMaterial, AffineResistanceMaterial,
)

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
PRECISIONS=[('float32',1e-5),('float64',1e-10)]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_all_frozen_triangle_channels(device,precision,budget,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    for case in cases:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        requests=tuple(Request(**r) for r in case['requests'])
        geo=Geometry([case['vertices']],2)
        expected=np.array(case['values'],float)
        for compact in (False,True):
            batch=Evaluator(geo,requests,kernel=kernel,precision=precision,device=device,compact=compact).prepare([case['query']],case['h'],exhaustive=True)
            batch.work.fill_(float('nan'));batch.pairs.fill_(float('nan'));batch.launch()
            actual=batch.numpy()[0]
            error=abs(actual-expected)/(1+abs(expected))
            assert np.isfinite(error).all() and error.max()<=budget,(kernel,precision,case['query'],np.argmax(error),error.max())


@lru_cache(None)
def flat_profile_reference(height,dps):
    with mp.workdps(dps):
        d=mp.mpf(str(height));L=mp.sqrt(1-d*d)
        cover=-3/mp.pi*(L-d*d*mp.asinh(L/d)) if d else -3/mp.pi
        area=mp.acos(d)-d*L
        return np.array([float(cover),float(area)])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_cover_and_support_against_independent_high_precision(device,precision,budget,kernel):
    heights=[0.,.01,.05,.124,.125,.2,.5,.8,.99]
    requests=[Request((0,0),(1,),profile='cone'),Request((0,0),profile='support')]
    geo=Geometry([[[-5,0],[5,0],[0,-5]]],2)
    owner=Evaluator(geo,requests,kernel=kernel,precision=precision,device=device)
    for d in heights:
        expected=flat_profile_reference(d,70)
        np.testing.assert_allclose(expected,flat_profile_reference(d,90),atol=1e-13,rtol=1e-13)
        actual=owner.evaluate([[0,d]],1)[0]
        assert max(abs(actual-expected)/(1+abs(expected)))<=budget,(kernel,precision,d,actual,expected)
        scaled=Evaluator(Geometry([geo.elements[0]*.7],2),requests,kernel=kernel,precision=precision,device=device).evaluate([[0,d*.7]],.7)[0]
        np.testing.assert_allclose(scaled*np.array([.7**(-r.scale) for r in requests]),actual,atol=budget,rtol=budget)


def polynomial_values(field,points):
    local=points-field.origins[0]
    return sum(np.prod(local**a,axis=1).reshape((-1,)+(1,)*len(field.shape))*c
               for a,c in field.coefficients[0].items())


def material_oracle(material,query,u,L,mass,kernel,order):
    """Independent Duffy area rule; never imported by production code."""
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    nodes,weights=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    wa,wb=np.meshgrid(weights/2,weights/2,indexing='ij')
    v=material.geometry.elements[0]
    points=(v[0]+a[...,None]*(v[1]-v[0])+(1-a[...,None])*b[...,None]*(v[2]-v[0])).reshape(-1,2)
    jac=abs(np.linalg.det((v[1:]-v[0]).T))*(1-a)
    r=points-query;radius=np.linalg.norm(r,axis=1);shape=KERNELS[kernel]
    t=np.maximum(1-radius,0)
    W=float(shape.c2_pi)/np.pi*t**shape.n*sum(float(c)*radius**p for p,c in shape.poly)
    w=(wa*wb*jac).reshape(-1)*W
    D=polynomial_values(material.resistance,points)
    us=polynomial_values(material.skeleton,points)
    N=polynomial_values(material.test,points)
    relative=u+r@L.T-us
    force=np.einsum('nij,nj->ni',D,relative)
    return (-mass*np.einsum('n,ni->i',w,force),
            -mass*np.einsum('n,ni,nj->ij',w,force,r),
            mass*np.einsum('n,na,ni->ai',w,N,force),
            mass*np.einsum('n,ni,ni->',w,relative,force))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('affine',[False,True])
def test_real_p3_material_accuracy_work_and_torque(device,precision,budget,affine):
    rng=np.random.default_rng(22)
    geo=Geometry([[[0,0],[2,0],[0,2]]],2)
    f=rng.normal(size=(1,10,2,2));D=f@f.swapaxes(-1,-2)+np.eye(2)*.2
    controls=rng.normal(size=(1,10,2))
    model=AffineResistanceMaterial if affine else ResistanceMaterial
    material=model(geo,D,controls,resistance_degree=3,velocity_degree=3)
    u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2)) if affine else np.zeros((1,2,2))
    query=np.array([.2,.2]);mass=.7
    for kernel in ['w2','w4','w6']:
        expected=material_oracle(material,query,u[0],L[0],mass,kernel,360)
        refined=material_oracle(material,query,u[0],L[0],mass,kernel,512)
        for a,b in zip(expected,refined):np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)
        prepared=material.prepare([query],1,kernel=kernel,precision=precision,device=device)
        result=prepared.apply(u,[mass],L) if affine else prepared.apply(u,[mass])
        observed=[result.fluid_force[0],result.gradient_load[0] if affine else expected[1],result.reaction[0],result.dissipation]
        for a,b in zip(observed,expected):
            assert np.max(abs(a-b)/(1+abs(b)))<=budget,(kernel,precision,affine,a,b)
        force=result.fluid_force.sum(axis=0)+result.reaction.sum(axis=(0,1))
        np.testing.assert_allclose(force,0,atol=budget)
        work=np.sum(result.fluid_force*u)+np.sum(result.reaction*controls)
        if affine:work+=np.sum(result.gradient_load*L)
        np.testing.assert_allclose(work,-result.dissipation,atol=budget,rtol=budget)
        assert result.dissipation>=0
        if affine:
            from warpSPHBoundaries.mesh3d.fem import expansion
            padded=np.pad(geo.elements[0],((0,0),(0,1))).tolist()
            nodes,_=expansion(padded,padded[0],3)
            nodes=np.array([[float(t) for t in n[:2]] for n in nodes])
            np.testing.assert_allclose(result.torque_defect(query[None],nodes[None]),0,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_changed_inputs_shared_weights_and_allocation_free_actions(device,precision,budget,monkeypatch):
    geo=Geometry([[[0,0],[2,0],[0,2]],[[2,0],[2,2],[0,2]]],2)
    field=PolynomialField(geo,[{(0,0):[1.,2.],(3,0):[.5,1.]},{(0,0):[-2.,4.],(0,3):[2.,-.5]}])
    owner=FieldEvaluator(field,precision=precision,device=device)
    q=np.array([[.2,.3],[.4,.1]])
    b=owner.prepare(q,1,exhaustive=True);b.launch()
    api=b.evaluator.api
    shifted=q+[[.1,-.1],[-.2,.1]]
    h=np.array([.8,.9])
    x=wp.array(np.pad(shifted,((0,0),(0,1)))-b.evaluator.coordinate_origin,dtype=api.vec,device=device)
    supports=wp.array(h,dtype=api.real,device=device)
    loads=wp.array([[.4,.2],[-.3,.9]],dtype=api.real,device=device)
    volumes=wp.array([.7,.5],dtype=api.real,device=device)
    out=wp.empty_like(owner.coefficients)
    b.update_device(x,supports);b.launch();b.transpose_device(loads,volumes,out)
    expected=owner.evaluate(shifted,h,exhaustive=True)
    np.testing.assert_allclose(b.numpy(),expected,atol=budget,rtol=budget)
    np.testing.assert_allclose(np.sum(b.numpy()*loads.numpy()*volumes.numpy()[:,None]),np.sum(out.numpy()*owner.coefficients.numpy()),atol=budget,rtol=budget)
    addresses=[a.ptr for a in (b.work,b.moments,b.field_weights,b.pairs,b.values)]
    def reject(*args,**kwargs):raise AssertionError('allocation/readback/synchronization in warmed action')
    with monkeypatch.context() as patch:
        patch.setattr(wp.get_device(device).get_allocator(),'allocate',reject)
        patch.setattr(wp.array,'numpy',reject)
        patch.setattr(wp,'synchronize_device',reject)
        b.update_device(x,supports);b.launch();b.transpose_device(loads,volumes,out)
    assert addresses==[a.ptr for a in (b.work,b.moments,b.field_weights,b.pairs,b.values)]
    coeff=wp.array(owner.coefficients.numpy()*2,dtype=api.real,device=device)
    owner.update_coefficients_device(coeff);b.launch()
    np.testing.assert_allclose(b.numpy(),expected*2,atol=budget,rtol=budget)
    x.fill_(api.vec(9.,9.,0.));b.update_device(x,supports)
    b.work.fill_(float('nan'));b.field_weights.fill_(float('nan'));b.launch()
    np.testing.assert_allclose(b.numpy(),0,atol=budget)
    supports.fill_(-1);b.update_device(x,supports);b.launch()
    with pytest.raises(ValueError,match='invalid device'):b.check()
    assert np.isnan(b.numpy()).all()


@pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA execution unavailable')
def test_changed_input_cuda_graph():
    device='cuda:0';geo=Geometry([[[0,0],[2,0],[0,2]]],2)
    material=AffineResistanceMaterial(geo,[[np.eye(2)]],np.zeros((1,3,2)))
    b=material.prepare([[.2,.2]],1,precision='float32',device=device,exhaustive=True)
    api=b.batch.evaluator.api
    x=wp.array([[.2,.2,0]],dtype=api.vec,device=device);h=wp.array([1.],dtype=api.real,device=device)
    u=wp.array([[1.,2.]],dtype=api.real,device=device);mass=wp.array([.7],dtype=api.real,device=device)
    L=wp.array([[[.1,.2],[.3,.4]]],dtype=api.real,device=device)
    b.update_device(x,h);b.apply_device(u,mass,L)
    with wp.ScopedCapture(device=device) as capture:
        b.update_device(x,h);b.apply_device(u,mass,L)
    x.fill_(api.vec(.3,.1,0));h.fill_(.8)
    wp.capture_launch(capture.graph)
    expected=material.prepare([[.3,.1]],.8,precision='float32',device=device).apply([[1.,2.]],[.7],[[[.1,.2],[.3,.4]]])
    np.testing.assert_allclose(b.force.numpy(),expected.fluid_force,atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(b.gradient_load.numpy(),expected.gradient_load,atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_device_preparation_capacity_and_input_guards(device,precision,budget,monkeypatch):
    geo=Geometry([[[0,0],[2,0],[0,2]]],2)
    evaluator=Evaluator(geo,baseline(2),precision=precision,device=device)
    api=evaluator.api
    x=wp.array([[.2,.2,0],[3,3,0]],dtype=api.vec,device=device)
    h=wp.array([1.,.8],dtype=api.real,device=device)
    with pytest.raises(OverflowError,match='need 2 pairs'):
        evaluator.prepare_device(x,h,pair_capacity=1)
    def reject(*a,**kw):raise AssertionError('input readback in device preparation')
    with monkeypatch.context() as patch:
        patch.setattr(wp.array,'numpy',reject)
        b=evaluator.prepare_device(x,h,pair_capacity=2);b.launch()
    expected=evaluator.evaluate([[.2,.2],[3,3]],[1.,.8],exhaustive=True)
    np.testing.assert_allclose(b.numpy(),expected,atol=budget,rtol=budget)
    material=AffineResistanceMaterial(geo,[[np.eye(2)]],np.zeros((1,3,2))).compile(precision=precision,device=device)
    mb=material.prepare_device(x,h,pair_capacity=2)
    got=mb.apply([[1.,2.],[1.,2.]],[.7,.5],np.zeros((2,2,2)))
    want=material.prepare([[.2,.2],[3,3]],[1.,.8]).apply([[1.,2.],[1.,2.]],[.7,.5],np.zeros((2,2,2)))
    np.testing.assert_allclose(got.fluid_force,want.fluid_force,atol=budget,rtol=budget)
    x.fill_(api.vec(.2,.2,1.));b.update_device(x,h);b.launch()
    with pytest.raises(ValueError,match='invalid device'):b.check()
    assert np.isnan(b.numpy()).all()


def test_profile_and_lifetime_cells_fail_explicitly():
    g=Geometry([[[0,0],[2,0],[0,2]]],2)
    with pytest.raises(ValueError,match='distributional'):
        Evaluator(g,[Request((0,0),(0,),profile='support')])
    with pytest.raises(NotImplementedError,match='withdrawn'):
        Evaluator(Geometry([np.vstack([np.zeros(3),np.eye(3)])],3),[Request((0,0,0),(0,),profile='kernel_power5')])
    with pytest.raises(ValueError,match='support scaling'):
        Evaluator(g,[Request((9,0))],precision='float32').prepare([[.2,.2]],1e6)


def powered_profile_oracle(vertices,query,requests,kernel,order):
    """Separate area quadrature of factored W^5 and its chain-rule jets.

    This deliberately does not expand W^5 or reuse the production profile or
    boundary primitives. Smooth sub-knot cases allow independent refinement.
    """
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    nodes,weights=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    wa,wb=np.meshgrid(weights/2,weights/2,indexing='ij')
    v=np.asarray(vertices)
    y=v[0]+a[...,None]*(v[1]-v[0])+(1-a[...,None])*b[...,None]*(v[2]-v[0])-query
    r=np.linalg.norm(y,axis=-1);shape=KERNELS[kernel]
    if shape.kind=='cubic':
        inner=np.maximum(.5-r,0)
        W=(1-r)**3-4*inner**3
        Wr=-3*(1-r)**2+12*inner**2
        Wrr=6*(1-r)-24*inner
    else:
        polynomial=np.polynomial.Polynomial([float(dict(shape.poly).get(i,0))
                                             for i in range(max(p for p,c in shape.poly)+1)])
        p=polynomial(r);pr=polynomial.deriv()(r);prr=polynomial.deriv(2)(r);n=shape.n
        W=(1-r)**n*p
        Wr=-n*(1-r)**(n-1)*p+(1-r)**n*pr
        Wrr=n*(n-1)*(1-r)**(n-2)*p-2*n*(1-r)**(n-1)*pr+(1-r)**n*prr
    norm=float(shape.c2_pi)/np.pi
    W=np.where(r<1,W*norm,0);Wr=np.where(r<1,Wr*norm,0);Wrr=np.where(r<1,Wrr*norm,0)
    P=W**5;Pr=5*W**4*Wr;Prr=20*W**3*Wr**2+5*W**4*Wrr
    jac=abs(np.linalg.det((v[1:]-v[0]).T))*(1-a)
    result=[]
    for request in requests:
        value=P
        if request.derivative:
            i=request.derivative[0]
            value=-Pr*y[...,i]/r
            if len(request.derivative)==2:
                j=request.derivative[1]
                value=(Prr-Pr/r)*y[...,i]*y[...,j]/r**2+(Pr/r if i==j else 0)
        result.append(np.sum(wa*wb*jac*np.prod(y**request.alpha,axis=-1)*value))
    return np.asarray(result)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_powered_profile_withdrawal_before_compilation_or_device_allocation(device,kernel,precision,monkeypatch):
    requests=[Request(alpha,derivative,profile='kernel_power5')
              for alpha in [(0,0),(1,0),(2,1)]
              for derivative in [(),(0,),(1,),(0,0),(0,1),(1,1)]]
    requests.append(Request((9,0),profile='kernel_power5'))
    geometry=Geometry([[[.12,.10],[.30,.10],[.12,.28]]],2)
    import warpSPHBoundaries.fluxbridge.evaluate as implementation
    def forbidden(*args,**kwargs):
        raise AssertionError('withdrawn W^5 request reached compilation/device setup')
    monkeypatch.setattr(implementation,'AnalyticPlan',forbidden)
    monkeypatch.setattr(wp,'get_device',forbidden)
    # Each request must reject independently, including a mixed ordinary bundle.
    for request in requests:
        with pytest.raises(NotImplementedError,match='runtime withdrawn'):
            Evaluator(geometry,[Request((0,0)),request],kernel=kernel,precision=precision,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_full_support_triangle_exact_moments_and_periodic_material_work(device,precision,budget):
    from warpSPHBoundaries.edge.kernels import disk_moment,KERNELS
    requests=[Request(a,ds) for a in monomials(2,9) for ds in [(),(0,),(1,),(0,0),(0,1),(1,1)]]
    geometry=Geometry([[[-10,-10],[20,-10],[-10,20]]],2)
    for kernel in ['w2','w4','w6','cubic']:
        reference=[]
        for r in requests:
            a=list(r.alpha);factor=1
            for j in r.derivative:factor*=a[j];a[j]-=1
            reference.append(float(factor*disk_moment(KERNELS[kernel],a)) if factor else 0.)
        value=Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device).evaluate([[0,0]],1)[0]
        assert max(abs(value-reference)/(1+abs(np.array(reference))))<=budget
    cell=Geometry([[[0,0],[1,0],[0,1]],[[1,0],[1,1],[0,1]]],2)
    controls=np.array([[[.1,.3],[.2,.4],[.3,.2]],[[.7,.2],[.4,.8],[.5,.3]]])
    model=ResistanceMaterial(cell,[[np.diag([2.,3.])],[np.diag([4.,2.])]],controls)
    q=np.array([[.1,.2],[3.1,-4.8]])
    owner=Evaluator(cell,baseline(2),precision=precision,device=device)
    values=owner.evaluate(q,1.5,periods=(1,1))
    np.testing.assert_allclose(values[:,0],1,atol=budget,rtol=budget)
    np.testing.assert_allclose(values[0],values[1],atol=budget,rtol=budget)
    u=np.array([[.7,.3],[.2,.1]])
    result=model.prepare(q,1.5,precision=precision,device=device,periods=(1,1)).apply(u,[.7,.4])
    np.testing.assert_allclose(result.fluid_force.sum(0)+result.reaction.sum((0,1)),0,atol=budget)
    np.testing.assert_allclose(np.sum(result.fluid_force*u)+np.sum(result.reaction*controls),-result.dissipation,atol=budget,rtol=budget)
    # Periodic image torques are intentionally not subjected to a nonperiodic
    # identity using only the unshifted base-element nodal positions.


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_small_element_p3_uses_regular_interior_flux(device,precision,budget):
    rng=np.random.default_rng(22)
    f=rng.normal(size=(1,10,2,2));D=f@f.swapaxes(-1,-2)+np.eye(2)*.2
    controls=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    g=Geometry([[[0,0],[.03,0],[0,.03]]],2)
    model=AffineResistanceMaterial(g,D,controls,resistance_degree=3,velocity_degree=3)
    q=g.elements[0].mean(0)
    reference=material_oracle(model,q,u[0],L[0],.7,'w2',360)
    result=model.prepare([q],1,precision=precision,device=device).apply(u,[.7],L)
    for a,b in zip([result.fluid_force[0],result.gradient_load[0],result.reaction[0],result.dissipation],reference):
        assert np.max(abs(a-b)/(1+abs(b)))<=budget
