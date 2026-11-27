"""Hard triangle gates through typed preparation; independent oracles only here."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import mpmath as mp
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import (
    Geometry,Request,Evaluator,baseline,monomials,PolynomialField,FieldEvaluator,
    ResistanceMaterial,AffineResistanceMaterial,
)
from test_resident_search import DEVICES,TYPES as PRECISIONS,search_for,block
from test_device_materials import basis_values,lattice


def geometry(vertices,precision,device):
    return Geometry(wp.array(vertices,dtype=getattr(wp,precision),device=device),2)


def inputs(g,q,h):
    q=np.asarray(q,dtype=g.precision).reshape(-1,2);h=np.broadcast_to(np.asarray(h,dtype=g.precision),len(q)).copy()
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    from warpSPHBoundaries.fluxbridge import DeviceSearch
    grid=ParticleHashFixture(q,h,precision=g.precision,device=g.device)
    s=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                   cell_capacity=max(1,g.element_count*4096),device=g.device)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=wp.vec3 if g.precision=='float32' else wp.vec3d,device=g.device)
    return s,x,wp.array(h,dtype=g.elements.dtype,device=g.device),grid


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_all_frozen_triangle_channels(device,precision,budget,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    for case in cases:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        requests=tuple(Request(**r) for r in case['requests']);g=geometry([case['vertices']],precision,device)
        s,q,h,_=inputs(g,[case['query']],case['h']);expected=np.array(case['values'],float)
        for compact in (False,True):
            b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,compact=compact,search=s).prepare_device(q,h,pair_capacity=1)
            b.work.fill_(wp.nan);b.pairs.fill_(wp.nan);b.launch();b.check()
            error=abs(b.numpy()[0]-expected)/(1+abs(expected))
            assert np.isfinite(error).all() and error.max()<=budget,(kernel,precision,case['query'],np.argmax(error),error.max())


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_corner_cap_weighted_moments(device,precision,budget,kernel):
    # A particle at distance .8h above a right-angle solid corner. The overlap
    # is half a circular cap: c²>.5 on its horizontal edge, and odd tangential
    # moments are nonzero. This exercises the conditioned coordinate choices.
    # Integrate the physical kernel independently, without endpoint profiles.
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    alphas=monomials(2,9)
    def reference(order):
        nodes,weights=np.polynomial.legendre.leggauss(order)
        u=(nodes+1)/2;w=weights/2
        y=-1+.2*u*u
        extent=np.sqrt(1-y*y)
        x=extent[:,None]*u[None,:]
        radius=np.sqrt(x*x+y[:,None]**2)
        shape=KERNELS[kernel];t=1-radius
        W=float(shape.c2_pi)/np.pi*(t**3 if shape.kind=='cubic' else
            t**shape.n*sum(float(c)*radius**p for p,c in shape.poly))
        measure=(.4*u*extent*w)[:,None]*w[None,:]*W
        return np.array([np.sum(measure*x**a*y[:,None]**b) for a,b in alphas])
    expected=reference(96)
    np.testing.assert_allclose(expected,reference(64),rtol=1e-12,atol=1e-14)
    g=geometry([[[0.,0.],[0.,-2.],[2.,0.]]],precision,device)
    s,q,h,_=inputs(g,[[0.,.8]],1.)
    b=Evaluator(g,[Request(a) for a in alphas],kernel=kernel,precision=precision,
                device=device,search=s).prepare_device(q,h,pair_capacity=3)
    actual=b.launch().numpy()[0];b.check()
    assert max(abs(actual-expected)/(1+abs(expected)))<=budget


@lru_cache(None)
def flat_profile_reference(height,dps):
    with mp.workdps(dps):
        d=mp.mpf(str(height));L=mp.sqrt(1-d*d)
        cover=-3/mp.pi*(L-d*d*mp.asinh(L/d)) if d else -3/mp.pi
        return np.array([float(cover),float(mp.acos(d)-d*L)])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_cover_and_support_against_independent_high_precision(device,precision,budget,kernel):
    heights=[0.,.01,.05,.124,.125,.2,.5,.8,.99]
    requests=[Request((0,0),(1,),profile='cone'),Request((0,0),profile='support')]
    for d in heights:
        expected=flat_profile_reference(d,70)
        np.testing.assert_allclose(expected,flat_profile_reference(d,90),atol=1e-13,rtol=1e-13)
        observed=[]
        for scale in (1.,.7):
            g=geometry(np.array([[[-5.,0.],[5.,0.],[0.,-5.]]])*scale,precision,device)
            s,q,h,_=inputs(g,[[0,d*scale]],scale)
            b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
            actual=b.launch().numpy()[0];b.check();observed.append(actual)
            assert max(abs(actual*np.array([scale**(-r.scale) for r in requests])-expected)/(1+abs(expected)))<=budget
        np.testing.assert_allclose(observed[1]*np.array([.7**(-r.scale) for r in requests]),observed[0],atol=budget,rtol=budget)


@lru_cache(None)
def material_area_nodes(order):
    """Independent oracle nodes, reused across physical inputs."""
    nodes,weights=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij');wa,wb=np.meshgrid(weights/2,weights/2,indexing='ij')
    bary=np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1).reshape(-1,3)
    return bary,(wa*wb*(1-a)).ravel()


@lru_cache(None)
def material_area_basis(order,degree,kind):
    return basis_values(material_area_nodes(order)[0],degree,kind)


def material_oracle(v,D,controls,query,u,L,mass,kernel,order,rd=3,vd=3):
    """Direct barycentric Bernstein/Lagrange values; no runtime products reused."""
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    bary,area_weights=material_area_nodes(order)
    x=bary@v;r=x-query;radius=np.linalg.norm(r,axis=1);shape=KERNELS[kernel];t=np.maximum(1-radius,0)
    W=(float(shape.c2_pi)/np.pi*(t**3-4*np.maximum(.5-radius,0)**3) if shape.kind=='cubic' else
       float(shape.c2_pi)/np.pi*t**shape.n*sum(float(c)*radius**p for p,c in shape.poly))
    w=area_weights*abs(np.linalg.det((v[1:]-v[0]).T))*W
    N=material_area_basis(order,vd,'lagrange');Dp=np.einsum('nb,bij->nij',material_area_basis(order,rd,'bernstein'),D)
    relative=u+r@L.T-N@controls;force=np.einsum('nij,nj->ni',Dp,relative)
    return (-mass*np.einsum('n,ni->i',w,force),-mass*np.einsum('n,ni,nj->ij',w,force,r),
            mass*np.einsum('n,na,ni->ai',w,N,force),mass*np.einsum('n,ni,ni->',w,relative,force))


def material_data(precision,device,small=False):
    rng=np.random.default_rng(22);f=rng.normal(size=(1,10,2,2));D=f@f.swapaxes(-1,-2)+np.eye(2)*.2
    c=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    v=np.array([[[0.,0.],[.03 if small else 2.,0.],[0.,.03 if small else 2.]]],dtype=precision)
    D=D.astype(precision);c=c.astype(precision);u=u.astype(precision);L=L.astype(precision)
    return v,D,c,u,L


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('affine',[False,True])
def test_real_p3_material_accuracy_work_and_torque(device,precision,budget,affine):
    v,D,c,u,L=material_data(precision,device);real=getattr(wp,precision)
    if not affine:L.fill(0.)
    g=geometry(v,precision,device);model=AffineResistanceMaterial if affine else ResistanceMaterial
    m=model(g,wp.array(D,dtype=real,device=device),wp.array(c,dtype=real,device=device),resistance_degree=3,velocity_degree=3)
    query=np.array([.2,.2],dtype=precision);s,q,h,_=inputs(g,[query],1.)
    for kernel in ('w2','w4','w6'):
        expected=material_oracle(v[0],D[0],c[0],query,u[0],L[0],.7,kernel,360)
        refined=material_oracle(v[0],D[0],c[0],query,u[0],L[0],.7,kernel,512)
        for lo,hi in zip(expected,refined):np.testing.assert_allclose(lo,hi,atol=1e-11,rtol=1e-11)
        b=m.compile(kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
        uw=wp.array(u,dtype=real,device=device);mass=wp.full(1,.7,dtype=real,device=device);lw=wp.array(L,dtype=real,device=device)
        b.apply_device(uw,mass,lw) if affine else b.apply_device(uw,mass)
        observed=[b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else expected[1],b.reaction.numpy()[0],b.dissipation.numpy()[0]]
        for a,z in zip(observed,expected):assert np.max(abs(a-z)/(1+abs(z)))<=budget,(kernel,precision,affine,np.max(abs(a-z)/(1+abs(z))))
        np.testing.assert_allclose(observed[0]+observed[2].sum(0),0.,atol=budget)
        work=np.sum(observed[0]*u[0])+np.sum(observed[2]*c[0])+(np.sum(observed[1]*L[0]) if affine else 0)
        np.testing.assert_allclose(work,-observed[3],atol=budget,rtol=budget)
        assert observed[3]>=0
        if affine:
            nodes=np.array(lattice(3))/3@v[0]
            torque=np.sum(nodes[:,0]*observed[2][:,1]-nodes[:,1]*observed[2][:,0])+query[0]*observed[0][1]-query[1]*observed[0][0]+observed[1][1,0]-observed[1][0,1]
            np.testing.assert_allclose(torque,0,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_powered_dimensions_reject_before_compilation_or_device_allocation(device,kernel,precision,monkeypatch):
    g=geometry([[[.12,.10],[.30,.10],[.12,.28]]],precision,device)
    def forbidden(*args,**kwargs):raise AssertionError('invalid powered dimension reached device setup')
    monkeypatch.setattr(wp,'get_device',forbidden)
    with pytest.raises(ValueError,match='two polynomial powers'):
        Evaluator(g,[Request((0,0,0),profile='kernel_power5')],kernel=kernel,precision=precision,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_full_support_triangle_exact_moments(device,precision,budget):
    from warpSPHBoundaries.edge.kernels import disk_moment,KERNELS
    requests=[Request(a,ds) for a in monomials(2,9) for ds in ((),(0,),(1,),(0,0),(0,1),(1,1))]
    g=geometry([[[-10.,-10.],[20.,-10.],[-10.,20.]]],precision,device);s,q,h,_=inputs(g,[[0.,0.]],1.)
    for kernel in ('w2','w4','w6','cubic'):
        reference=[]
        for r in requests:
            a=list(r.alpha);factor=1
            for j in r.derivative:factor*=a[j];a[j]-=1
            reference.append(float(factor*disk_moment(KERNELS[kernel],a)) if factor else 0.)
        b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
        b.launch();b.check()
        assert max(abs(b.numpy()[0]-reference)/(1+abs(np.array(reference))))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_small_element_p3_uses_regular_interior_flux(device,precision,budget):
    v,D,c,u,L=material_data(precision,device,True);real=getattr(wp,precision);g=geometry(v,precision,device)
    query=v[0].mean(0);expected=material_oracle(v[0],D[0],c[0],query,u[0],L[0],.7,'w2',360)
    m=AffineResistanceMaterial(g,wp.array(D,dtype=real,device=device),wp.array(c,dtype=real,device=device),resistance_degree=3,velocity_degree=3)
    s,q,h,_=inputs(g,[query],1.);b=m.compile(precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    b.apply_device(wp.array(u,dtype=real,device=device),wp.full(1,.7,dtype=real,device=device),wp.array(L,dtype=real,device=device))
    for a,z in zip((b.force.numpy()[0],b.gradient_load.numpy()[0],b.reaction.numpy()[0],b.dissipation.numpy()[0]),expected):assert np.max(abs(a-z)/(1+abs(z)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_reordered_repeated_triangle_requests_against_frozen_reference(device,precision,budget,kernel):
    # Sharing must not depend on request order, unique outputs, or encountering
    # a profile's highest tangential order before its lower-order consumers.
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    case=next(c for c in cases if c['dimension']==2 and c['kernel']==kernel and len(c['requests'])==330)
    indices=[329,0,41,77,220,2,140,0,329,18]
    requests=[Request(**case['requests'][i]) for i in indices]
    expected=np.array([float(case['values'][i]) for i in indices])
    g=geometry([case['vertices']],precision,device);s,q,h,_=inputs(g,[case['query']],case['h'])
    for compact in (False,True):
        b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,compact=compact,search=s).prepare_device(q,h,pair_capacity=3)
        b.work.fill_(wp.nan);b.pairs.fill_(wp.nan);b.launch();b.check()
        actual=b.numpy()[0]
        assert np.max(abs(actual-expected)/(1+abs(expected)))<=budget
        np.testing.assert_array_equal(b.pairs.numpy()[1:],0)
        assert actual[0]==actual[8] and actual[1]==actual[7]
