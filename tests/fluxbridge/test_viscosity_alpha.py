"""Alpha tensor and distance moments against independent factored area rules."""
import numpy as np
import pytest
import warp as wp
from functools import lru_cache
from warpSPHBoundaries.fluxbridge import Request,Evaluator,monomials
from warpSPHBoundaries.validation.power5 import fixtures,_oracle_samples
from test_triangle_primals import geometry,inputs
from test_resident_search import DEVICES,TYPES,block
from test_polygon_domain import prepare,edges


def oracle(v,q,kernel,alphas,order):
    nodes,weights=_oracle_samples(tuple(map(tuple,v)),tuple(q),order,kernel,'viscosity_alpha')
    return np.array([np.sum(weights[0]*nodes[0]**a*nodes[1]**b) for a,b in alphas],float)


@lru_cache(None)
def corner_oracle(distance,dps):
    """Independent adaptive ray integral for the right triangle's corner.

    Fixed angular rules underresolve the short interval next to the vertex.
    Integrate the factored radial polynomial exactly, then refine angular
    quadrature in high precision. This code is validation-only.
    """
    import mpmath as mp
    with mp.workdps(dps):
        d=mp.mpf(distance);half=mp.pi/2;upper=mp.acos(d)
        cut=mp.asin((1+d)/mp.sqrt(2))-mp.pi/4
        points=[mp.mpf(0),cut,half-cut,upper]
        for k in range(15):
            t=half-d*2**k
            if 0<t<upper:points.append(t)
        points=sorted(set(points));out=[]
        for a,b in (x for x in monomials(2,4) if sum(x)>=2):
            degree=a+b
            def integrand(theta):
                s,c=mp.sin(theta),mp.cos(theta)
                lo=d/c;hi=min(mp.mpf(1),(1+d)/(s+c))
                radial=sum((-1)**k*mp.binomial(3,k)*(hi**(degree+k)-lo**(degree+k))/(degree+k) for k in range(4))
                return -140/mp.pi*(-s)**a*c**b*radial
            out.append(float(mp.quad(integrand,points)))
        return np.array(out)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_alpha_tensor_distance_moments(device,precision,budget,kernel):
    alphas=tuple(a for a in monomials(2,4) if sum(a)>=2)
    req=tuple(Request(a,profile='viscosity_alpha') for a in alphas)
    for label,v,q in fixtures(precision):
        coarse=oracle(v,q,kernel,alphas,128);expected=oracle(v,q,kernel,alphas,192)
        assert max(abs(coarse-expected)/(1+abs(expected)))<1e-11,(label,kernel)
        g=geometry([v],precision,device);s,x,h,_=inputs(g,[q],1.)
        b=Evaluator(g,req,kernel=kernel,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
        assert b.work_storage.capacity==0
        b.launch();b.check();actual=b.numpy()[0]
        assert max(abs(actual-expected)/(1+abs(expected)))<=budget,(label,kernel,precision,actual,expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_alpha_polygon_complement_scaling_and_residency(device,precision,budget,monkeypatch):
    req=tuple(Request(a,profile='viscosity_alpha') for a in ((2,0),(1,1),(0,2)))
    v=np.array([[-2.,-.2],[2.,-.2],[0.,2.]])
    q=np.array([[0.,0.],[0.,-.2],[0.,.9]])
    from warpSPHBoundaries.fluxbridge._device_polygon import full_moment
    for h in (1.,.7):
        a,g,grid,x,r=prepare(edges(v*h),q*h,np.full(3,h),req,precision,device)
        b,*_=prepare(edges(v*h),q*h,np.full(3,h),req,precision,device,solid='outside')
        assert a.work_storage.capacity==b.work_storage.capacity==0
        a.launch();b.launch();a.check();b.check()
        np.testing.assert_allclose(a.numpy()+b.numpy(),np.tile([full_moment(r,'w2')*h**r.scale for r in req],(3,1)),atol=budget,rtol=budget)
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            a.launch();b.launch()
        from warpSPHBoundaries.fluxbridge import Geometry
        from warpSPHBoundaries.fluxbridge.triangle_plan import compile_plan
        from test_resident_search import search_for
        source=wp.array(edges(v*h),dtype=getattr(wp,precision),device=device)
        compile_plan.cache_clear()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device))
            owned=Geometry.polygon(source)
            search,_=search_for(owned,None,None,grid=grid)
            ev=Evaluator(owned,req,precision=precision,device=device,search=search)
            fresh=ev.prepare_device(x,r,pair_capacity=9);fresh.launch()
        fresh.check()
        np.testing.assert_allclose(fresh.numpy(),a.numpy(),atol=budget,rtol=budget)


@pytest.mark.parametrize('alpha,derivative',[((0,0),()),((1,0),()),((5,0),()),((2,0),(0,))])
def test_alpha_rejects_unimplemented_profile_requests(alpha,derivative):
    with pytest.raises(ValueError):Request(alpha,derivative,profile='viscosity_alpha')


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_alpha_query_approaching_corner_stays_finite(device,precision,budget):
    # A moving particle just outside an ordinary right-angle corner. The
    # horizontal edge has one zero tangential endpoint and c²=1e-8 in FP32.
    v=np.array([[-1.,0.],[0.,0.],[0.,1.]],dtype=precision)
    q=np.array([0.,-1e-4],dtype=precision)
    alphas=tuple(a for a in monomials(2,4) if sum(a)>=2)
    expected=corner_oracle(abs(float(q[1])),55)
    np.testing.assert_allclose(expected,corner_oracle(abs(float(q[1])),70),atol=1e-11,rtol=1e-11)
    req=tuple(Request(a,profile='viscosity_alpha') for a in alphas)
    g=geometry([v],precision,device);s,x,h,_=inputs(g,[q],1.)
    b=Evaluator(g,req,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
    b.launch();b.check();got=b.numpy()[0]
    assert np.isfinite(got).all()
    assert max(abs(got-expected)/(1+abs(expected)))<=budget
    assert b.work_storage.capacity==0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_thin_weighted_alpha_relative_accuracy(device,precision,budget):
    # A published 33:1 triangle: check the small mixed moments relatively,
    # rather than allowing the additive scale floor to conceal cancellation.
    _,v,q=next(row for row in fixtures(precision) if row[0]=='thin')
    T=getattr(np,precision);h0=T(.7);v=(v*h0).astype(T);q=(q*h0).astype(T)
    alphas=tuple(a for a in monomials(2,4) if sum(a)>=2)
    expected=oracle(v.astype(float)/float(h0),q.astype(float)/float(h0),'w2',alphas,192)
    expected*=np.array([float(h0)**(sum(a)-4) for a in alphas])
    g=geometry([v],precision,device);s,x,h,_=inputs(g,[q],float(h0))
    b=Evaluator(g,tuple(Request(a,profile='viscosity_alpha') for a in alphas),precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
    b.launch();b.check()
    np.testing.assert_allclose(b.numpy()[0],expected,atol=0,rtol=budget)
    assert b.work_storage.capacity==0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_thin_alpha_with_mixed_live_consumers(device,precision,budget):
    _,v,q=next(row for row in fixtures(precision) if row[0]=='thin')
    T=getattr(np,precision);h0=T(.7);v=(v*h0).astype(T);q=(q*h0).astype(T)
    alphas=tuple(a for a in monomials(2,4) if sum(a)>=2)
    alpha=tuple(Request(a,profile='viscosity_alpha') for a in alphas)
    extra=(Request((0,0),(0,)),Request((0,0),(0,1)),Request((0,0),(0,),profile='cone'),
           Request((0,0),profile='support'),Request((0,0),profile='viscosity_morris'),Request((0,0),profile='kernel_power5'))
    req=extra[:2]+alpha+extra[2:]
    g=geometry([v],precision,device);s,x,h,_=inputs(g,[q],float(h0))
    b=Evaluator(g,req,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
    b.pairs.fill_(float('nan'));b.values.fill_(float('nan'));b.launch();b.check();actual=b.numpy()[0]
    expected=oracle(v.astype(float)/float(h0),q.astype(float)/float(h0),'w2',alphas,192)
    expected*=np.array([float(h0)**(sum(a)-4) for a in alphas])
    np.testing.assert_allclose(actual[2:14],expected,atol=0,rtol=budget)
    for r,col in zip(extra,(0,1,14,15,16,17)):
        separate=Evaluator(g,(r,),precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
        separate.launch();separate.check()
        np.testing.assert_allclose(actual[col],separate.numpy()[0,0],rtol=budget,atol=budget)
    assert b.work_storage.capacity==0
