"""Required W^5 weights/jets/bundles: independent physical-profile oracles."""
from functools import lru_cache
from fractions import Fraction as F
from math import comb
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Evaluator,Request,monomials
from warpSPHBoundaries.fluxbridge._triangle_power5_terms import angular,profiles
from warpSPHBoundaries.validation.power5 import fixtures,rule,scalar_oracle
from test_triangle_primals import geometry,inputs
from test_resident_search import DEVICES,TYPES
from test_power5_first_moments import first_moment_cases

JETS=((),(0,),(1,),(0,0),(0,1),(1,1))
REQUESTS=tuple(Request(a,ds,profile='kernel_power5') for a in monomials(2,9) for ds in JETS)


@lru_cache(None)
def reference(precision,kernel,label,order=256):
    _,v,q=next(x for x in fixtures(precision) if x[0]==label)
    return np.asarray([scalar_oracle(v.astype(float),q.astype(float),order,alpha=r.alpha,
                                   derivative=r.derivative,kernel=kernel) for r in REQUESTS])


def test_angular_identity_all_required_weights():
    for alpha in monomials(2,9):
        mean,A=angular(alpha);d=sum(alpha);actual={}
        for a,b,c in A:
            if b:actual[a+1,b-1]=actual.get((a+1,b-1),F(0))+b*c
            if a:actual[a-1,b+1]=actual.get((a-1,b+1),F(0))-a*c
        expected={alpha:F(1)}
        if mean:
            for i in range(d//2+1):
                a=(2*i,d-2*i);expected[a]=expected.get(a,F(0))-mean*comb(d//2,i)
        assert {a:c for a,c in actual.items() if c}=={a:c for a,c in expected.items() if c}


def test_positive_profiles_are_exact_physical_fifth_powers():
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    for kernel in ('w2','w4','w6','cubic'):
        inner,outer,knot,_,_=profiles(kernel)
        for r in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
            n=len(inner)-1
            value=sum(c*comb(n,i)*r**i*(1-r)**(n-i) for i,c in enumerate(inner))
            assert value==KERNELS[kernel].w_hat(r*knot)**5
            if r>=knot:
                value=sum(c*comb(n,i)*r**i*(1-r)**(n-i) for i,c in enumerate(outer))
                assert value==KERNELS[kernel].w_hat(r)**5


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_rejected_powered_requests_fail_before_compilation(device,precision,budget,kernel,monkeypatch):
    g=geometry([[[0.,0.],[1.,0.],[0.,1.]]],precision,device)
    def forbidden(*args,**kwargs):raise AssertionError('rejected powered request reached device setup')
    monkeypatch.setattr(wp,'get_device',forbidden)
    for request,message in ((Request((0,1),(0,),profile='kernel_power5'),'weighted W'),
                            (Request((0,9),profile='kernel_power5'),'weighted W')):
        with pytest.raises(NotImplementedError,match=message):
            Evaluator(g,[Request((3,0)),request],kernel=kernel,precision=precision,device=device)


def test_polygon_weighted_power5_rejects_unsupported_requests(monkeypatch):
    from warpSPHBoundaries.fluxbridge import Geometry
    edges = [[[0.,0.],[1.,0.]], [[1.,0.],[0.,1.]], [[0.,1.],[0.,0.]]]
    polygon = Geometry.polygon(wp.array(edges, dtype=wp.float32, device='cpu'))

    def forbidden(*args, **kwargs):
        raise AssertionError('polygon weighted request reached device setup')
    monkeypatch.setattr(wp, 'get_device', forbidden)
    from types import SimpleNamespace
    for kernel in ('w2', 'w4', 'w6', 'cubic'):
        first = Request((1,0),profile='kernel_power5')
        cases = (([Request((2,0),profile='kernel_power5')],None),
                 ([Request((1,1),(0,),profile='kernel_power5')],None),
                 ([Request((1,1),profile='kernel_power5'),first],None),
                 ([Request((2,0),profile='kernel_power5')],SimpleNamespace(periodic_images=True)),
                 ([first,Request((2,0))],SimpleNamespace(periodic_images=True)),
                 ([first,Request((2,0))],None))
        for requests,search in cases:
            with pytest.raises(NotImplementedError, match='weighted W'):
                Evaluator(polygon,requests,kernel=kernel,precision='float32',device='cpu',search=search)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w4','w6'])
def test_square_exterior_shifting_gradients(device,precision,budget,kernel):
    # Exterior upper-corner rows of warpSPH's square-coupling fixture.
    corners=np.asarray([[2,1],[3,1],[3,2],[2,2]],dtype=precision)
    queries=np.asarray([[3.03125,2.0625],[3.15625,2]],dtype=precision)
    support=np.dtype(precision).type(3/16)
    g=geometry(corners[[[0,1,2],[0,2,3]]],precision,device)
    search,q,h,_=inputs(g,queries,support)
    requests=tuple(Request((0,0),(axis,),profile=profile)
                   for profile in ('kernel','kernel_power5') for axis in range(2))
    batch=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search).prepare_device(q,h,pair_capacity=4)
    actual=batch.launch().numpy().reshape(2,2,2)
    batch.check()
    assert batch.work_storage.capacity==batch.pairs.capacity==0

    # Integrate the right and top exterior faces. The shared triangle
    # diagonal is absent from this independent physical reference.
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    shape=KERNELS[kernel]
    nodes,weights=rule(64)
    norm=np.longdouble(float(shape.c2_pi))/np.arccos(np.longdouble(-1))
    expected=np.zeros((2,2,2),dtype=np.longdouble)
    for i,query in enumerate(queries.astype(np.longdouble)):
        for axis in range(2):
            other=1-axis
            height=(corners[2,axis]-query[axis])/support
            chord=np.sqrt((1-height)*(1+height))
            lower=max(-chord,(corners[0,other]-query[other])/support)
            upper=min(chord,(corners[2,other]-query[other])/support)
            span=upper-lower
            tangent=lower+nodes*span
            radius=np.sqrt(tangent*tangent+height*height)
            values=norm*(1-radius)**shape.n*sum(float(c)*radius**p for p,c in shape.poly)
            expected[i,:,axis]=-span*np.asarray([weights@values,weights@(values**5)])/[support,np.longdouble(support)**9]

    # The top face at the first query has a resolved dimensional fifth-power
    # signal. At the second query Michel normalizes a small ordinary gradient.
    np.testing.assert_allclose(actual[0,1],expected[0,1],atol=0,rtol=budget)
    actual_direction=actual[1,0].astype(np.longdouble)/np.linalg.norm(actual[1,0].astype(np.longdouble))
    expected_direction=expected[1,0]/np.linalg.norm(expected[1,0])
    assert np.linalg.norm(actual_direction-expected_direction)<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_powered_mixed_bundles_scaling_and_workspace(device,precision,budget,kernel):
    ordinary=(Request((0,0)),Request((1,0),(1,)),Request((0,0),(1,),profile='cone'))
    powered=(Request((0,0),(1,),profile='kernel_power5'),
             Request((0,0),(0,1),profile='kernel_power5'),Request((0,0),profile='kernel_power5'))
    requests=(powered[1],ordinary[0],powered[0],ordinary[2],powered[2],ordinary[1],powered[1],Request((0,0),(1,0),profile='kernel_power5'))
    _,v,q=next(x for x in fixtures(precision) if x[0]=='exterior')
    normalized=None
    for scale in (1.,.7):
        v1=np.asarray(v*scale,dtype=precision);q1=np.asarray(q*scale,dtype=precision);h1=np.asarray(scale,dtype=precision)
        g=geometry([v1],precision,device);search,x,h,_=inputs(g,[q1],h1)
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
        b=ev.prepare_device(x,h,pair_capacity=1);b.launch();b.check()
        control=Evaluator(g,ordinary,kernel=kernel,precision=precision,device=device,search=search).prepare_device(x,h,pair_capacity=1)
        expected=control.launch().numpy()[0].astype(float);control.check()
        assert b.work_storage.capacity==control.work_storage.capacity
        actual=b.values.numpy()[0].astype(float)
        np.testing.assert_array_equal(actual[[1,5,3]],expected)
        assert actual[0]==actual[6]==actual[7]
        vals=actual*np.array([float(h1)**(-r.scale) for r in requests])
        if normalized is None:normalized=vals
        else:assert max(abs(vals-normalized)/(1+abs(normalized)))<=budget
        for col,r in enumerate(requests):
            if r.profile=='kernel_power5':
                truth=scalar_oracle(v1.astype(float)/float(h1),q1.astype(float)/float(h1),256,
                                    alpha=r.alpha,derivative=r.derivative,kernel=kernel)
                assert abs(vals[col]-truth)/(1+abs(truth))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_powered_p0_published_bundle(device,precision,budget,kernel):
    jets=JETS
    requests=tuple(Request((0,0),ds,profile='kernel_power5') for ds in jets)
    for label,v,q in fixtures(precision):
        for scale in (1.,.7):
            v1=np.asarray(v*scale,dtype=precision);q1=np.asarray(q*scale,dtype=precision);h1=np.asarray(scale,dtype=precision)
            g=geometry([v1],precision,device);search,x,h,_=inputs(g,[q1],h1)
            ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
            b=ev.prepare_device(x,h,pair_capacity=1);b.launch();b.check()
            actual=b.values.numpy()[0].astype(float)*np.asarray([float(h1)**(-r.scale) for r in requests])
            expected=np.asarray([scalar_oracle(v1.astype(float)/float(h1),q1.astype(float)/float(h1),256,
                derivative=r.derivative,kernel=kernel) for r in requests])
            error=abs(actual-expected)/(1+abs(expected));k=int(error.argmax())
            assert np.isfinite(actual).all() and error[k]<=budget,(kernel,precision,label,scale,jets[k],actual[k],expected[k],error[k])
            if label.startswith('exterior'):
                assert abs(actual[0]-expected[0])/abs(expected[0])<=budget
            assert b.work_storage.capacity==0



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel,degree',[('w2',0),('w4',0),('w6',0),('cubic',0),('cubic',1)])
def test_powered_published_resident_updates(device,precision,budget,kernel,degree):
    from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak
    requests=tuple(Request((0,0),ds,profile='kernel_power5') for ds in JETS)
    label='clipped'
    if degree==1:
        requests=tuple(Request(alpha,profile='kernel_power5') for alpha in ((0,1),(1,0),(0,1)))
        label='knot_crossing'
    _,v,q=next(x for x in first_moment_cases(precision,kernel) if x[0]==label)
    g=geometry([v],precision,device);search,x,h,grid=inputs(g,[q],1.)
    with ResidentExecution(device,precision=precision):
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
        b=ev.prepare_device(x,h,pair_capacity=1);b.launch()
    b.check()
    arrays=(b.q,b.h,b.work_storage,b.pairs,b.values)
    pointers=tuple(a.ptr for a in arrays)
    assert b.work_storage.capacity==0
    for query in ([.1,.05],[9.,9.],[0.,0.],[0.,.6]):
        scale=np.dtype(precision).type(.7 if degree==1 and query in ([.1,.05],[0.,.6]) else 1.)
        grid.update([query],[scale]);x.fill_(ev.api.vec(*query,0.));h.fill_(scale)
        b.pairs.fill_(wp.nan);b.values.fill_(wp.nan)
        with AllocationPeak() as tracker:
            with ResidentExecution(device,precision=precision,allocations=True):
                b.update_device(x,h);b.launch()
            peak=tracker.snapshot()
        assert peak['allocation_count']==peak['peak_bytes']==0
        assert tuple(a.ptr for a in arrays)==pointers
        b.check();actual=b.values.numpy()[0].astype(float)*np.array([float(scale)**(-r.scale) for r in requests])
        expected=np.asarray([scalar_oracle(v.astype(float)/float(scale),np.asarray(query,dtype=precision).astype(float)/float(scale),256,
            alpha=r.alpha,derivative=r.derivative,kernel=kernel) for r in requests])
        assert max(abs(actual-expected)/(1+abs(expected)))<=budget
        if query==[9.,9.]:assert np.array_equal(actual,np.zeros(len(requests)))


def test_full_degree_seed_continuation_certificate():
    # Bound the analytic function's actual compiled degree/seed domain. This
    # is a truncation proof, not an extra geometry stress requirement or an
    # assumption that selected-type rounding is covered by a tail bound.
    from math import log
    a=F(2,25)
    for count,limit in ((36,2.**-28),(64,2.**-58)):
        for degree in range(14,67):
            for i in range(6):
                pref=F(1);term=F(1)
                for j in range(i):pref*=a*F((degree-j)*(2*j+1),2*(j+1)**2)
                for k in range(count):term*=a*F((2*(i+k)+1)*(degree+1+k),2*(k+1)*(i+1+k))
                ratio=a*max(F(1),F(2*i+1+2*count,2*(count+1)))*F(degree+1+count,i+1+count)
                assert ratio<1
                bound=float(pref*term/(1-ratio))*(-log(float(a))+(degree+1)/(count+.5))
                assert bound<limit,(degree,i,count,bound)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_c6_raw_gradient_reuses_tensile_edge_and_cancels_exterior_tails(device,precision,budget):
    requests=tuple(Request((0,0),(axis,),profile='kernel_power5') for axis in (1,0,1))
    _,v,q=next(x for x in fixtures(precision) if x[0]=='exterior')
    g=geometry([v], precision,device)
    search,x,h,_=inputs(g,[q],1.)
    b=Evaluator(g,requests,kernel='w6',precision=precision,device=device,search=search).prepare_device(x,h,pair_capacity=1)
    b.launch();b.check()
    assert b.work_storage.capacity==0 and b.pairs.capacity==0
    expected=np.array([scalar_oracle(v.astype(float),q.astype(float),256,derivative=r.derivative,kernel='w6')
                       for r in requests])
    # Both signed components are resolvable even though they are O(1e-9).
    np.testing.assert_allclose(b.values.numpy()[0],expected,rtol=budget,atol=0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_powered_first_moment_public_mixed_and_direct(device,precision,budget,kernel):
    first=(Request((1,0),profile='kernel_power5'),Request((0,1),profile='kernel_power5'))
    scalar=Request((0,0),profile='kernel_power5')
    ordinary=Request((0,0))
    labels = ('exterior','exterior_rotated','clipped','thin','knot_crossing','exterior_sliver')
    for label,v,q in first_moment_cases(precision,kernel):
        if label not in labels:
            continue
        scale=np.dtype(precision).type(.7)
        rotated_order=v[::-1].copy()*scale
        query=q*scale
        g=geometry([rotated_order],precision,device)
        search,x,h,_=inputs(g,[query],scale)
        for requests in (first,(first[1],scalar,ordinary,first[0],first[1])):
            b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search).prepare_device(x,h,pair_capacity=1)
            b.launch();b.check()
            if requests==first:
                assert b.work_storage.capacity==0
                assert b.pairs.capacity==0
            else:
                control=Evaluator(g,[ordinary],kernel=kernel,precision=precision,device=device,search=search)
                control_batch=control.prepare_device(x,h,pair_capacity=1)
                assert b.work_storage.capacity==control_batch.work_storage.capacity
            values=b.values.numpy()[0].astype(float)
            for col,r in enumerate(requests):
                if r.profile=='kernel_power5':
                    truth=scalar_oracle(rotated_order.astype(float)/float(scale),query.astype(float)/float(scale),256,alpha=r.alpha,kernel=kernel)
                    actual=values[col]*float(scale)**(-r.scale)
                    assert abs(actual-truth)/(1+abs(truth))<=budget
                    if label.startswith('exterior'):
                        assert abs(actual/truth-1)<=budget
            if len(requests)>2:
                assert values[0]==values[-1]
                ordinary_value=control_batch.launch().numpy()[0,0]
                control_batch.check()
                assert values[2]==ordinary_value


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,family',
                         [(k,'first') for k in ('w2','w4','w6','cubic')]+[('w6','gradient')]+
                         [(k,f) for k in ('w2','w4','w6','cubic')
                          for f in ('linear_gradient','linear_hessian','quadratic_gradient',
                                    'quadratic_hessian','quadratic_scalar','cubic_gradient',
                                    'cubic_hessian','cubic_scalar','quartic_gradient',
                                    'quartic_hessian','quartic_scalar','mixed')]+
                         [(k,f) for k in ('w2','w4','w6','cubic')
                          for f in ('quintic_gradient','quintic_hessian','quintic_scalar')]+
                         [(k,f) for k in ('w2','w4','w6','cubic')
                          for f in ('sextic_gradient','sextic_hessian','sextic_scalar')]+
                         [(k,f) for k in ('w2','w4','cubic')
                          for f in ('septic_gradient','septic_hessian','septic_scalar')]+
                         [(k,f) for k in ('w2','w4','cubic')
                          for f in ('octic_gradient','octic_hessian','octic_scalar')]+
                         [(k,f) for k in ('w2','cubic')
                          for f in ('ninth_gradient','ninth_hessian','ninth_scalar')])
@pytest.mark.parametrize('precision,budget',TYPES)
def test_bound_powered_weights_and_physical_coefficient_load(device,kernel,family,precision,budget):
    from warpSPHBoundaries.validation.execution import ResidentExecution
    if family=='mixed':
        terms=(((0,0),()),((0,0),(0,)),((0,0),(1,)),((0,0),(0,0)),
               ((0,0),(0,1)),((0,0),(1,1)),((1,0),()),((0,1),()),
               ((2,0),()),((1,1),(0,1)),((0,2),()),((2,1),(0,)),
               ((1,3),(0,1)),((1,4),(0,1)),((1,1),(0,1)))
        requests=tuple(Request(a,ds,profile='kernel_power5') for a,ds in terms)
        label='rotated'
        cases=fixtures(precision)
    elif family in ('first','gradient'):
        requests=(tuple(Request(a,profile='kernel_power5') for a in ((1,0),(0,1))) if family=='first' else
                  tuple(Request((0,0),(j,),profile='kernel_power5') for j in (0,1)))
        label='knot_crossing' if kernel=='cubic' else 'inner'
        cases=first_moment_cases(precision,kernel)
    else:
        weight,order=family.split('_')
        weights=('linear','quadratic','cubic','quartic','quintic','sextic','septic','octic','ninth')
        degree=weights.index(weight)+1
        powers=tuple((degree-i,i) for i in range(degree+1))
        if precision=='float32' and order=='scalar':
            trim={'w2':0,'w4':0,
                  'w6':int(degree>=7),'cubic':0}[kernel]
            if trim:
                powers=powers[trim:-trim]
        jets={'gradient':((0,),(1,)), 'hessian':((0,0),(0,1),(1,1)),
              'scalar':((),)}[order]
        requests=tuple(Request(a,ds,profile='kernel_power5') for a in powers for ds in jets)
        label='exterior_rotated' if order=='scalar' else 'rotated'
        cases=fixtures(precision)
    _,v,q=next(x for x in cases if x[0]==label)
    second=q+np.array([.017,-.019],dtype=precision) if family=='mixed' else [.02,-.03]
    queries=np.asarray([q,second],dtype=precision)
    g=geometry([v],precision,device)
    search,x,h,_=inputs(g,queries,1.)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
    neighbors=search.workspace(2,2,scales=ev.scales,status_source=ev.geometry_status,build_reverse=True)
    neighbors.update(x,h)
    if kernel=='w4' and precision=='float64' and family.startswith('octic_'):
        with pytest.raises(NotImplementedError,match='caller-owned local bindings'):
            ev.bind_device(neighbors)
        return
    bound=ev.bind_device(neighbors)
    real=ev.api.real
    field=wp.full((1,1),-.25,dtype=real,device=device)
    volumes=wp.array([.25,.5],dtype=real,device=device)
    loads=wp.ones((2,len(requests),1),dtype=real,device=device)
    out=wp.empty_like(loads);back=wp.empty_like(field);status=wp.zeros(1,dtype=int,device=device)
    def launch():
        bound.interpolate_device(field,out=out,status=status)
        bound.transpose_device(loads,volumes,back,status=status)
    launch();bound.check()
    weights=np.array([[scalar_oracle(v.astype(float),p.astype(float),256,alpha=r.alpha,derivative=r.derivative,kernel=kernel)
                       for r in requests] for p in queries])
    np.testing.assert_allclose(out.numpy()[:,:,0],-.25*weights,atol=budget,rtol=budget)
    expected=np.sum(weights*np.array([[.25],[.5]]))
    np.testing.assert_allclose(back.numpy(),expected,atol=budget,rtol=budget)
    for value in (.75,-1.25):
        with ResidentExecution(device,precision=precision,allocations=True):
            field.fill_(value);loads.fill_(-2);out.fill_(wp.nan);back.fill_(wp.nan)
            launch()
        bound.check()
        actual = out.numpy()[:,:,0]
        reaction = back.numpy()[0,0]
        np.testing.assert_allclose(actual,value*weights,atol=budget,rtol=budget)
        np.testing.assert_allclose(reaction,-2*expected,atol=budget,rtol=budget)
        work = np.sum(actual*np.array([[-.5],[-1.]]))
        np.testing.assert_allclose(work,value*reaction,atol=0,rtol=budget)
    with ResidentExecution(device,precision=precision,allocations=True):
        field.zero_();loads.zero_();launch()
    bound.check()
    np.testing.assert_array_equal(out.numpy(),0)
    np.testing.assert_array_equal(back.numpy(),0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_c6_powered_first_moments_and_gradients_have_distinct_units(device,precision,budget):
    first = Request((1,0), profile='kernel_power5')
    gradient = Request((0,0), (1,), profile='kernel_power5')
    scalar = Request((0,0), profile='kernel_power5')
    _, vertices, query = next(x for x in fixtures(precision) if x[0]=='inner')
    scale = np.dtype(precision).type(.7)
    vertices,query = vertices*scale,query*scale
    g = geometry([vertices],precision,device)
    search,x,h,_ = inputs(g,[query],scale)
    for requests in ((gradient,first,gradient),(gradient,first,scalar,gradient)):
        b = Evaluator(g,requests,kernel='w6',precision=precision,device=device,
                      search=search).prepare_device(x,h,pair_capacity=1)
        b.launch()
        b.check()
        actual = b.values.numpy()[0].astype(float)
        for i,r in enumerate(requests):
            expected = scalar_oracle(vertices.astype(float)/scale,query.astype(float)/scale,256,
                                     alpha=r.alpha,derivative=r.derivative,kernel='w6')
            normalized = actual[i]*float(scale)**(-r.scale)
            assert abs(normalized-expected)/(1+abs(expected)) <= budget
        assert actual[0]==actual[-1]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('family',['linear_gradient','linear_hessian','quadratic_gradient',
                                   'quadratic_hessian','cubic_gradient','cubic_hessian',
                                   'quartic_gradient','quartic_hessian','quintic_gradient',
                                   'quintic_hessian','sextic_gradient','sextic_hessian',
                                   'septic_gradient','septic_hessian','octic_gradient','octic_hessian',
                                   'ninth_gradient','ninth_hessian','quadratic_scalar',
                                   'cubic_scalar','quartic_scalar','quintic_scalar','sextic_scalar','septic_scalar','octic_scalar','ninth_scalar'])
def test_powered_weights_use_bounded_raw_storage(device,precision,budget,kernel,family):
    from warpSPHBoundaries.validation.execution import AllocationPeak,ResidentExecution

    weight=family.split('_')[0]
    degree=('linear','quadratic','cubic','quartic','quintic','sextic','septic','octic','ninth').index(weight)+1
    powers=tuple((degree-i,i) for i in range(degree+1))
    if family.endswith('_gradient'):
        derivatives=((0,),(1,))
        label='rotated'
    elif family.endswith('_hessian'):
        derivatives=((0,0),(1,0),(1,1))
        label='thin' if family.startswith('quadratic_') else 'rotated'
    else:
        derivatives=((),)
        label='exterior_rotated'
    weights=tuple(Request(a,ds,profile='kernel_power5') for a in powers for ds in derivatives)
    requests=weights+(weights[1],weights[0])
    _,vertices,query=next(x for x in fixtures(precision) if x[0]==label)
    h=np.dtype(precision).type(.7)
    vertices,query=vertices[::-1].copy()*h,query*h
    g=geometry([vertices],precision,device)
    search,x,support,_=inputs(g,[query,[9.,9.]],h)
    with ResidentExecution(device,precision=precision):
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
        batch=ev.prepare_device(x,support,pair_capacity=2)
        batch.launch()
    batch.check()
    assert batch.pairs.capacity==batch.work_storage.capacity==0
    assert not batch.neighbors.build_reverse
    batch.values.fill_(wp.nan)
    with AllocationPeak() as tracker,ResidentExecution(device,precision=precision,allocations=True):
        batch.update_device(x,support)
        batch.launch()
    assert tracker.snapshot()['allocation_count']==0
    batch.check()
    actual=batch.values.numpy().astype(float)*float(h)**(-weights[0].scale)
    expected=[scalar_oracle(vertices.astype(float)/float(h),query.astype(float)/float(h),256,
                            alpha=r.alpha,derivative=r.derivative,kernel=kernel) for r in requests]
    np.testing.assert_allclose(actual[0],expected,atol=budget if weights[0].derivative else 0,rtol=budget)
    np.testing.assert_array_equal(actual[1],0)
    np.testing.assert_array_equal(actual[0,-2:],actual[0,[1,0]])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[5,6,7,8])
def test_c6_high_scalars_on_clipped_square(device,precision,budget,degree):
    # Reflected lower-corner rows of the downstream square coupling fixture.
    # Every contributing triangle is on the positive side of both weight axes.
    corners=np.asarray([[2,1],[3,1],[3,2],[2,2]],dtype=precision)
    cells=corners[[[0,1,2],[0,2,3]]]
    queries=np.asarray([[1.96875,.9375],[1.84375,.9375]],dtype=precision)
    h=np.dtype(precision).type(3/16)
    requests=tuple(Request((i,degree-i),profile='kernel_power5') for i in range(degree,-1,-1))
    g=geometry(cells,precision,device)
    search,q,support,_=inputs(g,queries,h)
    batch=Evaluator(g,requests,kernel='w6',precision=precision,device=device,search=search).prepare_device(q,support,pair_capacity=4)
    actual=batch.launch().numpy()
    batch.check()
    assert batch.work_storage.capacity==batch.pairs.capacity==0
    expected=[]
    normalized_cells=cells.astype(float)/float(h)
    for query in queries.astype(float)/float(h):
        row=[]
        for r in requests:
            parts=[scalar_oracle(cell,query,160,alpha=r.alpha,kernel='w6') for cell in normalized_cells]
            assert all(value>0 for value in parts)
            row.append(sum(parts)*float(h)**r.scale)
        expected.append(row)
    np.testing.assert_allclose(actual,expected,atol=0,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,degree,label,h',[
    ('w6',7,'exterior_rotated',1.),('w6',8,'exterior',1.),('w4',8,'exterior',.7),
])
def test_wendland_high_scalars_preserve_axis_order(device,kernel,degree,label,h):
    _,vertices,query=next(x for x in fixtures('float32') if x[0]==label)
    support=np.float32(h)
    vertices=vertices*support
    query=query*support
    requests=tuple(Request((i,degree-i),profile='kernel_power5') for i in range(degree,-1,-1))
    for v,q in ((vertices,query),(vertices[:,::-1].copy(),query[::-1].copy())):
        g=geometry([v],'float32',device)
        search,x,hs,_=inputs(g,[q],support)
        batch=Evaluator(g,requests,kernel=kernel,precision='float32',device=device,search=search).prepare_device(x,hs,pair_capacity=1)
        actual=batch.launch().numpy()[0]
        batch.check()
        expected=[scalar_oracle(v.astype(float)/support,q.astype(float)/support,160,alpha=r.alpha,kernel=kernel)
                  *float(support)**r.scale for r in requests]
        np.testing.assert_allclose(actual,expected,atol=0,rtol=1e-5)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,degree',[('w4',1),('w6',0),('w6',1),('w6',2),('w6',3),('w6',4),('w6',5)])
def test_powered_derivatives_near_exterior_edge(device,kernel,degree):
    precision='float32'
    _,vertices,query=next(x for x in fixtures(precision) if x[0]=='rotated')
    h=np.float32(.7)
    triangles=(vertices[::-1].copy()*h,vertices*h+np.array([.041,-.019],dtype=precision))
    queries=(query*h,query*h+np.array([.012,-.013],dtype=precision))
    requests=tuple(Request(alpha,ds,profile='kernel_power5')
                   for alpha in ((degree-i,i) for i in range(degree+1))
                   for ds in ((0,),(1,),(0,0),(1,0),(1,1)))
    g=geometry(triangles,precision,device)
    search,x,support,_=inputs(g,queries,h)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
    batch=ev.prepare_device(x,support,pair_capacity=4)
    batch.launch()
    batch.check()
    normalized=batch.values.numpy().astype(float)*np.array([float(h)**(-r.scale) for r in requests])
    expected=[[sum(scalar_oracle(v.astype(float)/h,p.astype(float)/h,256,
                                 alpha=r.alpha,derivative=r.derivative,kernel=kernel) for v in triangles)
               for r in requests] for p in queries]
    np.testing.assert_allclose(normalized,expected,atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_powered_raw_bundle_mixes_weight_and_derivative_degrees(device,precision,budget):
    _,vertices,query=next(x for x in fixtures(precision) if x[0]=='exterior_rotated')
    h=np.dtype(precision).type(.7)
    vertices,query=vertices*h,query*h
    g=geometry([vertices],precision,device)
    search,x,support,_=inputs(g,[query],h)
    terms=(((0,2),()),((1,0),(1,)),((3,1),(1,1)),((0,0),(0,)),
           ((0,1),()),((0,0),()),((2,3),(0,)),((0,2),()))
    requests=tuple(Request(alpha,ds,profile='kernel_power5') for alpha,ds in terms)
    ev=Evaluator(g,requests,kernel='w6',precision=precision,device=device,search=search)
    batch=ev.prepare_device(x,support,pair_capacity=1)
    batch.launch();batch.check()
    assert batch.pairs.capacity==batch.work_storage.capacity==0
    assert not batch.neighbors.build_reverse
    normalized=batch.values.numpy()[0].astype(float)*np.array([float(h)**(-r.scale) for r in requests])
    expected=[scalar_oracle(vertices.astype(float)/h,query.astype(float)/h,256,
                            alpha=r.alpha,derivative=r.derivative,kernel='w6') for r in requests]
    for r,actual,truth in zip(requests,normalized,expected):
        assert abs(actual-truth)/(1+abs(truth))<=budget
        if not r.derivative:
            assert abs(actual/truth-1)<=budget
    assert normalized[0]==normalized[-1]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,degree,minimum',[('w2',8,0),('cubic',7,0),('w4',8,0),('cubic',8,0),('cubic',8,1),('w2',9,0),('w2',9,1),('w6',9,1),('w2',9,2),('w4',9,0),('w6',9,0),('cubic',9,0),('cubic',9,1),('cubic',9,2)])
def test_fp32_high_cross_scalar_weights_share_bounded_raw_queries(device,kernel,degree,minimum):
    h=np.float32(3/16)
    vertices=np.asarray([[[2,1],[3,1],[3,2]],[[2,1],[3,2],[2,2]]],dtype=np.float32)
    queries=np.asarray([[1.96875,.9375],[1.90625,.9375]],dtype=np.float32)
    cross=tuple(Request(a,profile='kernel_power5')
                for a in ((degree-minimum,minimum),(minimum,degree-minimum)))
    old=Request((degree-3,3),profile='kernel_power5')
    requests=(cross[0],old,cross[1],cross[0],Request((0,0)))
    g=geometry(vertices,'float32',device)
    search,q,support,_=inputs(g,queries,h)
    batch=Evaluator(g,requests,kernel=kernel,precision='float32',device=device,search=search).prepare_device(q,support,pair_capacity=4)
    actual=batch.launch().numpy()
    batch.check()
    assert batch.work_storage.capacity==batch.pairs.capacity==0
    expected=[]
    for query in queries.astype(float)/float(h):
        expected.append([sum(scalar_oracle(v.astype(float)/float(h),query,160,
                                           alpha=r.alpha,kernel=kernel) for v in vertices)*float(h)**r.scale
                         for r in cross])
    np.testing.assert_allclose(actual[:,[0,2]],expected,rtol=1e-5,atol=0)
    np.testing.assert_array_equal(actual[:,0],actual[:,3])
    unchanged=Evaluator(g,(old,Request((0,0))),kernel=kernel,precision='float32',device=device,search=search)
    baseline=unchanged.prepare_device(q,support,pair_capacity=4)
    previous=baseline.launch().numpy()
    baseline.check()
    if kernel=='w4' and degree==8:
        expected_old=[sum(scalar_oracle(v.astype(float)/float(h),query,160,
                                        alpha=old.alpha,kernel=kernel) for v in vertices)
                      for query in queries.astype(float)/float(h)]
        np.testing.assert_allclose(actual[:,1],expected_old,rtol=1e-5,atol=0)
        np.testing.assert_allclose(previous[:,0],expected_old,rtol=1e-5,atol=0)
        np.testing.assert_array_equal(actual[:,4],previous[:,1])
    else:
        np.testing.assert_array_equal(actual[:,[1,4]],previous)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,alphas',[
    ('w2',((7,0),(0,7))),
    ('w2',((8,0),(0,8))),
    ('w2',((9,0),(0,9))),
    ('w4',((8,0),(0,8))),
    ('w4',((9,0),(0,9))),
    ('w6',((9,0),(0,9))),
    ('cubic',((7,0),(0,7))),
    ('cubic',((8,0),(0,8))),
    ('cubic',((9,0),(0,9))),
    ('cubic',((8,1),(1,8))),
    ('cubic',((7,2),(2,7))),
])
def test_fp32_positive_traces_resolve_both_square_triangles(device,kernel,alphas):
    h=np.float32(3/16)
    triangles=np.asarray([[[2,1],[3,1],[3,2]],[[2,1],[3,2],[2,2]]],dtype=np.float32)
    queries=np.asarray([[2-(i+.5)/16,1-j/16] for i in range(3) for j in (1,2)],dtype=np.float32)
    requests=tuple(Request(a,profile='kernel_power5') for a in alphas)
    for axes in ((0,1),(1,0)):
        positions=queries[:,axes].copy()
        for triangle in triangles[:,:,axes].copy():
            for vertices in (triangle,triangle[::-1].copy()):
                g=geometry([vertices],'float32',device)
                search,q,support,_=inputs(g,positions,h)
                ev=Evaluator(g,requests,kernel=kernel,precision='float32',device=device,search=search)
                batch=ev.prepare_device(q,support,pair_capacity=len(positions))
                actual=batch.launch().numpy()
                batch.check()
                assert batch.pairs.capacity==batch.work_storage.capacity==0
                reference=np.asarray([[scalar_oracle(vertices.astype(float)/float(h),
                                                      point.astype(float)/float(h),160,
                                                      alpha=r.alpha,kernel=kernel)*float(h)**r.scale
                                       for r in requests] for point in positions])
                assert np.all(reference>=0)
                np.testing.assert_allclose(actual,reference,atol=0,rtol=1e-5)


@pytest.mark.parametrize('device',DEVICES)
def test_c4_fp32_odd_octic_scalar_is_exact_without_companion_weights(device):
    h=np.float32(3/16)
    triangles=np.asarray([[[2,1],[3,1],[3,2]],[[2,1],[3,2],[2,2]]],dtype=np.float32)
    queries=np.asarray([[1.96875,.9375],[1.90625,.9375]],dtype=np.float32)
    request=Request((5,3),profile='kernel_power5')
    for axes in ((0,1),(1,0)):
        vertices=triangles[:,:,axes].copy()
        positions=queries[:,axes].copy()
        g=geometry(vertices,'float32',device)
        search,q,support,_=inputs(g,positions,h)
        evaluator=Evaluator(g,[request],kernel='w4',precision='float32',device=device,search=search)
        batch=evaluator.prepare_device(q,support,pair_capacity=4)
        result=batch.launch().numpy()[:,0]
        batch.check()
        reference=[sum(scalar_oracle(v.astype(float)/float(h),point.astype(float)/float(h),160,
                                     alpha=request.alpha,kernel='w4') for v in vertices)
                   for point in positions]
        assert min(reference)>0
        np.testing.assert_allclose(result,reference,atol=0,rtol=1e-5)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,alpha',[('w4',(9,0)),('w6',(9,0))])
def test_fp32_raw_only_scalar_bound_support_stays_guarded(device,kernel,alpha):
    vertices=[[[0.,0.],[1.,0.],[0.,1.]]]
    g=geometry(vertices,'float32',device)
    search,q,h,_=inputs(g,[[.25,.25]],1.)
    request=Request(alpha,profile='kernel_power5')
    ev=Evaluator(g,[request],kernel=kernel,precision='float32',device=device,search=search)
    adjacency=search.workspace(1,1,scales=ev.scales,status_source=ev.geometry_status,build_reverse=True)
    adjacency.update(q,h)
    with pytest.raises(NotImplementedError,match='caller-owned local bindings'):
        ev.bind_device(adjacency)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('kernel,degree,minimum',[
    ('w2',9,0),('w4',9,0),
    ('w6',9,0),('cubic',9,0),
])
def test_fp32_higher_mixed_scalar_weights_are_symmetric(device,kernel,degree,minimum):
    from warpSPHBoundaries.validation.execution import AllocationPeak,ResidentExecution
    precision='float32'
    _,vertices,query=next(x for x in fixtures(precision) if x[0]=='exterior_rotated')
    h=np.float32(.7)
    vertices,query=vertices[:,::-1].copy()*h,query[::-1].copy()*h
    requests=tuple(Request((degree-i,i),profile='kernel_power5') for i in range(minimum,degree-minimum+1))
    g=geometry([vertices],precision,device)
    search,x,support,_=inputs(g,[query,[9.,9.]],h)
    outside=(degree-minimum+1,minimum-1) if minimum else (degree+1,0)
    for excluded in (outside,outside[::-1]):
        if sum(excluded)>9:
            with pytest.raises(ValueError,match='polynomial degree exceeds nine'):
                Request(excluded,profile='kernel_power5')
        else:
            with pytest.raises(NotImplementedError,match='weighted W'):
                Evaluator(g,requests+(Request(excluded,profile='kernel_power5'),),
                          kernel=kernel,precision=precision,device=device,search=search)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
    batch=ev.prepare_device(x,support,pair_capacity=2)
    batch.launch()
    batch.check()
    batch.values.fill_(wp.nan)
    with AllocationPeak() as peak,ResidentExecution(device,precision=precision,allocations=True):
        batch.update_device(x,support)
        batch.launch()
    batch.check()
    assert peak.snapshot()['allocation_count']==0
    assert batch.pairs.capacity==batch.work_storage.capacity==0
    expected=[scalar_oracle(vertices.astype(float)/h,query.astype(float)/h,256,
                            alpha=r.alpha,kernel=kernel) for r in requests]
    actual=batch.values.numpy()
    np.testing.assert_allclose(actual[0].astype(float)*float(h)**(-requests[0].scale),
                               expected,atol=0,rtol=1e-5)
    np.testing.assert_array_equal(actual[1],0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_advanced_powered_and_ordinary_raw_bundle(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.execution import AllocationPeak,ResidentExecution
    _,v,q=next(x for x in fixtures(precision) if x[0]=='exterior_rotated')
    h=np.dtype(precision).type(.7)
    v,q=v*h,q*h
    g=geometry([v[::-1],v],precision,device)
    search,x,support,_=inputs(g,[q,[9.,9.]],h)
    ordinary=(Request((0,0)),Request((1,0),(1,)),Request((0,0),(1,1)),
              Request((0,0),(0,),profile='cone'))
    powered=(Request((0,2),profile='kernel_power5'),
             Request((0,3),(0,1),profile='kernel_power5'),
             Request((2,4),(1,),profile='kernel_power5'))
    requests=(powered[0],ordinary[0],powered[1],ordinary[1],ordinary[2],
              powered[2],ordinary[3],ordinary[1],powered[0])

    def prepare(terms):
        ev=Evaluator(g,terms,kernel=kernel,precision=precision,device=device,search=search)
        batch=ev.prepare_device(x,support,pair_capacity=4)
        batch.launch()
        return batch

    with ResidentExecution(device,precision=precision):
        batch=prepare(requests)
    control=prepare(ordinary)
    batch.check()
    control.check()
    assert batch.pairs.capacity==batch.work_storage.capacity==0
    assert not batch.neighbors.build_reverse
    batch.values.fill_(wp.nan)
    with AllocationPeak() as peak,ResidentExecution(device,precision=precision,allocations=True):
        batch.update_device(x,support)
        batch.launch()
    batch.check()
    assert peak.snapshot()['allocation_count']==0
    actual=batch.values.numpy()
    ordinary_columns=actual[:,(1,3,4,6)]
    if kernel=='cubic':
        scales=np.asarray([float(h)**r.scale for r in ordinary])
        np.testing.assert_allclose(ordinary_columns/scales,control.values.numpy()/scales,
                                   atol=budget,rtol=budget)
    else:
        np.testing.assert_array_equal(ordinary_columns,control.values.numpy())
    np.testing.assert_array_equal(actual[:,7],actual[:,3])
    np.testing.assert_array_equal(actual[1],0)
    assert actual[0,0]==actual[0,-1]
    for column,r in zip((0,2,5),powered):
        reference=2*scalar_oracle(v.astype(float)/h,q.astype(float)/h,256,
                                  alpha=r.alpha,derivative=r.derivative,kernel=kernel)
        value=actual[0,column]*float(h)**(-r.scale)
        assert abs(value-reference)/(1+abs(reference))<=budget
        if not r.derivative:
            assert abs(value/reference-1)<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('weighted',[False,True])
def test_powered_and_ordinary_polynomial_bundle(device,precision,budget,kernel,weighted):
    from warpSPHBoundaries.validation.execution import AllocationPeak,ResidentExecution
    _,v,q=next(x for x in fixtures(precision) if x[0]=='exterior_rotated')
    h=np.dtype(precision).type(.7)
    v,q=v*h,q*h
    g=geometry([v[::-1]],precision,device)
    search,x,support,_=inputs(g,[q,[9.,9.]],h)
    ordinary=(Request((2,0)),Request((1,1)),Request((0,2)),
              Request((1,1),(0,)),Request((0,2),(0,1)),Request((1,0),(0,1)),
              Request((2,1),(0,1)))
    powered=(Request((1,1),(0,1),profile='kernel_power5') if weighted else
             Request((0,0),profile='kernel_power5'))
    requests=(ordinary[1],powered,ordinary[0],*ordinary[2:],ordinary[1])
    control=Evaluator(g,ordinary,kernel=kernel,precision=precision,device=device,search=search)
    old=control.prepare_device(x,support,pair_capacity=2)
    old.launch()
    old.check()
    with ResidentExecution(device,precision=precision):
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
        batch=ev.prepare_device(x,support,pair_capacity=2)
        batch.launch()
    batch.check()
    assert batch.pairs.capacity==batch.work_storage.capacity==0
    batch.values.fill_(wp.nan)
    with AllocationPeak() as peak,ResidentExecution(device,precision=precision,allocations=True):
        batch.update_device(x,support)
        batch.launch()
    batch.check()
    assert peak.snapshot()['allocation_count']==0
    actual=batch.values.numpy().astype(float)
    ordinary_scale=np.asarray([float(h)**r.scale for r in ordinary])
    np.testing.assert_allclose(actual[:,(2,0,3,4,5,6,7)]/ordinary_scale,
                               old.values.numpy()/ordinary_scale,rtol=budget,atol=budget)
    np.testing.assert_array_equal(actual[:,0],actual[:,-1])
    np.testing.assert_array_equal(actual[1],0)
    expected=scalar_oracle(v.astype(float)/h,q.astype(float)/h,256,
                           alpha=powered.alpha,derivative=powered.derivative,kernel=kernel)
    normalized=actual[0,1]*float(h)**(-powered.scale)
    assert abs(normalized-expected)/(1+abs(expected))<=budget


@pytest.mark.parametrize('device',DEVICES)
def test_c6_fp32_scalar_field_on_translated_thin_elements(device):
    from warpSPHBoundaries.validation.execution import AllocationPeak,ResidentExecution

    _,vertices,query=next(case for case in fixtures('float32') if case[0]=='thin')
    support=np.float32(.7)
    triangles=(vertices[::-1].copy()*support,
               vertices*support+np.array([.041,-.019],dtype=np.float32))
    queries=np.asarray([query*support,query*support+np.array([.012,-.013],dtype=np.float32)])
    g=geometry(triangles,'float32',device)
    search,x,h,_=inputs(g,queries,support)
    request=Request((0,0),profile='kernel_power5')
    ev=Evaluator(g,(request,),kernel='w6',precision='float32',device=device,search=search)
    neighbors=search.workspace(2,4,scales=ev.scales,status_source=ev.geometry_status,build_reverse=True)
    neighbors.update(x,h)
    bound=ev.bind_device(neighbors)

    field=wp.array(np.eye(2,dtype=np.float32),dtype=wp.float32,device=device)
    load_values=np.asarray([[[.75,-.3]],[[-.6,.2]]],dtype=np.float32)
    volume_values=np.asarray([.25,.5],dtype=np.float32)
    loads=wp.array(load_values,dtype=wp.float32,device=device)
    volumes=wp.array(volume_values,dtype=wp.float32,device=device)
    raw=wp.empty((2,1),dtype=wp.float32,device=device)
    out=wp.empty_like(loads)
    reaction=wp.empty_like(field)
    status=wp.zeros(1,dtype=int,device=device)

    def launch():
        bound.launch(out=raw,status=status)
        bound.interpolate_device(field,out=out,status=status)
        bound.transpose_device(loads,volumes,reaction,status=status)

    launch()
    bound.check()
    with AllocationPeak() as peak,ResidentExecution(device,precision='float32',allocations=True):
        launch()
    bound.check()
    assert peak.snapshot()['allocation_count']==0
    assert bound.pairs.capacity==bound.work_storage.capacity==0

    unit=float(support)
    scale=unit**(-request.scale)
    reference=np.asarray([[scalar_oracle(v.astype(float)/unit,p.astype(float)/unit,256,kernel='w6')
                           for v in triangles] for p in queries])
    expected_reaction=reference.T@(volume_values[:,None]*load_values[:,0,:])
    np.testing.assert_allclose(raw.numpy()[:,0]*scale,reference.sum(axis=1),rtol=1e-5,atol=1e-5)
    np.testing.assert_allclose(out.numpy()[:,0,:]*scale,reference,rtol=1e-5,atol=1e-5)
    np.testing.assert_allclose(reaction.numpy()*scale,expected_reaction,rtol=1e-5,atol=1e-5)


@pytest.mark.skipif(not wp.is_cuda_available(),reason='requires CUDA compiler output selection')
def test_c6_powered_cuda_compiler_options_are_isolated(monkeypatch):
    from warpSPHBoundaries.fluxbridge._triangle_bound import field_kernel
    from warpSPHBoundaries.fluxbridge._triangle_direct import first_moment_optimization_level,groups,kernels

    device=wp.get_device('cuda:0')
    if not device.is_cubin_supported:
        pytest.skip('requires both PTX and CUBIN output modes')
    g=geometry([[[0.,0.],[1.,0.],[0.,1.]]],'float64',device)
    search,positions,supports,_=inputs(g,[[.2,.3]],1.)
    neighbors=search.workspace(1,1)
    neighbors.update(positions,supports)
    p0=Request((0,0),profile='kernel_power5')
    p1=Request((1,0),profile='kernel_power5')
    ordinary=Request((0,0))
    linear_gradient=tuple(Request(a,(j,),profile='kernel_power5')
                          for a in ((1,0),(0,1)) for j in range(2))
    quadratic_scalar=tuple(Request(a,profile='kernel_power5') for a in ((2,0),(1,1),(0,2)))
    linear_hessian=tuple(Request(a,d,profile='kernel_power5')
                         for a in ((1,0),(0,1)) for d in ((0,0),(0,1),(1,1)))

    def evaluator(requests):
        return Evaluator(g,requests,kernel='w6',precision='float64',device=device,search=search)

    def consumer_modules(ev,*,field_only=False):
        bound=ev.bind_device(neighbors)
        modules=[]
        for transpose in ((False,) if field_only else (False,True)):
            for kind,entries,powered,add,level in bound._field_families(transpose=transpose):
                forward,adjoint,_=field_kernel(
                    ev.precision,ev.kernel,kind,entries,1,transpose,32 if transpose else 1,
                    powered,add,level)
                modules.append((adjoint if transpose else forward).module)
        return tuple(modules)

    def scalar_modules(ev):
        return ev.api.raw_stages[0].module,ev.api.batch_resident.module,*consumer_modules(ev)

    def first_modules(ev):
        kind,entries=groups(ev.requests)[0]
        level=first_moment_optimization_level(ev,kind)
        stages=kernels(ev.precision,ev.kernel,kind,entries,level)
        return stages.query.module,stages.pairs.module,*consumer_modules(ev)

    original=wp.config.cuda_output,wp.config.optimization_level
    with monkeypatch.context() as patch:
        patch.setattr(wp.config,'cuda_output','cubin')
        patch.setattr(wp.config,'optimization_level',None)
        inherited=(scalar_modules(evaluator((p0,)))+first_modules(evaluator((p1,)))+
                   consumer_modules(evaluator(linear_gradient))+
                   consumer_modules(evaluator(quadratic_scalar))+
                   consumer_modules(evaluator(linear_hessian),field_only=True))
        assert all(m.options['optimization_level'] is None for m in inherited)

        patch.setattr(wp.config,'cuda_output','ptx')
        tuned=(scalar_modules(evaluator((p0,)))+first_modules(evaluator((p1,)))+
                   consumer_modules(evaluator(linear_gradient))+
                   consumer_modules(evaluator(quadratic_scalar))+
                   consumer_modules(evaluator(linear_hessian),field_only=True))
        assert all(m.options['optimization_level']==2 for m in tuned)
        assert all(a is not b for a,b in zip(inherited,tuned))
        assert all(m.options['optimization_level'] is None for m in inherited)
        assert not evaluator((p0,p1)).api.power5_ptx_tuning
        assert first_moment_optimization_level(evaluator((p1,ordinary)),'power5_first') is None
        assert all(stage.module.options['optimization_level'] is None
                   for stage in evaluator(linear_gradient).api.raw_stages)
        assert all(level is None for _,_,_,_,level in
                   evaluator(linear_gradient).bind_device(neighbors)._field_families(2))
        assert all(level is None for _,_,_,_,level in
                   evaluator(linear_gradient+(p0,)).bind_device(neighbors)._field_families())
        assert all(stage.module.options['optimization_level'] is None
                   for stage in evaluator(quadratic_scalar).api.raw_stages)
        assert all(level is None for _,_,_,_,level in
                   evaluator(quadratic_scalar).bind_device(neighbors)._field_families(2))
        assert all(level is None for _,_,_,_,level in
                   evaluator(quadratic_scalar+(p0,)).bind_device(neighbors)._field_families())

        hessian=evaluator(linear_hessian)
        assert all(stage.module.options['optimization_level'] is None for stage in hessian.api.raw_stages)
        bound_hessian=hessian.bind_device(neighbors)
        assert all(level is None for _,_,_,_,level in bound_hessian._field_families(2))
        assert all(level is None for _,_,_,_,level in bound_hessian._field_families(transpose=True))
        assert all(level is None for _,_,_,_,level in
                   evaluator(linear_hessian+(p0,)).bind_device(neighbors)._field_families())

        repeated=linear_hessian[:-1]+(Request((0,1),(1,0),profile='kernel_power5'),)
        assert all(level is None for _,_,_,_,level in
                   evaluator(repeated).bind_device(neighbors)._field_families())

        patch.setattr(wp.config,'optimization_level',1)
        explicit=(scalar_modules(evaluator((p0,)))+first_modules(evaluator((p1,)))+
                   consumer_modules(evaluator(linear_gradient))+
                   consumer_modules(evaluator(quadratic_scalar))+
                   consumer_modules(evaluator(linear_hessian),field_only=True))
        assert all(m.options['optimization_level'] is None for m in explicit)
        assert all(a is not b for a,b in zip(explicit,tuned))
        assert all(m.options['optimization_level']==2 for m in tuned)
    assert (wp.config.cuda_output,wp.config.optimization_level)==original
