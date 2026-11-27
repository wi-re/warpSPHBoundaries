"""Narrow scalar W2^5 gates, using the canonical device frontend on CPU/CUDA."""
from fractions import Fraction as F
from math import comb,pi
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Request,Evaluator
from warpSPHBoundaries.fluxbridge._triangle_power5 import _coefficients
from warpSPHBoundaries.validation.power5 import fixtures,scalar_oracle
from test_triangle_primals import geometry,inputs
from test_resident_search import DEVICES


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-10)])
@pytest.mark.parametrize('derivative',[(),(0,)])
def test_scalar_power5_accuracy_scaling_and_storage(device,precision,budget,derivative):
    request=[Request((0,0),derivative,profile='kernel_power5')]
    for label,v,q in fixtures(precision):
        expected=scalar_oracle(v.astype(float),q.astype(float),128,differential=bool(derivative))
        refined=scalar_oracle(v.astype(float),q.astype(float),256,differential=bool(derivative))
        assert abs(expected-refined)/(1+abs(refined))<1e-12,(label,'oracle',expected,refined)
        for scale in (1.,.7):
            # Evaluate the reference on actual selected-type scaled inputs.
            vertices=np.asarray(v*scale,dtype=precision);query=np.asarray(q*scale,dtype=precision)
            h=np.asarray(scale,dtype=precision)
            truth=scalar_oracle(vertices.astype(float)/float(h),query.astype(float)/float(h),256,differential=bool(derivative))
            g=geometry([vertices],precision,device);search,x,support,_=inputs(g,[query],h)
            ev=Evaluator(g,request,kernel='w2',precision=precision,device=device,search=search)
            batch=ev.prepare_device(x,support,pair_capacity=1)
            ordinary=Evaluator(g,[Request((0,0),derivative)],kernel='w2',precision=precision,device=device,search=search).prepare_device(x,support,pair_capacity=1)
            assert batch.work_storage.capacity<=ordinary.work_storage.capacity
            assert batch.evaluator.static_bytes<=ordinary.evaluator.static_bytes
            assert batch.work.shape[1]==0
            assert batch.work_storage.capacity==0 and batch.work_storage.ptr is None
            batch.work.fill_(wp.nan);batch.pairs.fill_(wp.nan);batch.values.fill_(wp.nan)
            actual=float(batch.launch().numpy()[0,0])*float(h)**(8+len(derivative));batch.check()
            assert abs(actual-truth)/(1+abs(truth))<=budget,(precision,label,scale,actual,truth)
            if (label.startswith('exterior') and not derivative) or label=='exterior':assert abs(actual-truth)/abs(truth)<=budget,(precision,label,scale,actual,truth)
            if label=='disjoint':assert actual==0


def test_scalar_power5_exact_positive_profile():
    g,mass=_coefficients()
    assert len(g)==27 and all(x>=0 for x in g)
    # Independent beta integrals of r*(1-r)^20*(1+4r)^5.
    beta=sum(F(comb(5,k)*4**k)*F(1,((k+2)*comb(k+22,k+2))) for k in range(6))
    assert beta==mass
    disk=2*pi*(7/pi)**5*float(beta)
    assert abs(scalar_oracle([[-4,-4],[8,-4],[-4,8]],[0,0])-disk)<1e-12


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-10)])
@pytest.mark.parametrize('include_first',[False,True])
def test_power5_pair_storage_is_explicit(device,precision,budget,include_first):
    _,vertices,query=next(case for case in fixtures(precision) if case[0]=='exterior_rotated')
    g=geometry([vertices],precision,device)
    search,x,h,_=inputs(g,[query,[9.,9.]],1.)
    requests=tuple(Request((0,0),ds,profile='kernel_power5') for ds in ((),(0,0),(0,1),(1,1)))
    if include_first:
        requests+=(Request((0,1),profile='kernel_power5'),)
    ev=Evaluator(g,requests,kernel='w6',precision=precision,device=device,search=search)
    bounded=ev.prepare_device(x,h,pair_capacity=2)
    cached=ev.prepare_device(x,h,pair_capacity=2,transpose=True)
    bounded.launch();bounded.check()
    cached.launch();cached.check()
    assert bounded.pairs.capacity==bounded.work_storage.capacity==0
    assert not bounded.neighbors.build_reverse
    assert cached.pairs.capacity==2*len(requests)*np.dtype(precision).itemsize
    assert cached.neighbors.build_reverse
    np.testing.assert_allclose(bounded.values.numpy(),cached.values.numpy(),atol=0,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-10)])
@pytest.mark.parametrize('derivative',[(),(0,)])
@pytest.mark.parametrize('case',['clipped','exterior','exterior_wall'])
def test_power5_resident_reuse_and_changed_inputs(device,precision,budget,derivative,case):
    from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak
    label,v,q=next(x for x in fixtures(precision) if x[0]==case)
    g=geometry([v],precision,device);search,x,h,grid=inputs(g,[q],1.)
    with ResidentExecution(device,precision=precision):
        ev=Evaluator(g,[Request((0,0),derivative,profile='kernel_power5')],kernel='w2',precision=precision,device=device,search=search)
        batch=ev.prepare_device(x,h,pair_capacity=1)
        batch.launch()
    batch.check()
    pointers=tuple(a.ptr for a in (batch.q,batch.h,batch.work_storage,batch.pairs,batch.values))
    for query in ([.1,.05],[9.,9.],[0.,0.],[0.,.6]):
        # Fixture/hash production is explicit validation, outside runtime guards.
        grid.update([query],[1.]);x.fill_(ev.api.vec(*query,0.))
        with AllocationPeak() as tracker:
            with ResidentExecution(device,precision=precision,allocations=True):
                batch.update_device(x,h);batch.launch()
            peak=tracker.snapshot()
        assert peak['allocation_count']==peak['peak_bytes']==0
        assert pointers==tuple(a.ptr for a in (batch.q,batch.h,batch.work_storage,batch.pairs,batch.values))
        batch.check();actual=float(batch.values.numpy()[0,0])
        truth=scalar_oracle(v.astype(float),np.asarray(query,dtype=precision).astype(float),256,differential=bool(derivative))
        assert abs(actual-truth)/(1+abs(truth))<=budget
        if query==[9.,9.]:assert actual==0


def test_power5_continuation_tail_certificate():
    # Whole elementary-function chart, not an invented geometry stress case.
    # Positive coefficient ratios and monotonic x**p*(-log(x)) bound the
    # omitted tail uniformly for 0<kappa<2/25 and its only seeds i=0,1,2.
    from math import log
    a=F(2,25)
    for count,limit in ((24,1e-12),(48,1e-32)):
        for i in range(3):
            term=F(1);pref=F(1)
            for j in range(i):pref*=a*F((26-j)*(2*j+1),2*(j+1)**2)
            for k in range(count):term*=a*F(2*i+1+2*k,2*(k+1))*F(27+k,i+1+k)
            ratio=a*max(F(1),F(2*i+1+2*count,2*(count+1)))*F(27+count,i+1+count)
            assert ratio<1
            bound=float(pref*term/(1-ratio))*(-log(float(a))+27/(count+.5))
            assert bound<limit



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-10)])
def test_power5_tail_line_charts(device,precision,budget):
    from warpSPHBoundaries.fluxbridge._triangle_power5 import functions
    from warpSPHBoundaries.validation.power5 import tail_line_oracle
    api=functions(precision);real=api.real

    @wp.kernel(module='unique',enable_backward=False)
    def evaluate(x:wp.array2d(dtype=real),out:wp.array(dtype=real)):
        i=wp.tid();out[i]=api.tail(x[i,0],x[i,1])

    # Cover the analytic near-closest/support-anchored chart transition and
    # ordinary support-clipped edge positions, not extreme mesh conditioning.
    cases=np.asarray([(fraction*np.sqrt(1-c*c),c) for c in (.5,.6,.8)
                      for fraction in (0.,.05,.25,.5,.9)],dtype=precision)
    values=wp.empty(len(cases),dtype=real,device=device)
    wp.launch(evaluate,len(cases),inputs=[wp.array(cases,dtype=real,device=device),values],device=device)
    for x,actual in zip(cases,values.numpy()):
        actual=float(actual)
        reference=tail_line_oracle(*x,70)
        refined=tail_line_oracle(*x,90)
        assert abs(reference-refined)<=abs(refined)*1e-13
        assert abs(actual-refined)<=abs(refined)*budget,(precision,x,actual,refined)


def test_power5_exact_tail_profile():
    from warpSPHBoundaries.fluxbridge._triangle_power5 import _tail_coefficients
    q=_tail_coefficients();_,mass=_coefficients()
    assert len(q)==28 and all(x>=0 for x in q)
    assert q[0]==q[1]==mass and all(x==0 for x in q[7:])
    # Exact derivative of Q in degree 26 equals -r*f, independently of
    # either line integration chart.
    f=tuple(F(comb(5,i)*5**i,comb(25,i)) if i<=5 else F(0) for i in range(26))
    rf=(F(0),)+tuple(F(i+1,26)*x for i,x in enumerate(f))
    assert tuple(27*(q[i+1]-q[i]) for i in range(27))==tuple(-x for x in rf)
