"""Physical polygon Laplacian products and pre-narrowing coverage activity."""
import gc,os
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native.polygon import PolygonEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
POINTS=np.array([[-.5,-.4],[.5,-.4],[.5,.4],[-.5,.4]])
Q=np.array([[.4,.08],[-.39,.1],[.36,.31],[0,0],[.8,.8],[.5,.1],[-.5,-.4],[.65,.1]])


def make(kernel='w2',precision='float64',solid='inside',points=POINTS,holes=(),q=Q,h=None,capacity=None,activity=True):
    e=PolygonEvaluator(points,holes=holes,solid=solid,backend='native',device=DEVICE,precision=precision,kernel=kernel,bundle='wcsph',laplacian_activity=activity)
    x=torch.tensor(q,device=DEVICE,dtype=e.dtype)
    r=torch.full((len(x),),.35,device=DEVICE,dtype=e.dtype) if h is None else torch.tensor(h,device=DEVICE,dtype=e.dtype)
    s=e.simulation(len(x),len(x)*len(e.geometry.elements) if capacity is None else capacity).update(x,r)
    return s,x,r


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('solid',['inside','outside'])
def test_query_support_products_and_activity(precision,kernel,solid):
    from warpSPHBoundaries.fluxbridge._solid_code import polynomial,normalizer
    s,x,h=make(kernel,precision,solid);s.check();jac=s.laplacian_jacobian().clone()
    # Guard metadata is raw boundary flux, with no h^-2 scaling or output cast.
    torch.testing.assert_close(s.laplacian_activity()*normalizer(2,polynomial(kernel))/h.double().square(),s.aggregate[6].double(),atol=3e-6 if precision=='float32' else 1e-12,rtol=2e-7 if precision=='float32' else 2e-12)
    ordinary,_,_=make(kernel,precision,solid,activity=False);ordinary.check()
    torch.testing.assert_close(s.aggregate,ordinary.aggregate,atol=0,rtol=0)
    with pytest.raises(ValueError,match='Enable'):ordinary.laplacian_activity()
    control,xx,hh=make(kernel,'float64',solid,q=x.cpu().double().numpy(),h=h.cpu().double().numpy());eps=2e-6
    for k in range(3):
        xp,xm=xx.clone(),xx.clone();hp,hm=hh.clone(),hh.clone()
        if k<2:xp[:,k]+=eps;xm[:,k]-=eps
        else:hp+=eps;hm-=eps
        control.update(xp,hp);control.check();plus=control.aggregate[6].clone()
        control.update(xm,hm);control.check();minus=control.aggregate[6].clone()
        torch.testing.assert_close(jac[:,k].double(),(plus-minus)/(2*eps),atol=3e-4 if precision=='float32' else 3e-6,rtol=2e-5 if precision=='float32' else 3e-6)
    rng=np.random.default_rng(337)
    cot=torch.tensor(rng.normal(size=len(x)),device=DEVICE,dtype=x.dtype)
    dx=torch.tensor(rng.normal(size=x.shape),device=DEVICE,dtype=x.dtype)
    dh=torch.tensor(rng.normal(size=h.shape),device=DEVICE,dtype=x.dtype)
    v=s.laplacian_vjp(cot);vx,vh=v.positions.clone(),v.supports.clone()
    tangent=s.laplacian_jvp(dx,dh).clone()
    tol=2e-4 if precision=='float32' else 3e-12
    torch.testing.assert_close((tangent*cot).sum(),(vx*dx).sum()+(vh*dh).sum(),atol=tol,rtol=tol)
    torch.testing.assert_close(tangent,(jac*torch.cat((dx,dh[:,None]),dim=1)).sum(1),atol=3*torch.finfo(x.dtype).eps,rtol=3*torch.finfo(x.dtype).eps)
    # Activity opt-in also composes with the previously qualified W companion.
    assert s.moment_jacobian().shape==(6,len(x),3)


@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_concave_hole_complement_and_units(kernel,precision):
    points=np.array([[-.5,-.4],[.5,-.4],[.5,.4],[0,.4],[0,.1],[-.5,.1]])
    hole=np.array([[.1,-.2],[.3,-.2],[.3,0],[.1,0]])
    s,x,h=make(kernel,precision,points=points,holes=(hole,));s.check();jac=s.laplacian_jacobian().clone()
    other,_,_=make(kernel,precision,'outside',points=points,holes=(hole,));other.check()
    tol=3e-3 if precision=='float32' else 1e-8
    torch.testing.assert_close(jac+other.laplacian_jacobian(),torch.zeros_like(jac),atol=tol,rtol=tol)
    length=3.2
    scaled,_,_=make(kernel,precision,points=points*length,holes=(hole*length,),q=Q*length,h=np.full(len(Q),.35*length));scaled.check()
    torch.testing.assert_close(scaled.aggregate[6]*length**2,s.aggregate[6],atol=tol,rtol=tol)
    torch.testing.assert_close(scaled.laplacian_jacobian()*length**3,jac,atol=tol,rtol=tol)
    control,xx,hh=make(kernel,'float64',points=points,holes=(hole,),q=x.double().cpu().numpy(),h=h.double().cpu().numpy())
    d=xx.new_tensor([.023,-.017]);eps=2e-5
    control.update(xx+eps*d,hh*(1+eps*.03));control.check();a=control.aggregate[6].clone()
    control.update(xx-eps*d,hh*(1-eps*.03));control.check();b=control.aggregate[6].clone()
    target=(jac[:,:2].double()*d).sum(1)+jac[:,2].double()*hh*.03
    torch.testing.assert_close(target,(a-b)/(2*eps),atol=5e-4 if precision=='float32' else 2e-6,rtol=3e-5 if precision=='float32' else 3e-6)


def test_guard_survives_physical_output_underflow():
    # A deliberately tiny physical integral tests guard handling, not FP32 accuracy.
    length=1e24
    s,x,h=make(precision='float32',points=POINTS*length,q=Q[:1]*length,h=[.35*length]);s.check()
    assert s.aggregate[6,0]==0
    assert s.laplacian_activity().dtype==s.evaluator.dtype and s.laplacian_activity()[0]!=0


def test_status_aliases_budget_empty_and_warmed_storage(monkeypatch):
    import warpSPHBoundaries.native.polygon as module
    s,x,h=make(capacity=0)
    with pytest.raises(OverflowError):s.check()
    cot=torch.ones_like(h);dx=torch.ones_like(x);dh=torch.ones_like(h)
    assert not s.laplacian_activity().any() and not s.laplacian_jacobian().any()
    assert not s.laplacian_jvp(dx,dh).any() and not s.laplacian_vjp(cot).positions.any()
    s,x,h=make();s.check();jac=s.laplacian_jacobian().clone();s.laplacian_jvp(dx,dh);v=s.laplacian_vjp(cot)
    with pytest.raises(ValueError,match='alias'):s.laplacian_vjp(s._laplacian_buffers[-1])
    with pytest.raises(ValueError,match='alias'):s.laplacian_jvp(v.positions,dh)
    with pytest.raises(NotImplementedError):s.laplacian_vjp(cot.requires_grad_())
    cot=cot.detach();original=h.clone();h[0]=-1;s.update(x,h)
    with pytest.raises(ValueError):s.check()
    assert not s.laplacian_activity().any() and not s.laplacian_jacobian().any()
    h.copy_(original);s.update(x,h);s.check();torch.testing.assert_close(s.laplacian_jacobian(),jac,atol=0,rtol=0)
    def forbidden(*a,**k):raise AssertionError('warmed products allocated or read back')
    with monkeypatch.context() as m:
        for name in ('empty','empty_like','zeros'):m.setattr(torch,name,forbidden)
        m.setattr(torch.Tensor,'item',forbidden);m.setattr(torch.Tensor,'cpu',forbidden)
        s.laplacian_jvp(dx,dh);s.laplacian_vjp(cot);s.laplacian_activity()
    cold,_,_=make()
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',cold.array_bytes)
        with pytest.raises(ValueError,match='budget|GiB'):cold.laplacian_jacobian()
        assert not hasattr(cold,'_laplacian_buffers')
    lean=PolygonEvaluator(POINTS,backend='native',device=DEVICE).simulation(len(x),4*len(x)).update(x,h)
    with pytest.raises(ValueError,match='wcsph'):lean.laplacian_jacobian()
    with pytest.raises(ValueError,match='wcsph'):PolygonEvaluator(POINTS,backend='native',device=DEVICE,laplacian_activity=True)
    fresh=PolygonEvaluator(POINTS,backend='native',device=DEVICE,bundle='wcsph',laplacian_activity=True).simulation(0,0)
    with pytest.raises(RuntimeError):fresh.laplacian_jacobian()
    with pytest.raises(RuntimeError):fresh.laplacian_activity()
    empty,xx,hh=make(q=np.empty((0,2)));assert empty.check()==0
    assert empty.laplacian_jacobian().shape==(0,3) and empty.laplacian_jvp(xx,hh).shape==(0,)
    assert empty.laplacian_activity().shape==(0,)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA capture and stream qualification')
@pytest.mark.parametrize('precision',['float32','float64'])
def test_capture_changed_inputs_failure_recovery_and_stream(precision):
    s,x,h=make(precision=precision,q=[[0,0]],h=[.1],capacity=1);s.check()
    cot=h.new_ones(1);dx=torch.ones_like(x);dh=torch.ones_like(h)
    s.laplacian_jvp(dx,dh);s.laplacian_vjp(cot)
    graph=torch.cuda.CUDAGraph();enabled=gc.isenabled();gc.disable()
    try:
        with torch.cuda.graph(graph):
            s.update(x,h);v=s.laplacian_vjp(cot);t=s.laplacian_jvp(dx,dh);activity=s.laplacian_activity()
    finally:
        if enabled:gc.enable()
    x.copy_(x.new_tensor([[.4,0]]));h.fill_(.25);graph.replay();s.check()
    other,xx,hh=make(precision=precision,q=x.cpu().numpy(),h=h.cpu().numpy());other.check()
    torch.testing.assert_close(t,other.laplacian_jvp(dx,dh),atol=0,rtol=0)
    torch.testing.assert_close(activity,other.laplacian_activity(),atol=0,rtol=0)
    result=other.laplacian_vjp(cot);torch.testing.assert_close(v.positions,result.positions,atol=0,rtol=0)
    snapshot=t.clone();x.zero_();h.fill_(1);graph.replay()
    with pytest.raises(OverflowError):s.check()
    assert not t.any() and not v.positions.any() and not activity.any()
    x.copy_(x.new_tensor([[.4,0]]));h.fill_(.25);graph.replay();s.check();torch.testing.assert_close(t,snapshot,atol=0,rtol=0)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        other,xx,hh=make(precision=precision,q=[[.4,0]],h=[.25]);other.check();result=other.laplacian_jvp(dx,dh)
    stream.synchronize();torch.testing.assert_close(result,snapshot,atol=0,rtol=0)


@pytest.mark.parametrize('precision',['float32','float64'])
def test_extended_bundle_composes_activity_and_products(precision):
    s,x,h=make(precision=precision);s.check()
    e=PolygonEvaluator(POINTS,backend='native',device=DEVICE,bundle='wcsph_extended',precision=precision,laplacian_activity=True)
    extended=e.simulation(len(x),4*len(x)).update(x,h);extended.check()
    torch.testing.assert_close(extended.aggregate[:7],s.aggregate,atol=0,rtol=0)
    torch.testing.assert_close(extended.laplacian_activity(),s.laplacian_activity(),atol=0,rtol=0)
    torch.testing.assert_close(extended.laplacian_jacobian(),s.laplacian_jacobian(),atol=0,rtol=0)
    torch.testing.assert_close(extended.moment_jacobian(),s.moment_jacobian(),atol=0,rtol=0)
