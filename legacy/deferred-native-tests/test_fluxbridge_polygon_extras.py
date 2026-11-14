"""Compact first-moment/cover products: independent differences and lifecycle."""
import gc,os
from contextlib import contextmanager
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native.polygon import PolygonEvaluator

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
POINTS=np.array([[-.5,-.4],[.5,-.4],[.5,.4],[-.5,.4]])
Q=np.array([[.4,.08],[-.39,.1],[.36,.31],[0,0],[.8,.8],[.5,.1],[-.5,-.4],[.65,.1]])


def make(kernel='w2',precision='float64',solid='inside',points=POINTS,holes=(),q=Q,h=None,capacity=None,cover_mode='area'):
    e=PolygonEvaluator(points,holes=holes,solid=solid,backend='native',device=DEVICE,precision=precision,kernel=kernel,bundle='wcsph_extended',cover_mode=cover_mode)
    x=torch.tensor(q,device=DEVICE,dtype=e.dtype)
    r=torch.full((len(x),),.35,device=DEVICE,dtype=e.dtype) if h is None else torch.tensor(h,device=DEVICE,dtype=e.dtype)
    s=e.simulation(len(x),len(x)*len(e.geometry.elements) if capacity is None else capacity).update(x,r)
    return s,x,r


@pytest.mark.parametrize('cover_mode',['area','gradient'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('solid',['inside','outside'])
def test_query_support_jacobian_and_transposes(precision,kernel,solid,cover_mode):
    s,x,h=make(kernel,precision,solid,cover_mode=cover_mode);s.check();jac=s.extra_jacobian().clone()
    control,xx,hh=make(kernel,'float64',solid,q=x.cpu().double().numpy(),h=h.cpu().double().numpy(),cover_mode=cover_mode)
    eps=2e-6
    for k in range(3):
        xp,xm=xx.clone(),xx.clone();hp,hm=hh.clone(),hh.clone()
        if k<2:xp[:,k]+=eps;xm[:,k]-=eps
        else:hp+=eps;hm-=eps
        control.update(xp,hp);control.check();plus=control.aggregate[7:11].clone()
        control.update(xm,hm);control.check();minus=control.aggregate[7:11].clone()
        torch.testing.assert_close(jac[:,:,k].double(),(plus-minus)/(2*eps),atol=2e-4 if precision=='float32' else 3e-6,rtol=2e-5 if precision=='float32' else 3e-6)
    rng=np.random.default_rng(835)
    cot=torch.tensor(rng.normal(size=(4,len(x))),device=DEVICE,dtype=x.dtype)
    dx=torch.tensor(rng.normal(size=x.shape),device=DEVICE,dtype=x.dtype)
    dh=torch.tensor(rng.normal(size=h.shape),device=DEVICE,dtype=x.dtype)
    v=s.extra_vjp(cot);vx,vh=v.positions.clone(),v.supports.clone()
    tangent=s.extra_jvp(dx,dh).clone()
    tol=3e-5 if precision=='float32' else 2e-12
    torch.testing.assert_close((tangent*cot).sum(),(vx*dx).sum()+(vh*dh).sum(),atol=tol,rtol=tol)
    torch.testing.assert_close(tangent,(jac*torch.cat((dx,dh[:,None]),dim=1)[None]).sum(2),atol=3*torch.finfo(x.dtype).eps,rtol=3*torch.finfo(x.dtype).eps)
    # The first-moment query identity reuses the independently qualified W values.
    cov=torch.stack((s.aggregate[3],s.aggregate[4],s.aggregate[4],s.aggregate[5])).reshape(2,2,len(x)).permute(0,2,1)
    expected=cov-s.aggregate[0,:,None]*torch.eye(2,device=DEVICE,dtype=x.dtype)[:,None,:]
    torch.testing.assert_close(jac[:2,:,:2],expected,atol=tol,rtol=tol)


@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_concave_hole_complement_and_physical_scaling(kernel,precision):
    points=np.array([[-.5,-.4],[.5,-.4],[.5,.4],[0,.4],[0,.1],[-.5,.1]])
    hole=np.array([[.1,-.2],[.3,-.2],[.3,0],[.1,0]])
    s,x,h=make(kernel,precision,points=points,holes=(hole,));s.check();jac=s.extra_jacobian().clone()
    other,_,_=make(kernel,precision,'outside',points=points,holes=(hole,));other.check()
    tol=1e-4 if precision=='float32' else 2e-10
    torch.testing.assert_close(jac+other.extra_jacobian(),torch.zeros_like(jac),atol=tol,rtol=tol)
    length=3.2
    scaled,_,_=make(kernel,precision,points=points*length,holes=(hole*length,),q=Q*length,h=np.full(len(Q),.35*length));scaled.check()
    powers=x.new_tensor([0,0,-1,-1])[:,None,None]
    torch.testing.assert_close(scaled.extra_jacobian()*length**powers,jac,atol=tol,rtol=tol)
    # Independent directional differences for non-box geometry too.
    control,xx,hh=make(kernel,'float64',points=points,holes=(hole,),q=x.double().cpu().numpy(),h=h.double().cpu().numpy())
    d=xx.new_tensor([.023,-.017]);eps=2e-5
    control.update(xx+eps*d,hh*(1+eps*.03));control.check();a=control.aggregate[7:11].clone()
    control.update(xx-eps*d,hh*(1-eps*.03));control.check();b=control.aggregate[7:11].clone()
    target=(jac[:,:,:2].double()*d).sum(2)+jac[:,:,2].double()*hh*.03
    torch.testing.assert_close(target,(a-b)/(2*eps),atol=2e-5 if precision=='float32' else 3e-7,rtol=3e-5 if precision=='float32' else 3e-6)


def test_status_recovery_aliases_budget_empty_and_warm_buffers(monkeypatch):
    import warpSPHBoundaries.native.polygon as module
    s,x,h=make(capacity=0)
    with pytest.raises(OverflowError):s.check()
    cot=x.new_ones((4,len(x)));dx=torch.ones_like(x);dh=torch.ones_like(h)
    assert not s.extra_jacobian().any() and not s.extra_jvp(dx,dh).any()
    assert not s.extra_vjp(cot).positions.any()
    s,x,h=make();s.check();expected=s.extra_jacobian().clone();v=s.extra_vjp(cot);s.extra_jvp(dx,dh)
    with pytest.raises(ValueError,match='alias'):s.extra_vjp(s._extra_buffers[1][:4])
    with pytest.raises(ValueError,match='alias'):s.extra_jvp(s._extra_buffers[3].flatten()[:2*len(x)].reshape(-1,2),dh)
    with pytest.raises(NotImplementedError):s.extra_vjp(cot.requires_grad_())
    cot=cot.detach()
    original=h.clone();h[0]=-1;s.update(x,h)
    with pytest.raises(ValueError):s.check()
    assert not s.extra_jacobian().any()
    h.copy_(original);s.update(x,h);s.check();torch.testing.assert_close(s.extra_jacobian(),expected,atol=0,rtol=0)
    def forbidden(*a,**k):raise AssertionError('warmed products allocated/read back')
    with monkeypatch.context() as m:
        for name in ('empty','empty_like','zeros'):m.setattr(torch,name,forbidden)
        m.setattr(torch.Tensor,'item',forbidden);m.setattr(torch.Tensor,'cpu',forbidden)
        s.extra_vjp(cot);s.extra_jvp(dx,dh)
    cold,_,_=make()
    with monkeypatch.context() as m:
        m.setattr(module,'MAX_BYTES',cold.array_bytes)
        with pytest.raises(ValueError,match='budget|GiB'):cold.extra_jacobian()
        assert not hasattr(cold,'_extra_buffers')
    small=PolygonEvaluator(POINTS,backend='native',device=DEVICE,bundle='pressure').simulation(len(x),4*len(x)).update(x,h)
    with pytest.raises(ValueError,match='wcsph_extended'):small.extra_jacobian()
    fresh=PolygonEvaluator(POINTS,backend='native',device=DEVICE).simulation(0,0)
    with pytest.raises(RuntimeError):fresh.extra_jacobian()
    empty,xx,hh=make(q=np.empty((0,2)))
    assert empty.check()==0 and empty.extra_jacobian().shape==(4,0,3)
    assert empty.extra_jvp(xx,hh).shape==(4,0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay and streams')
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('cover_mode',['area','gradient'])
def test_capture_changed_queries_support_overflow_recovery_and_stream(precision,cover_mode):
    s,x,h=make(cover_mode=cover_mode,precision=precision,q=[[0,0]],h=[.1],capacity=1);s.check()
    cot=x.new_ones((4,1));dx=x.new_ones((1,2));dh=h.new_ones(1)
    s.extra_vjp(cot);s.extra_jvp(dx,dh)
    graph=torch.cuda.CUDAGraph();enabled=gc.isenabled();gc.disable()
    try:
        with torch.cuda.graph(graph):
            s.update(x,h);v=s.extra_vjp(cot);t=s.extra_jvp(dx,dh)
    finally:
        if enabled:gc.enable()
    x.copy_(x.new_tensor([[.4,0]]));h.fill_(.25);graph.replay();s.check()
    expected,xx,hh=make(cover_mode=cover_mode,precision=precision,q=x.cpu().numpy(),h=h.cpu().numpy());expected.check()
    torch.testing.assert_close(t,expected.extra_jvp(dx,dh),atol=0,rtol=0)
    b=expected.extra_vjp(cot);torch.testing.assert_close(v.positions,b.positions,atol=0,rtol=0)
    snapshot=t.clone();x.zero_();h.fill_(1);graph.replay()
    with pytest.raises(OverflowError):s.check()
    assert not t.any() and not v.positions.any() and not v.supports.any()
    x.copy_(x.new_tensor([[.4,0]]));h.fill_(.25);graph.replay();s.check();torch.testing.assert_close(t,snapshot,atol=0,rtol=0)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        other,xx,hh=make(cover_mode=cover_mode,precision=precision,q=[[.4,0]],h=[.25]);other.check();result=other.extra_jvp(dx,dh)
    stream.synchronize();torch.testing.assert_close(result,snapshot,atol=0,rtol=0)


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('length',[1e-18,1e24])
def test_normalized_cone_gradient_avoids_area_rescaling_range_loss(precision,length):
    base,x,h=make(precision=precision,cover_mode='gradient');base.check()
    scaled,_,_=make(precision=precision,cover_mode='gradient',points=POINTS*length,q=Q*length,h=np.full(len(Q),.35*length));scaled.check()
    assert torch.isfinite(scaled.aggregate).all()
    tol=3e-5 if precision=='float32' else 2e-10
    torch.testing.assert_close(scaled.aggregate[9:11].double()*length,base.aggregate[9:11].double(),atol=tol,rtol=tol)
    torch.testing.assert_close(scaled.aggregate[7:9].double()/length,base.aggregate[7:9].double(),atol=tol,rtol=tol)
    # The normalized cone derivative is the old cone gradient, without h^2/h^3.
    ordinary,_,_=make(precision=precision)
    import math
    torch.testing.assert_close(base.aggregate[9:11],-3/math.pi*ordinary.aggregate[9:11]/h[None]/h[None]/h[None],atol=tol,rtol=tol)
    with pytest.raises(ValueError,match='cover_mode'):
        PolygonEvaluator(POINTS,backend='native',device=DEVICE,cover_mode='gradient')
