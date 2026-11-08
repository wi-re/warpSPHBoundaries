"""Density automatic AD against independent finite differences and explicit VJP."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native import SolidEvaluator,PolygonEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native density automatic AD launched Warp')
def make(d,precision='float64',kernel='w2'):
    e=SolidEvaluator([np.vstack([np.zeros(d),2*np.eye(d)])],device=DEVICE,precision=precision,kernel=kernel,bundle='lean');step=e.simulation(2,16,periods=(6.,)*d)
    x=torch.full((2,d),.2,device=DEVICE,dtype=e.dtype);x[1,0]+=6;x.requires_grad_();h=torch.full((2,),.7,device=DEVICE,dtype=e.dtype,requires_grad=True)
    return step,x,h
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('kernel',['w2','w4'])
def test_query_support_gradcheck(monkeypatch,d,kernel):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(d,kernel=kernel);assert torch.autograd.gradcheck(step.density_autograd,(x,h),eps=1e-6,atol=1e-7,rtol=1e-5)
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_interleaved_forward_ownership_and_vjp(monkeypatch,d,precision):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(d,precision);out=step.density_autograd(x,h);saved=out.detach().clone();x2=(x.detach()+.04).requires_grad_();h2=(h.detach()*.8).requires_grad_();other=step.density_autograd(x2,h2);torch.testing.assert_close(out,saved,atol=0,rtol=0)
    bar=torch.tensor([.4,.7],device=DEVICE,dtype=x.dtype);actual=torch.autograd.grad(out,(x,h),bar);step.update(x.detach(),h.detach());want=step.density_vjp(bar)
    for a,w in zip(actual,want):torch.testing.assert_close(a,w,atol=0,rtol=0)
    other.sum().backward();assert x2.grad.isfinite().all() and h2.grad.isfinite().all()
    with pytest.raises(NotImplementedError):torch.autograd.grad(step.density_autograd(x,h).sum(),(x,h),create_graph=True)
@pytest.mark.parametrize('what',['queries','supports','geometry'])
def test_input_version_checks(monkeypatch,what):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(2);out=step.density_autograd(x,h)
    with torch.no_grad():(x if what=='queries' else h if what=='supports' else step.evaluator.data).add_(.1)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):out.sum().backward()
def test_guards_empty_and_status(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(2)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(x,torch.ones_like(x))
        with pytest.raises(NotImplementedError):step.density_autograd(dual,h)
    for bundle in ('density','pressure'):
        e=SolidEvaluator([[[0,0],[2,0],[0,2]]],bundle=bundle,device=DEVICE);s=e.simulation(2,16)
        with pytest.raises(ValueError):s.density_autograd(x,h)
    x0=torch.empty((0,2),device=DEVICE,dtype=x.dtype,requires_grad=True);h0=torch.empty((0,),device=DEVICE,dtype=x.dtype,requires_grad=True);empty=step.evaluator.simulation(0,0);g=torch.autograd.grad(empty.density_autograd(x0,h0).sum(),(x0,h0));assert all(a.numel()==0 for a in g)
    bad=-h.detach().clone().requires_grad_();value=step.density_autograd(x,bad);grads=torch.autograd.grad(value.sum(),(x,bad));assert not value.any() and all(not a.any() for a in grads)
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA density automatic backward graph')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_actual_density_backward_cuda_graph(monkeypatch,d,precision):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(d,precision);step.density_autograd(x,h).square().sum().backward();torch.cuda.synchronize()
    def action():x.grad.zero_();h.grad.zero_();step.density_autograd(x,h).square().sum().backward()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):action()
    with torch.no_grad():x.add_(.02);h.mul_(.9)
    graph.replay();saved=(x.grad.clone(),h.grad.clone());action()
    for a,want in zip(saved,(x.grad,h.grad)):torch.testing.assert_close(a,want,atol=0,rtol=0)

@pytest.mark.parametrize('solid',['inside','outside'])
@pytest.mark.parametrize('precision',['float64','float32'])
@pytest.mark.parametrize('kernel',['w2','w4'])
def test_compact_polygon_density_autograd(monkeypatch,solid,precision,kernel):
    monkeypatch.setattr(wp,'launch',reject);e=PolygonEvaluator.box([0,0],[2,2],solid=solid,device=DEVICE,precision=precision,kernel=kernel);step=e.simulation(2,8);x=torch.tensor([[.2,.3],[1.,1.]],device=DEVICE,dtype=e.dtype,requires_grad=True);h=torch.full((2,),.7,device=DEVICE,dtype=e.dtype,requires_grad=True)
    if precision=='float64':assert torch.autograd.gradcheck(step.density_autograd,(x,h),eps=1e-6,atol=1e-7,rtol=1e-5)
    out=step.density_autograd(x,h);bar=torch.tensor([.3,.7],device=DEVICE,dtype=e.dtype);got=torch.autograd.grad(out,(x,h),bar);step.update(x.detach(),h.detach());want=step.density_vjp(bar)
    for a,b in zip(got,want):torch.testing.assert_close(a,b,atol=0,rtol=0)

def test_backward_does_not_rerun_primal_search_or_integration(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(2);value=step.density_autograd(x,h)
    monkeypatch.setattr(step,'update',reject);value.sum().backward();assert x.grad.isfinite().all() and h.grad.isfinite().all()

def test_saved_status_is_independent_of_later_failed_updates(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(2);out=step.density_autograd(x,h);step.update(x.detach(),h.detach());want=step.density_vjp(torch.ones_like(h));expected=tuple(a.clone() for a in want)
    step.update(x.detach(),-h.detach());got=torch.autograd.grad(out.sum(),(x,h))
    for actual,target in zip(got,expected):torch.testing.assert_close(actual,target,atol=0,rtol=0)

def test_snapshot_budget_guard(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);step,x,h=make(2)
    import warpSPHBoundaries.native.search as search
    monkeypatch.setattr(search,'MAX_BYTES',step.array_bytes)
    with pytest.raises(ValueError,match='snapshot budget'):step.density_autograd(x,h)
