"""Automatic first-order material reverse AD on the native supplied-input VJP."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHBoundaries.native import ResistanceMaterial,AffineResistanceMaterial
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native material AD launched Warp')
def make(d,affine,precision='float64'):
    g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
    b=factory(g,[[np.eye(d)+.1]],np.arange((d+1)*d).reshape(1,d+1,d)*.01).prepare([[.2]*d,[.3]*d],1.,device=DEVICE,precision=precision)
    kw=dict(device=DEVICE,dtype=b.batch.values.dtype);u=torch.full((2,d),.7,**kw,requires_grad=True);m=torch.full((2,),.4,**kw,requires_grad=True)
    args=(u,m,torch.full((2,d,d),.2,**kw,requires_grad=True)) if affine else (u,m)
    return b,args
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('affine',[False,True])
def test_actual_material_gradcheck(monkeypatch,d,affine):
    monkeypatch.setattr(wp,'launch',reject);b,args=make(d,affine);assert torch.autograd.gradcheck(b.apply_autograd,args,eps=1e-6,atol=1e-7,rtol=1e-5)
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_multiple_forwards_backwards_own_outputs_and_first_order_guards(monkeypatch,d,affine,precision):
    monkeypatch.setattr(wp,'launch',reject);b,args=make(d,affine,precision);first=b.apply_autograd(*args);saved=[x.detach().clone() for x in first]
    second_args=tuple((a.detach()*.8).requires_grad_() for a in args);second=b.apply_autograd(*second_args)
    for a,want in zip(first,saved):torch.testing.assert_close(a,want,atol=0,rtol=0)
    bars=[torch.full_like(a,.2+i*.1) for i,a in enumerate(first)];objective=sum((a*load).sum() for a,load in zip(first,bars));actual=torch.autograd.grad(objective,args)
    if affine:fb,gb,rb,pb=bars
    else:fb,rb,pb=bars;gb=None
    want=b.apply_vjp_device(args[0].detach(),args[1].detach(),fb,rb,pb,args[2].detach() if affine else None,gradient_bar=gb)
    for a,w in zip(actual,[x for x in want if x is not None]):torch.testing.assert_close(a,w,atol=0,rtol=0)
    sum(a.sum() for a in second).backward();assert all(a.grad is not None and a.grad.isfinite().all() for a in second_args)
    with pytest.raises(NotImplementedError):torch.autograd.grad(sum(a.sum() for a in b.apply_autograd(*args)),args,create_graph=True)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(args[0],torch.ones_like(args[0]))
        with pytest.raises(NotImplementedError):b.apply_autograd(dual,*args[1:])
@pytest.mark.parametrize('affine',[False,True])
def test_semantic_field_and_query_mutation_is_rejected(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject)
    for which in ('coefficients','queries','facets'):
        b,args=make(2,affine);outputs=b.apply_autograd(*args)
        target=b.batch.owner.coefficients if which=='coefficients' else b.batch.evaluation_queries if which=='queries' else b.batch.evaluator.facets
        target.add_(.1)
        with pytest.raises(RuntimeError,match='modified by an inplace operation'):sum(x.sum() for x in outputs).backward()

@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('method,d,preparation',[('conditioned_boundary',2,'host'),('tet_quadrature',3,'host'),('tet_quadrature',3,'device')])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_ordinary_cache_autograd_directional_difference(monkeypatch,affine,method,d,preparation,precision):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
    b=factory(g,[[np.eye(d)]],np.zeros((1,d+1,d))).prepare([[.2]*d],1.,device=DEVICE,method=method,precision=precision,preparation=preparation)
    kw=dict(device=DEVICE,dtype=b.batch.values.dtype);u=torch.ones((1,d),**kw,requires_grad=True);mass=torch.full((1,),.4,**kw,requires_grad=True);L=torch.full((1,d,d),.1,**kw,requires_grad=True) if affine else None;args=(u,mass,L) if affine else (u,mass)
    outputs=b.apply_autograd(*args);loss=sum(value.square().sum() for value in outputs);grads=torch.autograd.grad(loss,args);direction=tuple(torch.full_like(a,.3) for a in args);dot=sum((g*v).sum() for g,v in zip(grads,direction));eps=1e-6 if precision=='float64' else .002;values=[]
    for sign in (1,-1):
        perturbed=tuple(a.detach()+sign*eps*v for a,v in zip(args,direction));values.append(sum(t.square().sum() for t in b.apply_device(*perturbed)))
    torch.testing.assert_close(dot,(values[0]-values[1])/(2*eps),atol=1e-8 if precision=='float64' else 1e-4,rtol=1e-7 if precision=='float64' else 1e-4)

@pytest.mark.parametrize('affine',[False,True])
def test_partial_input_grads_and_grad_outputs_requiring_grad(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,args=make(2,affine);partial=tuple(a if i==1 else a.detach() for i,a in enumerate(args));outputs=b.apply_autograd(*partial)
    loads=tuple(torch.ones_like(t,requires_grad=True) for t in outputs);massbar,=torch.autograd.grad(outputs,(args[1],),grad_outputs=loads);assert massbar.isfinite().all()
    assert all(load.grad is None for load in loads)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA automatic material backward graph')
@pytest.mark.parametrize('affine',[False,True])
def test_actual_automatic_backward_cuda_graph(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,args=make(2,affine)
    def action():
        for arg in args:arg.grad.zero_()
        outputs=b.apply_autograd(*args);sum(t.square().sum() for t in outputs).backward()
    sum(t.square().sum() for t in b.apply_autograd(*args)).backward();torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):action()
    with torch.no_grad():
        for arg in args:arg.mul_(.7)
    graph.replay();saved=[arg.grad.clone() for arg in args];action()
    for got,arg in zip(saved,args):torch.testing.assert_close(got,arg.grad,atol=0,rtol=0)
