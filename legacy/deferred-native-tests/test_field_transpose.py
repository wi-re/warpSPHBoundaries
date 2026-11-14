"""Analytic field coefficient transpose: original weighted/FEM contracts."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.fluxbridge.fields import FieldEvaluator as WarpField
from warpSPHBoundaries.native import FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native transpose used Warp or hot-path allocation/readback')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('degree',[0,1,2,3])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_weighted_fem_transpose_reference_and_dot_identity(monkeypatch,d,degree,precision,tol):
    g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);field=PolynomialField.basis(g,degree);q=np.array([[.2]*d,[.3]*d]);vol=np.array([.4,.7]);rng=np.random.default_rng(117);loads=rng.normal(size=(2,)+field.shape)
    for derivative in ((),(0,),(0,d-1)):
        for kernel in ('w2','w4'):
            ref=WarpField(field,derivative=derivative,kernel=kernel,precision=precision,device=DEVICE).prepare(q,1.);expected=ref.transpose(loads,vol)
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',reject);owner=FieldEvaluator(field,derivative=derivative,kernel=kernel,precision=precision,device=DEVICE);b=owner.prepare(q,1.);before=b.bytes;actual=b.transpose(loads,vol);assert b.bytes>before
                np.testing.assert_allclose(actual,expected,atol=tol,rtol=tol)
                left=np.sum(b.numpy().reshape(loads.shape)*loads*vol.reshape((-1,)+(1,)*len(field.shape)));right=np.sum(owner.host_plan.coefficients*actual.reshape(owner.host_plan.coefficients.shape));assert abs(left-right)<tol*(1+abs(left))
                snapshot=actual.copy();np.testing.assert_array_equal(b.transpose(loads,vol),snapshot)
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_degree_nine_mixed_trace_periodicity_and_locality(monkeypatch,d,precision,tol):
    g=Geometry([np.vstack([np.zeros(d),np.eye(d)]),np.vstack([np.ones(d)*2,np.ones(d)*2+np.eye(d)])],d);field=PolynomialField(g,[{(9,)+(0,)*(d-1):np.array([.2,-.3])},{(0,)*d:np.array([1.,3.])}]);q=np.vstack([np.full(d,.2),np.full(d,6.2),np.full(d,3.8)]);loads=np.array([[.2,-.3],[.7,.1],[0.,0.]]);vol=np.array([.4,.7,0.]);options=dict(periods=(6.,)*d)
    ref=WarpField(field,derivative=(0,d-1),precision=precision,device=DEVICE).prepare(q,.8,**options);expected=ref.transpose(loads,vol)
    monkeypatch.setattr(wp,'launch',reject);o=FieldEvaluator(field,derivative=(0,d-1),precision=precision,device=DEVICE);b=o.prepare(q,.8,**options);actual=b.transpose(loads,vol);np.testing.assert_allclose(actual,expected,atol=tol,rtol=tol);assert not actual[1].any()
    left=np.sum(b.numpy()*loads*vol[:,None]);right=np.sum(o.host_plan.coefficients*actual);assert abs(left-right)<tol*(1+abs(left))
@pytest.mark.parametrize('d',[2,3])
def test_independent_per_element_coefficient_finite_differences(monkeypatch,d):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);field=PolynomialField.basis(g,2);o=FieldEvaluator(field,device=DEVICE);b=o.prepare(np.full((2,d),.2),[.8,1.]);rng=np.random.default_rng(18);loads=rng.normal(size=(2,o.components));vol=np.array([.4,.7]);bar=b.transpose(loads,vol).reshape(o.coefficients.shape);direction=rng.normal(size=o.coefficients.shape);base=o.coefficients.clone();eps=1e-6
    results=[]
    for sign in (1,-1):
        o.coefficients.copy_(base+sign*eps*torch.tensor(direction,device=DEVICE));b.launch();results.append(np.sum(b.numpy()*loads*vol[:,None]))
    o.coefficients.copy_(base);assert abs((results[0]-results[1])/(2*eps)-np.sum(bar*direction))<1e-8

def test_host_validation_zero_empty_and_hot_tensor_storage(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([[[0,0],[2,0],[0,2]]],2);field=PolynomialField.constant(g,[[1.,2.]]);o=FieldEvaluator(field,device=DEVICE);b=o.prepare([[.2,.2],[5.,5.]],1.)
    with pytest.raises(ValueError):b.transpose([[np.nan,0],[0,0]],1.)
    with pytest.raises(ValueError):b.transpose([[1,2],[3,4]],[-1.,1.])
    with pytest.raises(NotImplementedError):b.transpose(torch.ones((2,2),requires_grad=True),1.)
    np.testing.assert_array_equal(b.transpose(np.zeros((2,2)),1.),0.)
    empty=o.prepare(np.empty((0,2)),np.empty(0));assert not empty.transpose(np.empty((0,2)),1.).any()
    loads=torch.ones((2,2),device=DEVICE,dtype=o.evaluator.dtype);vol=torch.ones(2,device=DEVICE,dtype=o.evaluator.dtype);result=b.transpose_device(loads,vol);pointer=result.data_ptr();expected=result.clone()
    with pytest.raises(ValueError):b.transpose_device(loads[:,0],vol)
    with pytest.raises(NotImplementedError):b.transpose_device(loads.clone().requires_grad_(),vol)
    with monkeypatch.context() as guard:
        for name in ('empty','tensor','zeros','empty_like'):guard.setattr(torch,name,reject)
        guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject);assert b.transpose_device(loads,vol).data_ptr()==pointer
    torch.testing.assert_close(result,expected,atol=0,rtol=0)
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA transpose replay')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_actual_cuda_transpose_graph_and_current_stream(monkeypatch,d,precision):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.basis(g,2),device=DEVICE,precision=precision);b=o.prepare(np.full((2,d),.2),1.);dtype=o.evaluator.dtype;loads=torch.ones((2,o.components),device=DEVICE,dtype=dtype);vol=torch.tensor([.4,.7],device=DEVICE,dtype=dtype);out=b.transpose_device(loads,vol);expected=out.clone();graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):b.launch();b.transpose_device(loads,vol)
    loads.mul_(2);out.fill_(123.);graph.replay();torch.testing.assert_close(out,expected*2,atol=0,rtol=0)
    stream=torch.cuda.Stream();torch.cuda.current_stream().synchronize()
    with torch.cuda.stream(stream):loads.zero_();b.transpose_device(loads,vol)
    stream.synchronize();assert not out.any()

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Bare CUDA device validation')
def test_bare_cuda_uses_owned_indexed_cache_device(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([[[0,0],[2,0],[0,2]]],2);o=FieldEvaluator(PolynomialField.constant(g,[1.]),device='cuda');b=o.prepare([[.2,.2]],1.)
    loads=torch.ones((1,1),device=b.values.device,dtype=b.values.dtype);vol=torch.ones(1,device=b.values.device,dtype=b.values.dtype)
    out=b.transpose_device(loads,vol);assert out.device==b.values.device and out.sum()>0
    np.testing.assert_allclose(b.transpose([[1.]],[1.]),out.cpu().numpy().reshape(1,1),atol=0,rtol=0)

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_surface_measure_scaling_and_disconnected_traces(monkeypatch,precision,tol):
    shift=np.array([8.,9.,10.]);tri=np.array([[0.,0.,0.],[1.,0.,.1],[0.,1.,.2]])
    g=Geometry([tri+shift,tri+shift+[2.,2.,.1]],3,measure='surface');field=PolynomialField(g,[{(0,0,0):np.array([1.,2.]),(2,0,0):np.array([.2,-.4])},{(0,0,0):np.array([3.,-1.])}]);q=np.array([[.2,.2,.3],[.4,.1,.2]])+shift;h=[.6,.9];loads=np.array([[.3,-.1],[.6,.7]]);vol=np.array([.2,.8])
    ref=WarpField(field,derivative=(0,2),kernel='w4',precision=precision,device=DEVICE).prepare(q,h,exhaustive=True);expected=ref.transpose(loads,vol)
    monkeypatch.setattr(wp,'launch',reject);o=FieldEvaluator(field,derivative=(0,2),kernel='w4',precision=precision,device=DEVICE);b=o.prepare(q,h,exhaustive=True);actual=b.transpose(loads,vol);np.testing.assert_allclose(actual,expected,atol=tol,rtol=tol);assert not actual[1].any()
    left=np.sum(b.numpy()*loads*vol[:,None]);right=np.sum(o.host_plan.coefficients*actual);assert abs(left-right)<tol*(1+abs(left))

@pytest.mark.parametrize('shape',[(),(2,2)])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_scalar_and_tensor_codomain_shapes(monkeypatch,shape,precision,tol):
    g=Geometry([[[0,0],[2,0],[0,2]]],2);value=(np.arange(int(np.prod(shape)))+1.).reshape(shape)/5;field=PolynomialField(g,[{(0,0):value,(2,0):value*.2}]);q=[[.2,.2],[.3,.1]];h=[.6,.8];loads=np.random.default_rng(27).normal(size=(2,)+shape);vol=np.array([.4,.7]);expected=WarpField(field,precision=precision,device=DEVICE).prepare(q,h).transpose(loads,vol)
    monkeypatch.setattr(wp,'launch',reject);o=FieldEvaluator(field,precision=precision,device=DEVICE);b=o.prepare(q,h);actual=b.transpose(loads,vol);assert actual.shape==(1,len(o.alphas))+shape;np.testing.assert_allclose(actual,expected,atol=tol,rtol=tol)
    left=np.sum(b.numpy().reshape((2,)+shape)*loads*vol.reshape((2,)+(1,)*len(shape)));right=np.sum(o.host_plan.coefficients*actual.reshape(o.host_plan.coefficients.shape));assert abs(left-right)<tol*(1+abs(left))
