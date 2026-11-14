"""Ordinary selected-dtype conditioned/prepared field transpose contracts."""
from functools import lru_cache
import importlib.util,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,monomials
from warpSPHBoundaries.fluxbridge.fields import FieldEvaluator as WarpField
from warpSPHBoundaries.native import FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ROUTES=[('conditioned_boundary',2,'host'),('tet_quadrature',3,'host'),('tet_quadrature',3,'device')]
def reject(*a,**kw):raise AssertionError('Native quadrature transpose used Warp or hot allocation/readback')
def budget(method,precision):return 1e-5 if precision=='float32' else 1e-10 if method=='conditioned_boundary' else 1e-12
@lru_cache(None)
def independent():
    spec=importlib.util.spec_from_file_location('_native_prepared_field_oracle',Path(__file__).parents[1]/'fluxbridge/test_prepared_fields.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@pytest.mark.parametrize('method,d,preparation',ROUTES)
@pytest.mark.parametrize('precision',['float64','float32'])
@pytest.mark.parametrize('degree',range(4))
def test_p0_p3_weighted_reference_transposes(monkeypatch,method,d,preparation,precision,degree):
    g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);field=PolynomialField.basis(g,degree);q=np.array([[.2]*d,[.3]*d]);h=[1.,.8];loads=np.random.default_rng(81).normal(size=(2,)+field.shape);vol=np.array([.4,.7]);tol=budget(method,precision)
    for kernel in ('w2','w4'):
        for derivative in ((),(0,1)):
            options=dict(method=method,preparation=preparation,precision=precision,device=DEVICE,kernel=kernel,derivative=derivative);ref=WarpField(field,**options).prepare(q,h);expected=ref.transpose(loads,vol)
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',reject);o=FieldEvaluator(field,**options);b=o.prepare(q,h);before=b.bytes;actual=b.transpose(loads,vol);assert b.bytes>before;np.testing.assert_allclose(actual,expected,atol=tol,rtol=tol)
                left=np.sum(b.numpy()*loads*vol[:,None]);right=np.sum(o.host_plan.coefficients*actual);assert abs(left-right)<tol*(1+abs(left));np.testing.assert_array_equal(b.transpose(loads,vol),actual)
@pytest.mark.parametrize('precision,tol',[('float64',1e-12),('float32',1e-5)])
@pytest.mark.parametrize('preparation',['host','device'])
@pytest.mark.parametrize('kernel',['w2','w6'])
@pytest.mark.parametrize('derivative',[(),(0,1)])
def test_prepared_degree_nine_independent_jets_and_bound_nan(monkeypatch,precision,tol,preparation,kernel,derivative):
    scale=.7;alphas=monomials(3,9);g=Geometry([np.vstack([np.zeros(3),2*np.eye(3)])*scale],3);field=PolynomialField(g,[dict(zip(alphas,np.eye(len(alphas))))]);expected=independent().frozen_weights(kernel,derivative)*np.array([scale**(sum(a)-len(derivative)) for a in alphas]);monkeypatch.setattr(wp,'launch',reject)
    o=FieldEvaluator(field,method='tet_quadrature',preparation=preparation,nodes=16,kernel=kernel,derivative=derivative,precision=precision,device=DEVICE);b=o.prepare([[.2*scale]*3],scale);loads=np.random.default_rng(6).normal(size=(1,len(alphas)));out=b.transpose(loads,[.7]);target=expected[None,:,None]*loads[:,None,:]*.7;np.testing.assert_allclose(out,target,atol=tol,rtol=tol)
    b.evaluation_queries.fill_(9.);assert np.isnan(b.transpose(np.zeros_like(loads),[0.])).all()
    b.evaluation_queries.copy_(torch.tensor([[.2*scale]*3],device=DEVICE,dtype=b.evaluation_queries.dtype));b.launch();np.testing.assert_array_equal(b.transpose(loads,[.7]),out)
@pytest.mark.parametrize('method,d,preparation',ROUTES)
def test_coefficient_directional_finite_difference(monkeypatch,method,d,preparation):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.basis(g,2),method=method,preparation=preparation,device=DEVICE);b=o.prepare(np.full((2,d),.2),[.8,1.]);rng=np.random.default_rng(18);loads=rng.normal(size=(2,o.components));vol=np.array([.4,.7]);bar=b.transpose(loads,vol);direction=rng.normal(size=o.coefficients.shape);base=o.coefficients.clone();eps=1e-6;values=[]
    for sign in (1,-1):o.coefficients.copy_(base+sign*eps*torch.tensor(direction,device=DEVICE));b.launch();values.append(np.sum(b.numpy()*loads*vol[:,None]))
    o.coefficients.copy_(base);assert abs((values[0]-values[1])/(2*eps)-np.sum(bar*direction))<1e-8
@pytest.mark.parametrize('method,d,preparation',ROUTES)
@pytest.mark.parametrize('precision',['float64','float32'])
def test_periodic_empty_tensor_shape_and_hot_storage(monkeypatch,method,d,preparation,precision):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.constant(g,[np.array([[1.,2.],[3.,4.]])]),method=method,preparation=preparation,precision=precision,device=DEVICE);q=np.array([[.2]*d,[4.2]*d]);b=o.prepare(q,.7,periods=(4.,)*d);loads=torch.ones((2,4),device=DEVICE,dtype=o.evaluator.dtype);vol=torch.ones(2,device=DEVICE,dtype=o.evaluator.dtype);out=b.transpose_device(loads,vol);expected=out.clone();assert b.transpose(np.ones((2,2,2)),1.).shape==(1,1,2,2)
    empty=o.prepare(np.empty((0,d)),np.empty(0));assert not empty.transpose(np.empty((0,2,2)),1.).any()
    with pytest.raises(ValueError):b.transpose(np.ones((2,2,2)),[-1.,1.])
    with pytest.raises(NotImplementedError):b.transpose_device(loads.clone().requires_grad_(),vol)
    with pytest.raises(ValueError):b.transpose_device(loads[:,0],vol)
    with monkeypatch.context() as guard:
        for name in ('empty','zeros','tensor','empty_like'):guard.setattr(torch,name,reject)
        guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject);b.transpose_device(loads,vol)
    torch.testing.assert_close(out,expected,atol=0,rtol=0)
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA quadrature coefficient transpose graph')
@pytest.mark.parametrize('method,d,preparation',ROUTES)
@pytest.mark.parametrize('precision',['float64','float32'])
def test_actual_mutable_load_and_volume_cuda_graph(monkeypatch,method,d,preparation,precision):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.basis(g,2),method=method,preparation=preparation,precision=precision,device=DEVICE);b=o.prepare(np.full((2,d),.2),1.);loads=torch.ones((2,o.components),device=DEVICE,dtype=o.evaluator.dtype);vol=torch.tensor([.4,.7],device=DEVICE,dtype=o.evaluator.dtype);out=b.transpose_device(loads,vol);expected=out.clone();saved=vol.clone();graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):b.launch();b.transpose_device(loads,vol)
    loads.mul_(2);out.fill_(123.);graph.replay();torch.testing.assert_close(out,expected*2,atol=0,rtol=0)
    vol.zero_();graph.replay();assert not out.any();vol.copy_(saved);loads.mul_(.5);graph.replay();torch.testing.assert_close(out,expected,atol=0,rtol=0)

def test_cold_execution_without_warp_or_core_imports():
    code='''import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.native import FieldEvaluator
import numpy as np
for method,d in [('conditioned_boundary',2),('tet_quadrature',3)]:
 for precision in ('float64','float32'):
  g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.basis(g,1),method=method,precision=precision);b=o.prepare([[.2]*d],1.);out=b.transpose(np.ones((1,o.components)),[.7]);assert np.isfinite(out).all()
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['WARPSPHBOUNDARIES_NATIVE_BUILD']='cpu';env['TORCH_EXTENSIONS_DIR']=env['TORCH_EXTENSIONS_DIR']+'-import';subprocess.run([sys.executable,'-c',code],env=env,check=True)
