"""Native coefficient transpose of unreduced query/element moments."""
import os,subprocess,sys
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.native import FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ROUTES=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
def reject(*a,**kw):raise AssertionError('Warp launch or hot-path allocation/readback')
def setup(route,degree=2,derivative=(),periodic=False):
    method,d,precision,preparation=route
    simplex=np.vstack((np.zeros(d),2*np.eye(d)))
    g=Geometry([simplex,simplex+.1,simplex+5.],d)
    o=FieldEvaluator(PolynomialField.basis(g,degree),method=method,preparation=preparation,precision=precision,derivative=derivative,device=DEVICE,kernel='w4')
    q=np.array([[.2]*d,[.3]*d,[4.2 if periodic else 9.]*d]);h=np.array([.7,.9,.7]);b=o.prepare(q,h,periods=(4.,)*d if periodic else None)
    return o,b
@pytest.mark.parametrize('route',ROUTES)
@pytest.mark.parametrize('degree',[0,1,3])
def test_pair_fem_dot_and_query_restriction(monkeypatch,route,degree):
    monkeypatch.setattr(wp,'launch',reject);o,b=setup(route,degree,derivative=(0,1),periodic=True);tol=1e-5 if o.evaluator.dtype==torch.float32 else 1e-10
    loads=np.random.default_rng(93).normal(size=(b.count,o.components));bar=b.pair_transpose(loads);coeff=o.host_plan.coefficients
    left=float(np.sum(b.pairs.cpu().numpy().astype(float)*loads));right=float(np.sum(coeff*bar));assert abs(left-right)<tol*(1+abs(left))
    assert not bar[2].any()
    qloads=np.random.default_rng(94).normal(size=(len(b.queries),o.components));vol=np.array([.4,.7,0.]);querybar=b.transpose(qloads,vol)
    actual=b.pair_transpose(qloads[b.neighbors.query]*vol[b.neighbors.query,None]);np.testing.assert_allclose(actual,querybar,atol=tol,rtol=tol)
    # Different loads on two elements for the same query must stay distinct.
    only=np.zeros_like(loads);only[b.neighbors.element==0]=loads[b.neighbors.element==0];local=b.pair_transpose(only);assert not local[1:].any()
@pytest.mark.parametrize('route',[r for r in ROUTES if r[2]=='float64'])
def test_pair_coefficient_directional_difference(monkeypatch,route):
    monkeypatch.setattr(wp,'launch',reject);o,b=setup(route);rng=np.random.default_rng(18);loads=rng.normal(size=(b.count,o.components));bar=b.pair_transpose(loads);direction=rng.normal(size=o.coefficients.shape);base=o.coefficients.clone();delta=torch.tensor(direction,device=DEVICE,dtype=base.dtype);results=[]
    for sign in (1,-1):o.coefficients.copy_(base+sign*1e-6*delta);b.launch();results.append(np.sum(b.pairs.cpu().numpy()*loads))
    o.coefficients.copy_(base);assert abs((results[0]-results[1])/2e-6-np.sum(bar*direction))<1e-8
@pytest.mark.parametrize('route',ROUTES)
def test_pair_hot_storage_guards_empty_and_stale(monkeypatch,route):
    monkeypatch.setattr(wp,'launch',reject);o,b=setup(route);loads=torch.ones((b.count,o.components),device=DEVICE,dtype=o.evaluator.dtype);before=b.bytes;out=b.pair_transpose_device(loads);assert b.bytes>before;pointer=out.data_ptr();expected=out.clone()
    assert b.transpose_device(torch.ones_like(b.values),torch.ones_like(b.h)).data_ptr()==pointer
    with monkeypatch.context() as guard:
        for name in ('empty','tensor','zeros','empty_like'):guard.setattr(torch,name,reject)
        guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject);assert b.pair_transpose_device(loads).data_ptr()==pointer
    torch.testing.assert_close(out,expected,atol=0,rtol=0)
    with pytest.raises(ValueError):b.pair_transpose_device(loads[:,0])
    with pytest.raises(ValueError):b.pair_transpose_device(loads.double() if loads.dtype==torch.float32 else loads.float())
    with pytest.raises(NotImplementedError):b.pair_transpose_device(loads.clone().requires_grad_())
    with pytest.raises(ValueError):b.pair_transpose_device(out.reshape(-1,o.components)[:b.count])
    with pytest.raises(ValueError):b.pair_transpose(np.full(loads.shape,np.nan))
    empty=o.prepare(np.empty((0,route[1])),np.empty(0));assert not empty.pair_transpose(np.empty((0,o.components))).any()
    if route[0]=='tet_quadrature':
        b.h.mul_(2.);loads.zero_();bad=b.pair_transpose_device(loads);assert torch.isnan(bad[:2]).all() and not bad[2].any()
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Actual pair transpose graph replay')
@pytest.mark.parametrize('route',ROUTES)
def test_pair_graph_and_stream(monkeypatch,route):
    monkeypatch.setattr(wp,'launch',reject);o,b=setup(route);loads=torch.ones((b.count,o.components),device=DEVICE,dtype=o.evaluator.dtype);out=b.pair_transpose_device(loads);expected=out.clone();graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):b.launch();b.pair_transpose_device(loads)
    loads.mul_(2);out.fill_(123.);graph.replay();torch.testing.assert_close(out,2*expected,atol=0,rtol=0)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):loads.zero_();b.pair_transpose_device(loads)
    torch.cuda.current_stream().wait_stream(stream);assert not out.any()

def test_cold_pair_transpose_without_warp_or_core():
    code='''import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,Block())
import numpy as np
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.native import FieldEvaluator
for method,d in [('analytic',2),('analytic',3),('conditioned_boundary',2),('tet_quadrature',3)]:
 g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);o=FieldEvaluator(PolynomialField.basis(g,1),method=method);b=o.prepare([[.2]*d],1.);assert np.isfinite(b.pair_transpose(np.ones((b.count,o.components)))).all()
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',TORCH_EXTENSIONS_DIR=env['TORCH_EXTENSIONS_DIR']+'-import');subprocess.run([sys.executable,'-c',code],env=env,check=True)
