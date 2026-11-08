"""General native primal against independent fixtures and existing Warp batches."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge.geometry import Geometry
from warpSPHBoundaries.fluxbridge.contract import Request,baseline
from warpSPHBoundaries.native.general import Evaluator
from warpSPHBoundaries.fluxbridge.evaluate import Evaluator as WarpEvaluator

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('compact',[False,True])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_general_independent_fixtures(monkeypatch,precision,budget,compact,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Native general primal launched Warp')))
    for case in cases:
        if case['kernel']!=kernel:continue
        requests=[Request(**r) for r in case['requests']]
        ev=Evaluator(Geometry([case['vertices']],case['dimension'],case['measure']),requests,kernel=kernel,precision=precision,device=DEVICE,compact=compact)
        value=ev.evaluate([case['query']],case['h'],exhaustive=True)[0];ref=np.array(case['values'],float)
        error=np.max(abs(value-ref)/(1+abs(ref)))
        assert np.isfinite(value).all() and error<budget,(case['dimension'],case['measure'],case['query'],error)

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
def test_general_warp_periodic_csr_and_frozen_batch(monkeypatch,dimension,precision,budget):
    d=dimension;simplex=np.vstack((np.zeros(d),2*np.eye(d)))
    geometry=Geometry([simplex,simplex+np.array([4.]+[0.]*(d-1))],d)
    x=np.array([[.2]*d,[4.2]+[.2]*(d-1),[20.]*d]);h=[1.,.7,1.]
    expected=WarpEvaluator(geometry,baseline(d),precision=precision,device=DEVICE).evaluate(x,h)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Native general launched Warp')))
    ev=Evaluator(geometry,baseline(d),precision=precision,device=DEVICE);batch=ev.prepare(x,h)
    result=batch.launch();pointers=[t.data_ptr() for t in batch.tensors];got=batch.numpy()
    np.testing.assert_allclose(got,expected,atol=budget,rtol=budget)
    batch.launch();assert pointers==[t.data_ptr() for t in batch.tensors] and np.array_equal(got,batch.numpy())
    with pytest.raises(ValueError,match='stale'):ev.prepare(x+.01,h,neighbors=batch.neighbors)
    empty=ev.prepare([],1.);assert empty.launch().shape==(0,len(baseline(d)))
    if d==2:
        cell=Geometry([[[0,0],[1,0],[1,1],[0,1]]],2)
        values=Evaluator(cell,[Request((0,0))],precision=precision,device=DEVICE).evaluate([[.1,.2],[3.1,-4.8]],1.5,periods=(1,1))
        np.testing.assert_allclose(values,1.,atol=budget,rtol=budget)


def test_general_domain_policy_and_no_warp_import():
    g=Geometry([[[0,0],[1,0],[0,1]]],2)
    ev=Evaluator(g,baseline(2),device=DEVICE)
    with pytest.raises(ValueError):ev.evaluate([[0,0]],0)
    for d in (2,3):
        v=np.vstack((np.zeros(d),np.eye(d)));v[-1,-1]=1e-10
        with pytest.raises(ValueError,match='ill-conditioned'):Evaluator(Geometry([v],d),baseline(d),device=DEVICE).evaluate([[0]*d],1)
        with pytest.raises(ValueError,match='tiny element'):Evaluator(Geometry([np.vstack((np.zeros(d),np.eye(d)))*1e-6],d),baseline(d),device=DEVICE).evaluate([[0]*d],1)
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native.general import Evaluator
from warpSPHBoundaries.fluxbridge.geometry import Geometry
from warpSPHBoundaries.fluxbridge.contract import baseline
for precision in ('float64','float32_compensated'):
    result=Evaluator(Geometry([[[0,0],[1,0],[0,1]]],2),baseline(2),precision=precision,device=DEVICE).evaluate([[.2,.1]],1.)
    assert result.shape==(1,15) and result[0,0]>0
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph replay')
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
@pytest.mark.parametrize('dimension',[2,3])
def test_general_graph_replay(precision,dimension,monkeypatch):
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp graph')))
    ev=Evaluator(Geometry([np.vstack((np.zeros(dimension),2*np.eye(dimension)))],dimension),baseline(dimension),precision=precision,device=DEVICE,compact=True)
    batch=ev.prepare([[.2]*dimension,[.3]*dimension],1.);batch.launch();expected=batch.numpy();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):batch.launch()
    for i in range(3):graph.replay()
    np.testing.assert_array_equal(batch.numpy(),expected)


@pytest.mark.parametrize('precision,tolerance',[('float64',1e-10),('float32_compensated',1e-5)])
def test_general_stale_scratch_and_streaming(precision,tolerance):
    geometry=Geometry([[[0.,0.,.25],[2.,0.,.25],[0.,2.,.25]]],3,'surface')
    for kernel in ('w2','w4','w6','cubic'):
        ev=Evaluator(geometry,baseline(3),precision=precision,kernel=kernel,device=DEVICE,compact=True)
        batch=ev.prepare([[3,3,0],[3,3,3],[3,0,.25]],1.,exhaustive=True)
        batch.work.fill_(12345.)
        batch.launch();np.testing.assert_allclose(batch.numpy(),0.,atol=tolerance)
    x=np.array([[.1,.2,0.],[.2,.3,0.],[.4,.1,0.],[4.,4.,0.]])
    ev=Evaluator(geometry,baseline(3),precision=precision,device=DEVICE)
    expected=ev.evaluate(x,1.)
    actual=ev.evaluate_streamed(x,1.,chunk_size=2)
    # Existing streaming return protocol includes execution evidence.
    values=actual[0] if isinstance(actual,tuple) else actual
    np.testing.assert_allclose(values,expected,rtol=0,atol=0)


def test_general_geometry_ad_is_explicitly_deferred():
    ev=Evaluator(Geometry([[[0,0],[1,0],[0,1]]],2),baseline(2),device=DEVICE)
    x=torch.tensor([[.2,.1]],requires_grad=True,dtype=torch.float64)
    with pytest.raises(NotImplementedError,match='derivatives'):ev.prepare(x,1.)
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(x.detach(),torch.ones_like(x))
        with pytest.raises(NotImplementedError,match='derivatives'):ev.prepare(dual,1.)
