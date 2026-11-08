"""Native additive/periodic disk arrays and bounded streaming contracts."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.disks import DiskArrayEvaluator
from warpSPHBoundaries.native.reduced import DiskQuadratureEvaluator
from warpSPHBoundaries.native.weighted import WeightedDiskEvaluator
from warpSPHBoundaries.fluxbridge.contract import Request
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing(name):
    spec=importlib.util.spec_from_file_location('_native_disks_'+name,Path(__file__).parents[1]/'fluxbridge'/('test_'+name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.DiskArrayEvaluator=DiskArrayEvaluator;module.DiskQuadratureEvaluator=DiskQuadratureEvaluator;module.WeightedDiskEvaluator=WeightedDiskEvaluator
    return module

def reject(*a,**kw):raise AssertionError('Native disk arrays launched Warp')

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5),('float32_compensated',1e-5)])
def test_periodic_localized_additive_translation(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    existing('diskbox').test_localized_periodic_disks_additive_and_translation(DEVICE,precision,tol)

@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
@pytest.mark.parametrize('search',['host','device'])
def test_weighted_periodic_exhaustive_streamed(monkeypatch,precision,tol,search):
    from warpSPHBoundaries.fluxbridge import disks
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(disks,'DiskArrayEvaluator',DiskArrayEvaluator)
    existing('weighted_disk').test_weighted_periodic_fibre_arrays_exhaustive_and_streamed(DEVICE,precision,tol,search)

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5),('float32_compensated',1e-5)])
def test_native_device_search_matches_host(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    centres=np.array([[0.,0.],[.8,.2],[-.3,.4]]);r=np.array([.2,.15,.3]);q=np.array([[.25,.1],[.75,.2],[2.25,-1.9],[10.,10.]])
    a=DiskArrayEvaluator(centres,r,precision=precision,device=DEVICE,search='host').prepare(q,.4,periods=(2.,2.));a.launch()
    ev=DiskArrayEvaluator(centres,r,precision=precision,device=DEVICE,search='device');b=ev.prepare(q,.4,periods=(2.,2.));b.launch()
    for key in ('query','element','shift','offsets'):np.testing.assert_array_equal(getattr(a.neighbors,key),getattr(b.neighbors,key))
    np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=tol,atol=tol)
    assert ev.device_search.last_metrics['interactions']==b.count
    stream,execution=ev.evaluate_streamed(q,.4,periods=(2.,2.),chunk_size=2,return_metrics=True)
    np.testing.assert_allclose(stream,b.numpy(),rtol=tol,atol=tol);assert execution['chunks']==2

def test_outward_bounds_and_negative_contracts(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject)
    e=DiskArrayEvaluator([[1e16,0]],.001,device=DEVICE);b=e.prepare([[1e16+2,0]],1.9999999);assert b.count==1
    for options in ({'search':'bad'},{'method':'bad'},{'method':'volume_quadrature','precision':'float32_compensated'}):
        with pytest.raises(ValueError):DiskArrayEvaluator([[0,0]],.2,**options)
    with pytest.raises(NotImplementedError):e.prepare(torch.ones((1,2),requires_grad=True),1.)
    for size in (0,-1,1.5,True,2**31):
        with pytest.raises(ValueError,match='chunk_size'):e.iter_evaluate([[0.,0.]],1.,chunk_size=size)

@pytest.mark.parametrize('method,precision,tol',[('circle_quadrature','float64',1e-10),('circle_quadrature','float32_compensated',1e-5),('volume_quadrature','float32',1e-5),('volume_quadrature','float64',1e-14)])
def test_same_inputs_reference_parity(monkeypatch,method,precision,tol):
    from warpSPHBoundaries.fluxbridge.disks import DiskArrayEvaluator as Reference
    req=None if method=='circle_quadrature' else [Request((0,0)),Request((9,0)),Request((3,2),(0,1))]
    for kernel in ('w2','w4','w6','cubic'):
        options=dict(kernel=kernel,method=method,precision=precision,device=DEVICE,search='device')
        expected=Reference([[0,0],[.8,.2]],[.2,.15],req,**options).evaluate([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.))
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject)
            observed=DiskArrayEvaluator([[0,0],[.8,.2]],[.2,.15],req,**options).evaluate([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.))
        np.testing.assert_allclose(observed,expected,atol=tol,rtol=tol)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA frozen graphs and streams')
@pytest.mark.parametrize('method,precision',[('circle_quadrature','float64'),('circle_quadrature','float32'),('circle_quadrature','float32_compensated'),('volume_quadrature','float32'),('volume_quadrature','float64')])
def test_frozen_complete_graph_and_streams(monkeypatch,method,precision):
    monkeypatch.setattr(wp,'launch',reject)
    e=DiskArrayEvaluator([[0,0],[.8,.2]],[.2,.15],method=method,precision=precision,device=DEVICE,search='device')
    b=e.prepare([[.1,.1],[2.1,-1.9],[10,10]],.8,periods=(2.,2.));b.launch();expected=b.numpy();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):
        b.values.fill_(123.);b.primitive.work.fill_(456.)
        if hasattr(b.primitive,'scratch'):b.primitive.scratch.fill_(789.)
        graph.replay()
    stream.synchronize();np.testing.assert_array_equal(b.numpy(),expected)

def test_fresh_no_warp_execution():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
from warpSPHBoundaries.native.disks import DiskArrayEvaluator
for method in ('circle_quadrature','volume_quadrature'):
    for search in ('host','device'):
        ev=DiskArrayEvaluator([[0,0]],.2,method=method,search=search,device=DEVICE)
        out=ev.evaluate_streamed([[.1,.1],[2.1,-1.9]],.8,periods=(2.,2.),chunk_size=1)
        assert out.shape==(2,15) and out[0,0]>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
