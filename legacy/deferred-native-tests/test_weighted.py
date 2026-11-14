"""Native weighted-disk quadrature at the existing independent budgets."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.weighted import WeightedDiskEvaluator
from warpSPHBoundaries.native.reduced import DiskQuadratureEvaluator
from warpSPHBoundaries.fluxbridge.contract import Request
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing():
    path=Path(__file__).parents[1]/'fluxbridge/test_weighted_disk.py';spec=importlib.util.spec_from_file_location('_native_weighted_cases',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.WeightedDiskEvaluator=WeightedDiskEvaluator;module.DiskQuadratureEvaluator=DiskQuadratureEvaluator
    return module

def reject(*a,**kw):raise AssertionError('Native weighted disk launched Warp')

@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-14)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_degree_nine_fixtures(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_full_degree_nine_jets_against_whole_circle_reference(DEVICE,precision,budget,kernel)

@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
def test_units_freeze_subsets_empty_whole_support(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_units_subsets_freeze_empty_and_baseline_reduction(DEVICE,precision,tol)
    existing().test_all_whole_support_polynomial_moments_and_kernel_integration_by_parts(DEVICE,precision,tol)

@pytest.mark.parametrize('precision,h',[('float64',8e-155),('float32',6e-20)])
def test_physical_overflow(monkeypatch,precision,h):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_physical_storage_overflow_rejected(DEVICE,precision,h)

def test_complete_query_polynomial_derivatives(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);alpha=(3,2)
    requests=[Request(alpha),Request(alpha,(0,)),Request(alpha,(1,)),Request((2,2)),Request((3,1))]
    ev=WeightedDiskEvaluator(requests,device=DEVICE);q=np.array([.35,-.2]);eps=1e-5
    def moments(p):
        length=np.linalg.norm(p);return ev.evaluate(length-.3,p/length,1.,radii=.3)[0]
    value=moments(q)
    for j in range(2):
        delta=np.eye(2)[j]*eps;diff=(moments(q+delta)[0]-moments(q-delta)[0])/(2*eps)
        np.testing.assert_allclose(diff,value[1+j]-alpha[j]*value[3+j],atol=1e-10,rtol=2e-7)

def test_domains_resource_and_ad(monkeypatch):
    from warpSPHBoundaries.native import weighted
    monkeypatch.setattr(wp,'launch',reject)
    for options in ({'precision':'float32_compensated'},{'nodes':7},{'kernel':'bad'},{'requests':[Request((0,0,0))]}):
        with pytest.raises(ValueError):WeightedDiskEvaluator(**options)
    e=WeightedDiskEvaluator(device=DEVICE)
    for d,n,h,r in [(-1,[0,1],1,.5),(0,[0,2],1,.5),(0,[0,1],0,.5),(0,[0,1],1,-1)]:
        with pytest.raises(ValueError):e.prepare(d,n,h,radii=r)
    with pytest.raises(ValueError,match='conditioning'):e.prepare(0,[0,1],1,radii=1e-6)
    with pytest.raises(ValueError,match='higher comparison'):WeightedDiskEvaluator(nodes=64,device=DEVICE).prepare(0,[0,1],1,radii=.5)
    with pytest.raises(NotImplementedError):e.prepare(torch.tensor([0.],requires_grad=True),[0,1],1.,radii=.5)
    monkeypatch.setattr(weighted,'MAX_BATCH_BYTES',1)
    with pytest.raises(ValueError,match='storage'):e.prepare(0,[0,1],1.,radii=.5)

@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
def test_reference_rule_parity(monkeypatch,precision,tol):
    from warpSPHBoundaries.fluxbridge.weighted_disk import WeightedDiskEvaluator as Reference
    requests=[Request((0,0)),Request((9,0)),Request((2,3),(0,1))]
    for kernel in ('w2','w4','w6','cubic'):
        reference=Reference(requests,kernel=kernel,precision=precision,device=DEVICE).prepare([-.2,0,.2],[.6,.8],1.,radii=.5)
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject)
            native=WeightedDiskEvaluator(requests,kernel=kernel,precision=precision,device=DEVICE).prepare([-.2,0,.2],[.6,.8],1.,radii=.5)
            np.testing.assert_allclose(native.numpy(),reference.numpy(),atol=tol,rtol=tol)
            assert native.quadrature['nodes']==reference.quadrature['nodes']
            assert native.sample_count==reference.sample_count

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph and streams')
@pytest.mark.parametrize('precision',['float32','float64'])
def test_frozen_graph_and_streams(monkeypatch,precision):
    monkeypatch.setattr(wp,'launch',reject)
    e=WeightedDiskEvaluator([Request((9,0)),Request((2,3),(0,1))],precision=precision,device=DEVICE)
    b=e.prepare([-.5,0,.5,1],[0,1],1.,radii=.5);expected=b.numpy();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):b.work.fill_(123.);b.scratch.fill_(456.);graph.replay()
    stream.synchronize();np.testing.assert_array_equal(b.numpy(),expected)

def test_fresh_no_warp_import():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
from warpSPHBoundaries.native.weighted import WeightedDiskEvaluator
for p in ('float32','float64'):
    e=WeightedDiskEvaluator(precision=p,device=DEVICE);b=e.prepare([-.2,0,.2],[0,1],1.,radii=.5)
    assert b.numpy().shape==(3,15) and b.numpy()[0,0]>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr
