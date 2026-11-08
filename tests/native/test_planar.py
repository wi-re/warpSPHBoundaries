"""Independent full-degree native analytic support-clipping acceptance."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.planar import PlanarEvaluator
from warpSPHBoundaries.fluxbridge.contract import Request
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing():
    spec=importlib.util.spec_from_file_location('_native_planar_acceptance',Path(__file__).parents[1]/'fluxbridge/test_planar.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.PlanarEvaluator=PlanarEvaluator;return module

def reject(*a,**kw):raise AssertionError('Native support clipping launched Warp')

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_degree_nine_plane_band(monkeypatch,dimension,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_planar_baseline_and_all_degree_nine_derivatives(DEVICE,dimension,precision,budget,kernel)

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_scaling_subset_empty_and_stale_scratch(monkeypatch,dimension,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_planar_units_subset_empty_and_reused_scratch(DEVICE,dimension,precision,tol)

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('kind',['plane','strip'])
def test_complete_query_derivatives_and_band_identity(monkeypatch,dimension,kind):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_fixed_geometry_complete_derivative_and_band_identity(DEVICE,dimension,kind)

@pytest.mark.parametrize('dimension',[2,3])
def test_rotated_degree_nine_and_near_plane(monkeypatch,dimension):
    import mpmath as mp
    from warpSPHBoundaries.fluxbridge.reference import evaluate
    from warpSPHBoundaries.fluxbridge.planar_plan import FACES
    monkeypatch.setattr(wp,'launch',reject)
    n=np.array([.6,.8] if dimension==2 else [2/3,-1/3,2/3])
    req=[Request((4,5) if dimension==2 else (3,3,3),(0,dimension-1)),Request((8,1) if dimension==2 else (4,2,3),(dimension-1,))]
    ev=PlanarEvaluator('strip',dimension,req,kernel='w6',device=DEVICE);b=ev.prepare(.1,n,1.,half_widths=.2);b.launch();facets=b.facets.cpu().numpy()
    if dimension==2:vertices=[list(p[:2]) for p in facets[:,0]];faces=None
    else:
        vertices=[None]*10
        for f,ids in zip(facets,FACES):
            for point,i in zip(f,ids):vertices[i]=list(point)
        faces=FACES
    with mp.workdps(70):reference=np.array(evaluate(vertices,[0]*dimension,req,'w6',faces=faces),float)
    for precision,tol in (('float64',1e-10),('float32_compensated',1e-5)):
        out=PlanarEvaluator('strip',dimension,req,kernel='w6',precision=precision,device=DEVICE).evaluate(.1,n,1.,half_widths=.2)
        np.testing.assert_allclose(out[0],reference,atol=tol,rtol=tol)
    d=np.array([0.,1e-18,-1e-18,1e-12,-1e-12,1e-7,-1e-7]);ref=PlanarEvaluator('plane',dimension,kernel='w6',device=DEVICE).evaluate(d,n,1.)
    out=PlanarEvaluator('plane',dimension,kernel='w6',precision='float32_compensated',device=DEVICE).evaluate(d,n,1.)
    np.testing.assert_allclose(out,ref,atol=1e-5,rtol=1e-5)

def test_original_input_domains_and_explicit_ad_policy(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);existing().test_planar_domains()
    with pytest.raises(NotImplementedError):PlanarEvaluator('plane',2,precision='float32')
    with pytest.raises(NotImplementedError):PlanarEvaluator('plane',2,method='conditioned_boundary')
    with pytest.raises(NotImplementedError):PlanarEvaluator('plane',2).prepare(torch.tensor([0.],requires_grad=True),[0,1],1.)

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('dimension',[2,3])
def test_reference_vertex_and_output_parity(monkeypatch,precision,tol,dimension):
    from warpSPHBoundaries.fluxbridge.planar import PlanarEvaluator as Reference
    n=[.6,.8] if dimension==2 else [2/3,-1/3,2/3]
    for kernel in ('w2','w4','w6','cubic'):
        for kind in ('plane','strip'):
            options=dict(kernel=kernel,precision=precision,device=DEVICE);kw={} if kind=='plane' else dict(half_widths=.2)
            expected=Reference(kind,dimension,**options).prepare([-.2,0,.2],n,.7,**kw);expected.launch()
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',reject)
                observed=PlanarEvaluator(kind,dimension,**options).prepare([-.2,0,.2],n,.7,**kw);observed.launch()
                np.testing.assert_allclose(observed.numpy(),expected.numpy(),atol=tol,rtol=tol)
                np.testing.assert_array_equal(observed.facets.cpu().numpy(),expected.facets.numpy())

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph and streams')
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('kind',['plane','strip'])
def test_complete_graph_mutable_bounds_and_inactive_recovery(monkeypatch,precision,tol,dimension,kind):
    monkeypatch.setattr(wp,'launch',reject);n=[0]*(dimension-1)+[1];kw={} if kind=='plane' else dict(half_widths=.2)
    ev=PlanarEvaluator(kind,dimension,precision=precision,device=DEVICE);b=ev.prepare([0.,2.,.1],n,1.,**kw);b.launch();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    expected=ev.prepare([2.,.1,.2],n,1.,**kw);expected.launch()
    with torch.cuda.stream(stream):
        b.lower.copy_(expected.lower);b.upper.copy_(expected.upper);b.work.fill_(123.);b.facets.fill_(456.);graph.replay()
    stream.synchronize();np.testing.assert_allclose(b.numpy(),expected.numpy(),atol=tol,rtol=tol)
    np.testing.assert_array_equal(b.work[0].cpu().numpy(),0.)

def test_fresh_execution_without_warp():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
from warpSPHBoundaries.native.planar import PlanarEvaluator
for d in (2,3):
    for p in ('float64','float32_compensated'):
        for kind in ('plane','strip'):
            v=PlanarEvaluator(kind,d,precision=p,device=DEVICE).evaluate(0.,[0]*(d-1)+[1],1.,**({} if kind=='plane' else dict(half_widths=.2)))
            assert v[0,0]>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
