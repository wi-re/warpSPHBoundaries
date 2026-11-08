"""Existing moving-CSR cases and independent pruned 3D moment fixtures."""
from functools import lru_cache
from pathlib import Path
from types import ModuleType
import json,os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native import DeviceSearch,DeviceAdjacency,SolidEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native persistent search launched Warp')
@lru_cache(None)
def existing():
    path=Path(__file__).parents[1]/'fluxbridge/test_device_adjacency.py'
    # Tensor API adaptation only; the original cases/assertions stay intact.
    source=path.read_text().replace('.numpy()','.cpu().numpy()').replace('.ptr','.data_ptr()')
    m=ModuleType('_native_persistent_existing');exec(compile(source,str(path),'exec'),m.__dict__);m.DeviceSearch=DeviceSearch
    def inputs(q,h,device,precision='float64'):
        return torch.tensor(q,device=device,dtype=getattr(torch,precision)),torch.tensor(h,device=device,dtype=getattr(torch,precision))
    m.inputs=inputs;return m
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('periodic',[False,True])
def test_existing_motion_reordering_and_periodic_csr(monkeypatch,d,precision,periodic):
    monkeypatch.setattr(wp,'launch',reject);existing().test_rebuild_matches_host_after_motion_support_changes_and_reordering(DEVICE,d,precision,periodic)
@pytest.mark.parametrize('d',[2,3])
def test_existing_containment_dense_touching_translation(monkeypatch,d):
    monkeypatch.setattr(wp,'launch',reject);existing().test_containment_touching_slivers_large_translation_and_dense_rows(DEVICE,d)
def test_existing_surface_and_many_images(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);existing().test_surface_triangles_and_many_periodic_images(DEVICE)
def test_existing_failures_empty_and_recovery(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);existing().test_overflow_invalid_inputs_recovery_and_empty(DEVICE)
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('bundle',['density','pressure','wcsph'])
def test_pruned_3d_independent_fixtures(monkeypatch,kernel,precision,bundle):
    monkeypatch.setattr(wp,'launch',reject);root=Path(__file__).parents[1]/'fixtures';cases=[]
    for name in ('fluxbridge-v1.json','fluxbridge-tetquad-v1.json','fluxbridge-nearplane-v1.json'):
        cases += [c for c in json.loads((root/name).read_text())['cases'] if c.get('dimension',3)==3 and c.get('measure','volume')=='volume' and c['kernel']==kernel and np.shape(c['vertices'])==(4,3)]
    assert len(cases)==26;owner=SolidEvaluator([c['vertices'] for c in cases],device=DEVICE,kernel=kernel,precision=precision,bundle=bundle)
    actual=owner.pair_channels(np.asarray([c['query'] for c in cases],dtype=float),np.asarray([c['h'] for c in cases],dtype=float),np.arange(len(cases))).cpu().numpy().T
    values=[]
    for c in cases:
        t={(tuple(r['alpha']),tuple(r['derivative'])):float(v) for r,v in zip(c['requests'],c['values'])};z=(0,0,0);row=[t[z,()]]
        if bundle!='density':row += [t[z,(j,)] for j in range(3)]
        if bundle=='wcsph':row += [t[tuple(int(j==a) for j in range(3)),(b,)] for a in range(3) for b in range(a,3)]+[sum(t[z,(j,j)] for j in range(3))]
        values.append(row)
    values=np.array(values);error=np.max(abs(actual-values)/(1+abs(values)));assert np.isfinite(actual).all() and error<(1e-5 if precision=='float32' else 1e-10),error
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA persistent graph')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_persistent_actual_graph_and_hot_path(monkeypatch,d,precision):
    from warpSPHBoundaries.fluxbridge import Geometry
    monkeypatch.setattr(wp,'launch',reject);v=np.vstack([np.zeros(d),np.eye(d)]);e=DeviceSearch(Geometry([v]*3,d),device='cuda');a=DeviceAdjacency(e,1,3,precision=precision);x=torch.full((1,d),.2,device=DEVICE,dtype=getattr(torch,precision));h=torch.ones(1,device=DEVICE,dtype=x.dtype);a.update(x,h);assert a.check()==3
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):a.update(x,h)
    x.fill_(100.);graph.replay();assert a.check()==0;x.fill_(.2);graph.replay();assert a.check()==3
    with monkeypatch.context() as m:
        m.setattr(torch,'empty',reject);m.setattr(torch,'zeros',reject);m.setattr(torch.Tensor,'cpu',reject);m.setattr(torch.Tensor,'item',reject);a.update(x,h)


def test_fresh_persistent_execution_rejects_warp_imports():
    import subprocess,sys
    script="""import importlib.abc,sys
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,Reject())
from warpSPHBoundaries.native import DeviceSearch,DeviceAdjacency
from warpSPHBoundaries.fluxbridge import Geometry
import torch
for d in (2,3):
 g=Geometry([torch.cat((torch.zeros((1,d)),torch.eye(d))).numpy()],d)
 a=DeviceSearch(g).workspace(1,4)
 assert isinstance(a,DeviceAdjacency)
 a.update(torch.full((1,d),.2,dtype=torch.float64),torch.ones(1,dtype=torch.float64))
 assert a.check()==1
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
"""
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['WARPSPHBOUNDARIES_NATIVE_BUILD']='cpu';env['TORCH_EXTENSIONS_DIR']=env['TORCH_EXTENSIONS_DIR']+'-import';subprocess.run([sys.executable,'-c',script],env=env,check=True)
