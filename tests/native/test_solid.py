"""Standalone native triangle/tet primal gates against existing independent fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import SolidEvaluator

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
FIXTURES=Path(__file__).parents[1]/'fixtures'

def cases(d,kernel):
    names=['fluxbridge-v1.json']+(['fluxbridge-tetquad-v1.json','fluxbridge-nearplane-v1.json'] if d==3 else [])
    return [c for name in names for c in json.loads((FIXTURES/name).read_text())['cases']
        if c.get('dimension',3)==d and c.get('measure','volume')=='volume' and c['kernel']==kernel and np.shape(c['vertices'])==(d+1,d)]

def expected(c,d,extended):
    t={(tuple(r['alpha']),tuple(r['derivative'])):float(v) for r,v in zip(c['requests'],c['values'])}
    z=(0,)*d;keys=[(z,())]+[(z,(j,)) for j in range(d)]
    keys += [(tuple(int(j==a) for j in range(d)),(b,)) for a in range(d) for b in range(a,d)]
    value=[t[k] for k in keys]
    if extended:value += [sum(t[z,(j,j)] for j in range(d))]+[t[tuple(int(i==j) for i in range(d)),()] for j in range(d)]
    return value

@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('bundle',['lean','wcsph_extended'])
def test_independent_primal_fixtures(d,kernel,precision,bundle,monkeypatch):
    cs=cases(d,kernel);assert len(cs)==(6 if d==2 else 26)
    import warp as wp
    def reject(*a,**kw):raise AssertionError('Native solid launched Warp')
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(wp,'capture_launch',reject);monkeypatch.setattr(wp.Launch,'launch',reject)
    e=SolidEvaluator([c['vertices'] for c in cs],device=DEVICE,kernel=kernel,precision=precision,bundle=bundle)
    assert e.conditioning==('protected' if precision=='float32' else 'raw')
    actual=e.pair_channels(np.asarray([c['query'] for c in cs],dtype=float),np.asarray([c['h'] for c in cs],dtype=float),np.arange(len(cs))).cpu().numpy().T
    reference=np.array([expected(c,d,bundle=='wcsph_extended') for c in cs])
    error=np.max(abs(actual[:,:reference.shape[1]]-reference)/(1+abs(reference)))
    assert np.isfinite(actual).all() and error < (1e-5 if precision=='float32' else 1e-10),error
    print(json.dumps(dict(dimension=d,kernel=kernel,precision=precision,bundle=bundle,fixtures=len(cs),worst_scaled_error=float(error))),flush=True)

@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_orientation_units_and_contract(d,precision):
    v=np.vstack([np.zeros(d),2*np.eye(d)])
    e=SolidEvaluator([v,v[::-1],2*v],device=DEVICE,kernel='w4',precision=precision,bundle='wcsph_extended')
    q=np.array([np.full(d,.2),np.full(d,.2),np.full(d,.4)])
    a=e.pair_channels(q,[1.,1.,2.],[0,1,2]).cpu().numpy()
    factors=np.array([.5 if s.startswith('G') else .25 if s=='lap' else 2 if s.startswith('m1') else 2**d if s.startswith('cover') else 1 for s in e.labels])
    tol=1e-5 if precision=='float32' else 1e-10
    assert np.max(abs(a[:,1]-a[:,0])/(1+abs(a[:,0])))<tol
    assert np.max(abs(a[:,2]-a[:,0]*factors)/(1+abs(a[:,0]*factors)))<tol
    x=torch.as_tensor(q,dtype=e.dtype,device=DEVICE)
    with pytest.raises(ValueError,match='out of range'):e.pair_channels(x,[1.]*3,[0,1,3])
    with pytest.raises(ValueError,match='positive'):e.pair_channels(x,[0.]*3,[0,1,2])
    with pytest.raises(NotImplementedError,match='derivatives'):e.pair_channels(x.requires_grad_(),[1.]*3,[0,1,2])
    assert e.pair_channels(np.empty((0,d)),[],[]).shape==(len(e.labels),0)


def test_native_solid_fresh_process_without_warp():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=='warp' or name.startswith('warp.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native import SolidEvaluator
import numpy as np
for d in (2,3):
 v=np.vstack([np.zeros(d),2*np.eye(d)])[None]
 e=SolidEvaluator(v,bundle='lean',device=DEVICE)
 a=e.pair_channels(np.full((1,d),.2),[1.],[0])
 assert a.isfinite().all() and a[0,0]>0
 import torch
 s=e.simulation(1,4)
 s.update(torch.full((1,d),.2,device=e.device,dtype=e.dtype),torch.ones(1,device=e.device,dtype=e.dtype))
 assert s.check()==1 and s.aggregate.isfinite().all() and s.aggregate[0,0]>0
 assert s.contract(torch.ones(1,device=e.device,dtype=e.dtype)).isfinite().all()
assert not any(k=='warp' or k.startswith('warp.') for k in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],env=os.environ,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
