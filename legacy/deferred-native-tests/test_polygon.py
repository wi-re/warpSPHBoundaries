"""Compact-polygon primal parity, independent volumes, persistent failure/graphs."""
import importlib.abc,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native import PolygonEvaluator,SolidEvaluator
from warpSPHBoundaries.fluxbridge.backends.warp import PolygonEvaluator as Reference
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
RECT=np.array([[0.,0.],[2,0],[2,2],[0,2]])
CONCAVE=np.array([[0.,0.],[2,0],[2,1],[1,1],[1,2],[0,2]])
HOLE=np.array([[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]])
def reject(*a,**kw):raise AssertionError('Native polygon launched Warp')
def inputs(q,h,precision='float64'):
    return torch.tensor(np.asarray(q).copy(),device=DEVICE,dtype=getattr(torch,precision)),torch.tensor(np.asarray(h).copy(),device=DEVICE,dtype=getattr(torch,precision))
def reference(e,q,h):
    x=wp.array(q,dtype=wp.vec2f if e.api.precision=='float32' else wp.vec2d,device=DEVICE);r=wp.array(h,dtype=e.api.real,device=DEVICE);s=e.simulation(len(q),len(q)*len(e.geometry.elements)).update(x,r);s.check();return s

@pytest.mark.parametrize('precision,tol',[('float64',1e-9),('float32',2e-5)])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('solid',['inside','outside'])
@pytest.mark.parametrize('shape',['rectangle','concave','hole'])
def test_reference_motion_support_indicator_and_contraction(monkeypatch,precision,tol,kernel,solid,shape):
    points=CONCAVE if shape=='concave' else RECT;holes=[HOLE] if shape=='hole' else ();options=dict(device=DEVICE,precision=precision,kernel=kernel,solid=solid,holes=holes)
    rng=np.random.default_rng(517);q=rng.uniform(-.7,2.7,(79,2));re=Reference(points[::-1],**options)
    with monkeypatch.context() as m:m.setattr(wp,'launch',reject);e=PolygonEvaluator(points[::-1],**options);s=e.simulation(len(q),len(q)*len(e.geometry.elements))
    pointers=[t.data_ptr() for t in (s.pairs,s.aggregate,s.adjacency.offsets,s.adjacency.element)]
    for motion in (0.,.17):
        h=rng.uniform(.15,.9,len(q));x,r=inputs(q[::-1]+motion,h,precision);target=reference(re,x.cpu().numpy(),r.cpu().numpy());count=int(target.adjacency.offsets.numpy()[-1])
        with monkeypatch.context() as m:m.setattr(wp,'launch',reject);s.update(x,r);assert s.check()==count;out=s.contract(torch.ones(len(q),device=DEVICE,dtype=e.dtype),torch.ones_like(x))
        a=s.adjacency;np.testing.assert_array_equal(a.offsets.cpu(),target.adjacency.offsets.numpy());np.testing.assert_array_equal(a.element[:count].cpu(),target.adjacency.element.numpy()[:count]);np.testing.assert_array_equal(a.query[:count].cpu(),target.adjacency.query.numpy()[:count]);np.testing.assert_allclose(a.indicator.cpu(),target.adjacency.indicator.numpy(),atol=1e-14);np.testing.assert_allclose(s.aggregate.cpu(),target.aggregate.numpy(),atol=tol,rtol=tol)
        expected=target.aggregate.numpy();np.testing.assert_allclose(out.cpu(),np.stack([expected[1]+expected[3]+expected[4],expected[2]+expected[4]+expected[5]],axis=1),atol=3*tol,rtol=3*tol)
        assert pointers==[t.data_ptr() for t in (s.pairs,s.aggregate,a.offsets,a.element)]

@pytest.mark.parametrize('precision,tol',[('float64',1e-9),('float32',2e-5)])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('bundle',['density','pressure','lean','wcsph','wcsph_extended'])
def test_all_bundles_independent_volume_and_complement(monkeypatch,precision,tol,kernel,bundle):
    monkeypatch.setattr(wp,'launch',reject);q=np.vstack([np.random.default_rng(899).uniform(-.7,2.7,(31,2)),RECT,(RECT+np.roll(RECT,-1,axis=0))/2,[[1,1]]]);x,h=inputs(q,np.full(len(q),.7),precision);options=dict(device=DEVICE,precision=precision,kernel=kernel,bundle=bundle)
    e=PolygonEvaluator(RECT,**options);s=e.simulation(len(q),len(q)*4).update(x,h);s.check()
    # Independently unpruned two-simplex volume formulation, same selected inputs.
    v=SolidEvaluator(RECT[[[0,1,2],[0,2,3]]],**options).simulation(len(q),len(q)*2).update(x,h);v.check();np.testing.assert_allclose(s.aggregate.cpu(),v.aggregate.cpu(),atol=tol,rtol=tol)
    other=PolygonEvaluator(RECT,solid='outside',**options).simulation(len(q),len(q)*4).update(x,h);other.check();whole=np.zeros(s.aggregate.shape);whole[0]=1
    if bundle not in ('density','pressure'):whole[[3,5]]=1
    np.testing.assert_allclose((s.aggregate+other.aggregate).cpu(),whole,atol=tol,rtol=tol)
    if bundle=='density':
        with pytest.raises(ValueError):s.contract(torch.ones(len(q),device=DEVICE,dtype=e.dtype))
    elif bundle=='pressure':
        with pytest.raises(ValueError):s.contract(torch.ones(len(q),device=DEVICE,dtype=e.dtype),torch.ones_like(x))

@pytest.mark.parametrize('precision,tol',[('float64',2e-9),('float32',3e-5)])
def test_boundary_rotation_translation_and_tiny_containment(monkeypatch,precision,tol):
    rotation=np.array([[np.cos(.3998629299902229),-np.sin(.3998629299902229)],[np.sin(.3998629299902229),np.cos(.3998629299902229)]])
    for shift in (0.,1024.):
        points=CONCAVE@rotation+shift;re=Reference(points,device=DEVICE,precision=precision,kernel='w4');p=re.loops[0];mid=(p+np.roll(p,-1,axis=0))/2;q=np.vstack([p,mid,mid+[1e-9,-1e-9],mid-[1e-9,-1e-9]]);x,h=inputs(q,np.resize([.37,.7,1,1.3],len(q)),precision);target=reference(re,x.cpu().numpy(),h.cpu().numpy())
        with monkeypatch.context() as m:m.setattr(wp,'launch',reject);e=PolygonEvaluator(points,device=DEVICE,precision=precision,kernel='w4');s=e.simulation(len(q),len(q)*len(p)).update(x,h);s.check()
        np.testing.assert_allclose(s.adjacency.indicator.cpu(),target.adjacency.indicator.numpy(),atol=2e-14);np.testing.assert_allclose(s.aggregate.cpu(),target.aggregate.numpy(),atol=tol,rtol=tol)
    with monkeypatch.context() as m:
        m.setattr(wp,'launch',reject)
        for scale in (1e-2,1e-4,1e-6):
            e=PolygonEvaluator((RECT-1)*scale,precision=precision,device=DEVICE);x,h=inputs([[0,0]],[1],precision);s=e.simulation(1,4).update(x,h);s.check();assert s.adjacency.contained.item()==1
            v=SolidEvaluator(e.loops[0][[[0,1,2],[0,2,3]]],device=DEVICE,precision='float64',bundle='lean').simulation(1,2).update(x.double(),h.double());v.check();expected=v.aggregate.cpu().numpy();np.testing.assert_allclose(s.aggregate.cpu(),expected,atol=expected[0,0]*(2e-6 if precision=='float32' else 1e-10),rtol=2e-6 if precision=='float32' else 1e-10);assert s.aggregate[0,0]>0

def test_vertex_fractions_sparse_segments_and_long_tangencies(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);q=np.vstack([CONCAVE,(CONCAVE+np.roll(CONCAVE,-1,axis=0))/2,[[.5,.5],[4,4]]]);x,h=inputs(q,np.full(len(q),.05));e=PolygonEvaluator(CONCAVE,device=DEVICE);s=e.simulation(len(q),40).update(x,h);s.check();fractions=[.25,.25,.25,.75,.25,.25]+[.5]*6+[1,0];np.testing.assert_allclose(s.adjacency.indicator.cpu(),fractions);np.testing.assert_allclose(s.aggregate[0].cpu(),fractions,atol=1e-12)
    theta=np.arange(2048)*2*np.pi/2048;p=np.stack([np.cos(theta),np.sin(theta)],axis=1);e=PolygonEvaluator(p,device=DEVICE);rng=np.random.default_rng(237);grid=np.linspace(-1,1,e.cells+1);q=np.vstack([rng.uniform(-1.2,1.2,(100,2)),np.stack([grid,grid],axis=1),[[0,0],[2,2]]]);h=rng.uniform(.005,.04,len(q));a=e.adjacency(len(q),6000).update(*inputs(q,h));count=a.check();ends=e.geometry.elements;delta=ends[:,1]-ends[:,0];t=np.clip(np.einsum('nei,ei->ne',q[:,None]-ends[None,:,0],delta)/(delta*delta).sum(axis=1),0,1);distance=np.linalg.norm(q[:,None]-(ends[None,:,0]+t[:,:,None]*delta[None]),axis=2);offsets=a.offsets.cpu().numpy();edges=a.element.cpu().numpy()
    for i in range(len(q)):np.testing.assert_array_equal(edges[offsets[i]:offsets[i+1]],np.flatnonzero(distance[i]<=h[i]))
    assert count<len(q)*len(p)//100
    rotation=np.array([[np.cos(.73),-np.sin(.73)],[np.sin(.73),np.cos(.73)]]);p=np.array([[0,0],[1e6,0],[1e6,2],[0,2]])@rotation;q=np.array([[5e5,-1e-3],[5e5,-1e-3*(1-1e-7)],[5e5,-1e-3*(1+1e-7)],[5e5,-1e-2]])@rotation;a=PolygonEvaluator(p,device=DEVICE).adjacency(4,16).update(*inputs(q,np.full(4,1e-3)));a.check();counts=np.diff(a.offsets.cpu());assert counts[0]==counts[1]==1 and counts[-1]==0

def test_failure_recovery_inputs_and_empty(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);e=PolygonEvaluator(RECT,device=DEVICE);x,h=inputs([[1,1],[.1,.1],[3,3]],[.3]*3);s=e.simulation(3,1).update(x,h)
    with pytest.raises(OverflowError):s.check()
    np.testing.assert_array_equal(s.aggregate.cpu(),0);np.testing.assert_array_equal(s.contract(torch.ones(3,device=DEVICE,dtype=e.dtype)).cpu(),0)
    s=e.simulation(3,12).update(x,h);s.check();expected=s.aggregate.clone();s.update(x,h,indicator=s.adjacency.indicator);s.check();torch.testing.assert_close(s.aggregate,expected,atol=0,rtol=0)
    bad=torch.full((3,),2.,device=DEVICE,dtype=torch.float64);s.update(x,h,indicator=bad)
    with pytest.raises(ValueError):s.check()
    np.testing.assert_array_equal(s.aggregate.cpu(),0);h[0]=-1;s.update(x,h)
    with pytest.raises(ValueError):s.check()
    np.testing.assert_array_equal(s.aggregate.cpu(),0);h.fill_(.3);s.update(x,h);s.check();torch.testing.assert_close(s.aggregate,expected,atol=0,rtol=0)
    with monkeypatch.context() as guard:
        guard.setattr(torch,'empty',reject);guard.setattr(torch,'zeros',reject);guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject)
        s.update(x,h);s.contract(torch.ones_like(h))
    empty=e.simulation(0,0).update(*inputs(np.empty((0,2)),np.empty(0)));assert empty.check()==0
    with pytest.raises(NotImplementedError):s.update(x.requires_grad_(),h)
    with pytest.raises(ValueError):PolygonEvaluator(RECT,cells=0)
    with pytest.raises(ValueError):PolygonEvaluator([[0,0],[1,1],[2,2]])
    with pytest.raises(ValueError):PolygonEvaluator([[0,0],[0,0],[0,1]])
    with pytest.raises(ValueError):PolygonEvaluator(RECT,solid='wrong')
    with pytest.raises(ValueError):PolygonEvaluator.box([0,0],[0,1])

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay/current stream')
@pytest.mark.parametrize('precision',['float64','float32'])
def test_actual_cuda_graph_movement_overflow_recovery_and_stream(monkeypatch,precision):
    monkeypatch.setattr(wp,'launch',reject);e=PolygonEvaluator(RECT,precision=precision,device=DEVICE);s=e.simulation(1,1);x,h=inputs([[1,1]],[.1],precision);c=torch.ones(1,device=DEVICE,dtype=e.dtype);s.update(x,h);s.contract(c);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):s.update(x,h);s.contract(c)
    x.fill_(3);graph.replay();assert s.check()==0;np.testing.assert_array_equal(s.aggregate.cpu(),0)
    x.fill_(1);h.fill_(2);graph.replay()
    with pytest.raises(OverflowError):s.check()
    np.testing.assert_array_equal(s.aggregate.cpu(),0);np.testing.assert_array_equal(s.contraction.cpu(),0)
    h.fill_(.1);graph.replay();s.check();np.testing.assert_allclose(s.aggregate[:,0].cpu(),[1,0,0,1,0,1])
    stream=torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):other=e.simulation(1,4);other.update(x,h);other.contract(c)
    stream.synchronize();np.testing.assert_array_equal(other.aggregate.cpu(),s.aggregate.cpu())

def test_fresh_native_process_without_warp_imports():
    script='''import sys,importlib.abc
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(fullname)
sys.meta_path.insert(0,Reject())
from warpSPHBoundaries.native import PolygonEvaluator
import torch
s=PolygonEvaluator.box([0,0],[2,2]).simulation(1,4).update(torch.tensor([[1.,1.]],dtype=torch.float64),torch.tensor([.1],dtype=torch.float64))
assert s.check()==0 and s.aggregate[0,0]==1
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['WARPSPHBOUNDARIES_NATIVE_BUILD']='cpu';env['TORCH_EXTENSIONS_DIR']=env['TORCH_EXTENSIONS_DIR']+'-import';subprocess.run([sys.executable,'-c',script],check=True,env=env)


def test_workspace_budget_includes_internal_channel_scratch(monkeypatch):
    import warpSPHBoundaries.native.polygon as module
    e=PolygonEvaluator(RECT,device=DEVICE)
    monkeypatch.setattr(module,'MAX_BYTES',72)
    with pytest.raises(ValueError,match='adjacency storage exceeds'):e.adjacency(1,0)
