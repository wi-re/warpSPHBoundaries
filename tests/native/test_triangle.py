"""Conditioned triangle parity, independent area reference and failure contract."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.edge import warptriangle
from warpSPHBoundaries.native.triangle import channels
from warpSPHBoundaries.validation.adversarial import polygon_cases,triangle_area_reference,precision_polygon_reference

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ORDER=[0,1,2,6,7,8,9,10,11,3,4,5]

@pytest.mark.parametrize('kernel',['cubic','w2','w4','w6'])
@pytest.mark.parametrize('name',['triangle-size-1e-09','sliver-1e-07'])
def test_triangle_rule_reference_and_independent_area(monkeypatch,kernel,name):
    case=next(c for c in polygon_cases() if c.name==name)
    points=case.probes()[[0,6,44,45,47]]
    v=torch.tensor(case.vertices,dtype=torch.float64,device=DEVICE);x=torch.tensor(points,dtype=torch.float64,device=DEVICE)
    h=torch.ones(len(x),dtype=torch.float64,device=DEVICE);e=torch.tensor([[0,1],[1,2],[2,0]],dtype=torch.int32,device=DEVICE)
    metadata=warptriangle.prepare(v,e)
    expected=warptriangle.channels(v,x,h,metadata,kernel)
    def reject(*a,**kw):raise AssertionError('Native triangle launched Warp')
    monkeypatch.setattr(wp,'launch',reject)
    actual=channels(v,x,h,metadata,kernel)
    assert torch.equal(actual[2],expected[2]) and bool((actual[2]==1).all())
    scale=expected[0].abs().amax(0).clamp_min(1e-300)
    assert float(((actual[0]-expected[0]).abs()/scale).max())<=3e-12
    assert torch.isfinite(actual[1]).all() and bool((actual[1]>=0).all())
    if name.startswith('triangle-size'):
        reference=triangle_area_reference(case.vertices,points,kernel,64)[:,ORDER]
    else:
        # The fixed area rule underresolves slivers crossing the origin/knots.
        # Use the existing precision-refined acceptance reference there.
        from warpSPHBoundaries.validation.paths import evidence_path
        path=evidence_path('triangle-conditioning')/kernel/name/'reference.npz'
        if path.exists():
            with np.load(path) as a:reference=a['target'][[0,6,44,45,47]][:,ORDER]
        else:reference=precision_polygon_reference(case.vertices,points,kernel)[:,ORDER]
    assert np.max(abs(actual[0].cpu().numpy()-reference)/np.max(abs(reference),axis=0))<=np.finfo(np.float32).eps


def test_triangle_route_mask_orientation_background_and_failure(monkeypatch):
    from warpSPHBoundaries.edge.triangle_plan import prepare,plane_channels
    case=next(c for c in polygon_cases() if c.name=='sliver-1e-07')
    v=torch.tensor(case.vertices,dtype=torch.float64,device=DEVICE);e=torch.tensor([[0,1],[1,2],[2,0]],dtype=torch.int32,device=DEVICE)
    x=torch.tensor([[.1,.2],[.2,-.1]],dtype=torch.float64,device=DEVICE);h=torch.ones(2,dtype=torch.float64,device=DEVICE)
    metadata=prepare(v,e)
    inside=channels(v,x,h,metadata,'w4')[0]
    outside=channels(v,x,h,(metadata[0],metadata[1],-metadata[2]),'w4',1)[0]
    torch.testing.assert_close(inside+outside,torch.tensor(plane_channels('w4'),device=DEVICE).expand_as(inside),rtol=0,atol=3e-15)
    values,est,status=channels(v,x,h,metadata,'w4',valid=torch.tensor([1,0],device=DEVICE),tolerance=1e-30,max_panels=1)
    assert status.tolist()==[-1,0] and torch.isnan(values[0]).all() and not values[1].any() and torch.isfinite(est).all()
    # A regular triangle keeps status zero: its analytic edge route remains active.
    regular=torch.tensor([[0.,0.],[1.,0.],[0.,1.]],device=DEVICE,dtype=torch.float64)
    values,est,status=channels(regular,x,h,prepare(regular,e),'w4')
    assert not values.any() and not est.any() and not status.any()

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph replay')
def test_triangle_graph_replay(monkeypatch):
    from warpSPHBoundaries.edge.triangle_plan import prepare
    v=torch.tensor([[0.,0.],[1.,1e-7],[0.,2e-7]],dtype=torch.float64,device=DEVICE)
    e=torch.tensor([[0,1],[1,2],[2,0]],dtype=torch.int32,device=DEVICE);metadata=prepare(v,e)
    x=torch.tensor([[.1,.2],[.2,.1]],dtype=torch.float64,device=DEVICE);h=torch.ones(2,dtype=torch.float64,device=DEVICE)
    channels(v,x,h,metadata,'w4');torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=channels(v,x,h,metadata,'w4')
    x.add_(.03);h.mul_(.8);graph.replay()
    expected=channels(v,x,h,metadata,'w4')
    for a,b in zip(out,expected):assert torch.equal(a,b)


def test_fresh_triangle_import_execution_without_warp():
    import subprocess,sys
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):
            raise ImportError('Native triangle imported '+name)
sys.meta_path.insert(0,NoWarp())
import torch
from warpSPHBoundaries.native.triangle import channels
from warpSPHBoundaries.edge.triangle_plan import prepare
v=torch.tensor([[0.,0.],[1.,1e-7],[0.,2e-7]],dtype=torch.float64,device=DEVICE)
e=torch.tensor([[0,1],[1,2],[2,0]],dtype=torch.int32,device=DEVICE)
x=torch.tensor([[.1,.2]],dtype=torch.float64,device=DEVICE)
y,err,status=channels(v,x,torch.ones(1,dtype=torch.float64,device=DEVICE),prepare(v,e),'w4')
assert status.item()==1 and y.isfinite().all() and y.abs().max()>0 and err.isfinite().all()
assert not any(k=='warp' or k.startswith('warp.') or k=='warpSPHCore' or k.startswith('warpSPHCore.') for k in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr
