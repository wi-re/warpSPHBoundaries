"""Ordinary native FP32 box topology: independent geometry and changed inputs.

Tiny discrete/algebraic fixtures intentionally omit trajectory video. Topology
has no continuous derivative; downstream evaluators must retain live inputs.
"""
import os
import pytest
import torch
from warpSPHBoundaries.scene.scene import SurfaceRep
from warpSPHBoundaries.scene.fixedadj import fixed_topology

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')


def data(outside):
    rep=SurfaceRep.box((-.5,-.5),(.5,.5),solid='outside' if outside else 'inside').to(DEVICE)
    g=torch.Generator().manual_seed(831)
    x=torch.cat((torch.tensor([[0.,0.],[-.5,0.],[-.5,-.5],[.5,.5],[1.,1.]],dtype=torch.float32),torch.rand((511,2),generator=g)*2-1)).to(DEVICE)
    h=torch.linspace(.0625,.1875,len(x),dtype=torch.float32,device=DEVICE)
    valid=torch.ones(len(x),dtype=torch.bool,device=DEVICE);valid[18::19]=False
    return rep,x,h,valid


def reference(rep,x,h,valid):
    p=x.double();v=rep.vertices.double();a=v[rep.edges[:,0].long()];b=v[rep.edges[:,1].long()];edge=b-a
    rel=p[:,None]-a[None];u=(rel*edge).sum(2)/edge.square().sum(1)[None];u=u.clamp(0,1)
    distance=(rel-u[:,:,None]*edge).norm(dim=2)
    selected=(distance<h.double()[:,None])&valid[:,None]
    inside=(p.abs()<.5).all(1);boundary=(p.abs()<=.5).all(1)&(p.abs()==.5).any(1);corner=(p.abs()==.5).all(1)
    indicator=inside.double()+boundary.double()*.5-corner.double()*.25
    if rep.background:indicator=1-indicator
    return selected,indicator*valid


@pytest.mark.parametrize('outside',[False,True])
def test_fp32_box_slots_and_indicators(monkeypatch,outside):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    rep,x,h,valid=data(outside)
    out=fixed_topology(rep,x,h,valid,.25,dtype=torch.float32)
    expected,indicator=reference(rep,x,h,valid)
    assert out.ind.dtype==torch.float32
    for edge in range(4):assert torch.equal((out.e.reshape(-1,out.K)==edge).any(1),expected[:,edge])
    torch.testing.assert_close(out.ind.double(),indicator,rtol=0,atol=6e-8)
    wide=fixed_topology(rep,x.double(),h.double(),valid,.25)
    assert torch.equal(out.e,wide.e) and torch.equal(out.qi,wide.qi)
    torch.testing.assert_close(out.ind.double(),wide.ind,rtol=0,atol=6e-8)
    assert len(rep._fixedStatic)==2
    empty=fixed_topology(rep,x[:0],h[:0],valid[:0],.25,dtype=torch.float32)
    assert empty.e.numel()==empty.ind.numel()==0


def test_fp32_geometry_rebuild(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    rep,x,h,valid=data(False)
    previous=fixed_topology(rep,x,h,valid,.25,dtype=torch.float32)
    rep.vertices.add_(rep.vertices.new_tensor([.0625,-.125]))
    changed=fixed_topology(rep,x,h,valid,.25,dtype=torch.float32)
    wide=fixed_topology(rep,x.double(),h.double(),valid,.25)
    assert not torch.equal(previous.e,changed.e)
    assert torch.equal(changed.e,wide.e)
    torch.testing.assert_close(changed.ind.double(),wide.ind,rtol=0,atol=6e-8)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA capture requires CUDA')
def test_fp32_topology_changed_input_capture(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    rep,x,h,valid=data(False)
    fixed_topology(rep,x,h,valid,.25,dtype=torch.float32);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fixed_topology(rep,x,h,valid,.25,dtype=torch.float32)
    x.add_(.03125);h.mul_(.75);valid[::7]=False
    graph.replay()
    expected=fixed_topology(rep,x,h,valid,.25,dtype=torch.float32)
    assert torch.equal(out.e,expected.e) and torch.equal(out.ind,expected.ind)


def test_automatic_topology_precision_scope(monkeypatch):
    from warpSPHBoundaries.scene.fixedadj import _topology_precision
    from warpSPHBoundaries.scene.scene import Scene, Body, BoxRep
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    body=Body(reps=[BoxRep((-.5,-.5),(.5,.5))]);scene=Scene([body],DEVICE)
    assert _topology_precision(scene,'polygon',torch.float32)==torch.float32
    assert _topology_precision(scene,'polygon',torch.float64)==torch.float64
    assert _topology_precision(scene,'table',torch.float32)==torch.float64
    body.periodic=object()
    assert _topology_precision(scene,'polygon',torch.float32)==torch.float64
    body.periodic=None;body.reps.append(SurfaceRep.box((-.25,-.25),(.25,.25)))
    assert _topology_precision(scene,'polygon',torch.float32)==torch.float64
    body.reps.pop();monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','warp')
    assert _topology_precision(scene,'polygon',torch.float32)==torch.float64
