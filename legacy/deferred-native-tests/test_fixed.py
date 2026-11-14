"""Fixed slots/indicators against established topology, including boundary cases."""
import os
import pytest
import torch
import warp as wp
from warpSPHBoundaries.scene.scene import SurfaceRep
from warpSPHBoundaries.scene.fixedadj import fixed_topology

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('outside',[False,True])
def test_fixed_slots_indicator_boundary_and_backend_cache(monkeypatch,outside):
    rep=SurfaceRep.polygon([[0.,0.],[1.,0.],[1.,.5],[.5,.5],[.5,1.],[0.,1.]], solid='outside' if outside else 'inside').to(DEVICE)
    gen=torch.Generator().manual_seed(317)
    random=torch.rand((128,2),generator=gen,dtype=torch.float64)*2.-.5
    points=torch.cat((random,torch.tensor([[0.,0.],[.5,0.],[1.,.5],[.5,.5],[.5,1.],[.5,.75],[3.,3.]],dtype=torch.float64))).to(DEVICE)
    h=torch.linspace(.1,.6,len(points),dtype=torch.float64,device=DEVICE)
    valid=torch.ones(len(points),dtype=torch.bool,device=DEVICE);valid[::9]=False
    expected=fixed_topology(rep,points,h,valid,.6)
    def reject(*a,**kw):raise AssertionError('Native fixed topology launched Warp')
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',reject)
    actual=fixed_topology(rep,points,h,valid,.6)
    assert actual.K==expected.K
    assert torch.equal(actual.e,expected.e)
    assert torch.equal(actual.qi,expected.qi)
    torch.testing.assert_close(actual.ind,expected.ind,rtol=0,atol=2e-16)
    assert len(rep._fixedStatic)==2
    assert torch.equal(actual.e.reshape(-1,actual.K)[~valid],torch.full_like(actual.e.reshape(-1,actual.K)[~valid],-1))
    empty=fixed_topology(rep,points[:0],h[:0],valid[:0],.6)
    assert empty.e.numel()==empty.ind.numel()==0

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph replay')
def test_fixed_graph_replay_on_moved_queries(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp launch')))
    rep=SurfaceRep.box((0.,0.),(1.,1.)).to(DEVICE)
    x=torch.tensor([[0.,0.],[.5,.1],[.8,.9],[3.,3.]],dtype=torch.float64,device=DEVICE)
    h=torch.full((4,),.4,dtype=torch.float64,device=DEVICE);valid=torch.ones(4,dtype=torch.bool,device=DEVICE)
    fixed_topology(rep,x,h,valid,.4)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fixed_topology(rep,x,h,valid,.4)
    x.copy_(torch.tensor([[.2,.9],[3.,3.],[.5,.5],[1.,1.]],dtype=torch.float64,device=DEVICE));valid[2]=False
    graph.replay()
    expected=fixed_topology(rep,x,h,valid,.4)
    assert torch.equal(out.e,expected.e)
    assert torch.equal(out.ind,expected.ind)
