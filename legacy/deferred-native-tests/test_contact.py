"""Native polygon contact against Warp and independent world-sector formulas."""
import math,os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHCore import ParticleState,OperationProperties,WarpOperation
from warpSPHBoundaries.scene.scene import Scene,Body,SurfaceRep,BoxRep
from warpSPHBoundaries.scene.fixedadj import fixed_adjacency
from warpSPHBoundaries.scene.fused import FusedWall
from warpSPHBoundaries.scene.cone_area import cone_area_scalar

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('box',[False,True])
@pytest.mark.parametrize('outside',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_native_contact_complete_reference_and_scalar(monkeypatch,box,outside,fixed):
    wp.init()  # Explicit reference-runtime setup; native construction below is guarded.
    solid='outside' if outside else 'inside'
    polygon=np.array([[0.,0.],[1.,0.],[1.,.5],[.5,.5],[.5,1.],[0.,1.]])
    center=np.array([.2,-.3]);angle=.4;R=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    def make():
        rep=BoxRep((0.,0.),(1.,1.),solid) if box else SurfaceRep.polygon(polygon,solid)
        return Scene([Body(bodyId=0,center=center,angle=angle,reps=[rep])],DEVICE)
    rng=np.random.default_rng(331);n=48
    x=torch.tensor(rng.uniform(-1.,2.,(n,2)),device=DEVICE,dtype=torch.float64)
    h=torch.tensor(rng.uniform(.2,.6,n),device=DEVICE,dtype=torch.float64)
    one=torch.ones(n,device=DEVICE,dtype=torch.float64)
    ps=ParticleState(positions=x,supports=h,masses=one,densities=one,kinds=torch.zeros(n,device=DEVICE,dtype=torch.int32))
    pr=OperationProperties(kernel='w2',operation=WarpOperation.Density)
    def wall():
        sc=make();adj=fixed_adjacency(sc,ps,pr,.6) if fixed else sc.adjacency(ps,pr)
        return FusedWall(sc,adj,())
    axes=torch.tensor(rng.normal(size=(n,2)),dtype=torch.float64,device=DEVICE)
    vectors=axes[None].clone();vectors[0,3]=0.
    angles=(.3,math.pi/2,math.pi,4.)
    reference=wall();expected=[reference.cone_area(axes,a) for a in angles];direction=reference.dir_extreme(vectors)
    def reject(*a,**kw):raise AssertionError('Native contact launched Warp')
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native');monkeypatch.setattr(wp,'launch',reject)
    current=wall()
    for a,want in zip(angles,expected):
        actual=current.cone_area(axes,a)
        torch.testing.assert_close(actual,want,rtol=0,atol=1e-12)
        local=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]) if box else polygon
        if outside:local=local[::-1].copy()
        world=local@R.T+center;edges=np.stack((np.arange(len(local)),np.roll(np.arange(len(local)),-1)),1)
        ref=np.array([cone_area_scalar(tuple(q),math.atan2(ax[1],ax[0]),a,float(hh),world,edges,int(outside)) for q,ax,hh in zip(x.cpu().numpy(),axes.cpu().numpy(),h.cpu().numpy())])
        assert np.max(abs(actual[0].cpu().numpy()-ref))<=1e-11
        assert torch.equal(current.cone_area(axes,a),actual)
    torch.testing.assert_close(current.dir_extreme(vectors),direction,rtol=0,atol=1e-12)
    assert current.dir_extreme(vectors)[0,3]==0.

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA contact graph')
def test_native_contact_graph_replay(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp launch')))
    n=4;x=torch.tensor([[.1,.2],[.8,1.1],[2.,2.],[-.2,.4]],device=DEVICE,dtype=torch.float64)
    h=torch.full((n,),.5,device=DEVICE,dtype=torch.float64)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(n,device=DEVICE,dtype=torch.int32))
    sc=Scene([Body(bodyId=0,reps=[SurfaceRep.box((0.,0.),(1.,1.),'outside')])],DEVICE)
    pr=OperationProperties(kernel='w2',operation=WarpOperation.Density)
    def make():return FusedWall(sc,fixed_adjacency(sc,ps,pr,.5),())
    axes=torch.ones((n,2),device=DEVICE,dtype=torch.float64);vec=axes[None]
    current=make();current.cone_area(axes,.4);current.dir_extreme(vec);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):area=current.cone_area(axes,.4);direction=current.dir_extreme(vec)
    axes[:,0].mul_(-1.);x.add_(.1)
    updated=make();current.copy_from(updated);graph.replay()
    assert torch.equal(area,updated.cone_area(axes,.4))
    assert torch.equal(direction,updated.dir_extreme(vec))
