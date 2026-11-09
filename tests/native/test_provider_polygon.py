"""Actual analytic-provider rectangle dispatch through exact surface geometry."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHCore import ParticleState,KernelFunctions
from warpSPHBoundaries.scene import AnalyticBoundary
from warpSPHBoundaries.scene.scene import Scene,Body,BoxRep,SurfaceRep
from warpSPHBoundaries.scene.fused import WallOutput
from warpSPHBoundaries.edge.precision import IS_F32
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native polygon provider used Warp or a box table')
def state(x,h):
    return ParticleState(positions=x,supports=h,masses=torch.ones(len(x),device=x.device,dtype=x.dtype),densities=torch.ones(len(x),device=x.device,dtype=x.dtype),kinds=torch.zeros(len(x),device=x.device,dtype=torch.int32))
def make(outside=True,polygon=False,periodic=False):
    reps=[SurfaceRep.box((-1.,-.4),(1.,.4),'outside' if outside else 'inside')] if polygon else [BoxRep((-1.,-.4),(1.,.4),'outside' if outside else 'inside')]
    scene=Scene([Body(bodyId=0,center=(.2,-.1),angle=.4,reps=reps),Body(bodyId=1,center=(2.,.5),angle=-.2,reps=[BoxRep((-.3,-.3),(.3,.3)) if not polygon else SurfaceRep.box((-.3,-.3),(.3,.3))])],DEVICE)
    if periodic:
        from warpSPHBoundaries.scene.periodic import Periodic
        scene.setPeriodic(Periodic((-3.,-3.),(3.,3.),(True,True)),.6)
    return AnalyticBoundary(scene,box_mode='polygon' if not polygon else 'table')
@pytest.mark.parametrize('kernel',[KernelFunctions.Wendland2,KernelFunctions.Wendland4])
@pytest.mark.parametrize('outside',[False,True])
@pytest.mark.parametrize('periodic',[False,True])
def test_native_provider_matches_same_surface_model_and_avoids_tables(monkeypatch,kernel,outside,periodic):
    rng=np.random.default_rng(1901);x=torch.tensor(rng.uniform(-.7,1.3,(48,2)),device=DEVICE,dtype=torch.float64);h=torch.tensor(rng.uniform(.3,.6,48),device=DEVICE);ps=state(x,h);a1=torch.tensor(rng.normal(size=(2,48,2)),device=DEVICE);axes=torch.tensor(rng.normal(size=(48,2)),device=DEVICE)
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','warp');ref=make(outside,True,periodic);r=ref.aggregate(ps,.6,kernel,laplacian=True);expected={k:v.clone() for k,v in r.out.items()};expected.update(r.evaluate((WallOutput('A',0,'a1g1'),WallOutput('m1',0,'m1')),a1));cone=r.cone_area(axes,.7).clone();direction=r.dir_extreme(axes[None].expand(2,-1,-1).contiguous()).clone()
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native');monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(wp,'capture_launch',reject);monkeypatch.setattr(wp.Launch,'launch',reject)
    import warpSPHBoundaries.scene.scene as scene_module;monkeypatch.setattr(scene_module,'boxTables',reject)
    provider=make(outside,False,periodic);body=provider.bodies[0];original=body.reps[0];out=provider.aggregate(ps,.6,kernel,laplacian=True);actual=dict(out.out);actual.update(out.evaluate((WallOutput('A',0,'a1g1'),WallOutput('m1',0,'m1')),a1));tol=4e-5 if IS_F32 else 5e-10
    for name in expected:torch.testing.assert_close(actual[name],expected[name],atol=tol,rtol=tol)
    torch.testing.assert_close(out.cone_area(axes,.7),cone,atol=tol,rtol=tol);torch.testing.assert_close(out.dir_extreme(axes[None].expand(2,-1,-1).contiguous()),direction,atol=tol,rtol=tol)
    assert body.reps[0] is original and isinstance(original,BoxRep);assert all(isinstance(rep,SurfaceRep) for ba in out.adj.bodies for rep in ba.repList)
    assert provider.supported() and not provider.supported(False)
    with pytest.raises(NotImplementedError):provider.aggregate(ps,.6,kernel,fixedAdjacency=False)
    target=provider.aggregate(ps,.6,kernel,laplacian=True);target.copy_from(out)
    for name in out.out:torch.testing.assert_close(target.out[name],out.out[name],atol=0,rtol=0)
    # A caller selecting the legacy default still gets that policy.
    assert AnalyticBoundary(provider.scene).box_mode=='table'

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Actual polygon-provider CUDA replay')
@pytest.mark.parametrize('kernel',[KernelFunctions.Wendland2,KernelFunctions.Wendland4])
def test_actual_native_box_pose_and_query_graph(monkeypatch,kernel):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native');monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(wp,'capture_launch',reject);monkeypatch.setattr(wp.Launch,'launch',reject)
    import warpSPHBoundaries.scene.scene as scene_module;monkeypatch.setattr(scene_module,'boxTables',reject)
    x=torch.tensor([[.2,.1],[.6,.2]],device=DEVICE,dtype=torch.float64);h=torch.tensor([.4,.5],device=DEVICE);ps=state(x,h);provider=make();provider.aggregate(ps,.6,kernel,laplacian=True);graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):out=provider.aggregate(ps,.6,kernel,laplacian=True)
    x.add_(.07);provider.bodies[0].center.add_(.03);graph.replay();saved={k:v.clone() for k,v in out.out.items()};expected=provider.aggregate(ps,.6,kernel,laplacian=True)
    for key in saved:torch.testing.assert_close(saved[key],expected.out[key],atol=0,rtol=0)

def test_empty_and_mode_validation(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native');monkeypatch.setattr(wp,'launch',reject);p=make();ps=state(torch.empty((0,2),device=DEVICE,dtype=torch.float64),torch.empty(0,device=DEVICE,dtype=torch.float64));out=p.aggregate(ps,.6,lean=True);assert all(v.numel()==0 for v in out.out.values())
    with pytest.raises(ValueError):AnalyticBoundary(p.scene,box_mode='unsupported')
