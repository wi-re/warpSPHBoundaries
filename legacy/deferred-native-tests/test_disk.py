"""Native disk slots/table channels against independent table and Warp paths."""
import math,os,subprocess,sys
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.disk import disk_channels
from warpSPHBoundaries.edge import warpdisk
from warpSPHBoundaries.edge.disktables import DiskTables,load_disk_tables
from warpSPHBoundaries.edge.warpfused import FusedGroup
from warpSPHBoundaries.scene.scene import DiskArrayRep
from warpSPHBoundaries.scene.fixedadj import fixed_disk_topology

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
PRECISION=os.environ.get('BOUNDARIES_TEST_PRECISION','float64')

@pytest.mark.parametrize('kernel',['w2','w4','lw2','lw4','w2p5','w4p5','cone'])
def test_disk_channels_against_warp_and_numpy_lookup(monkeypatch,kernel):
    if PRECISION=='float32':
        with pytest.raises(NotImplementedError,match='FP32 disk tables'):
            disk_channels([0],[0],[[.1,.2]],[1.],[[0.,0.]],[.3],(kernel,),device=DEVICE,precision=PRECISION)
        return
    wp.init()
    # All radius branches, centre query, full inclusion, support/radius boundary.
    R=np.array([.001,.1,.49,.5,.51,.9,1.,1.1,2.,10.,.2,.4])
    D=np.array([.4,.1,.01,.5,1.2,.8,1.,.5,2.2,9.5,1.2,0.])
    angle=np.linspace(-3.,3.,len(R));h=np.linspace(.3,1.4,len(R));c=np.stack((D*np.cos(angle),D*np.sin(angle)),1)*h[:,None]
    x=torch.zeros((len(R),2),dtype=torch.float64,device=DEVICE);sup=torch.tensor(h,dtype=torch.float64,device=DEVICE)
    centres=torch.tensor(c,dtype=torch.float64,device=DEVICE);radii=torch.tensor(R*h,dtype=torch.float64,device=DEVICE)
    q=torch.arange(len(R),device=DEVICE,dtype=torch.int32);m=q.clone();m[-2]=-1
    groups=(FusedGroup(kernel),)
    expected=warpdisk.disk_channels_device(q,m,x,sup,centres,radii,groups,device=DEVICE,as_float64=True)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Native disk launched Warp')))
    actual=disk_channels(q,m,x,sup,centres,radii,(kernel,),device=DEVICE,precision=PRECISION,as_float64=True)
    scale=expected.abs().amax(0).clamp_min(1e-20)
    budget=3e-6 if PRECISION=='float32' else 2e-12
    assert float(((actual-expected).abs()/scale).max())<=budget
    S,L,cfg=load_disk_tables(kernel)
    # Numpy's independent tensor-Chebyshev evaluation of these same coefficients.
    from warpSPHBoundaries.edge.disktables import PanelTable
    table=object.__new__(DiskTables);table.kname=kernel;table.S={}
    for b in range(2):
        for k in range(3):
            p=object.__new__(PanelTable);p.pa,p.pb,p.na,p.nb=cfg[:4];p.coef=S[b*3+k];table.S[b,k]=p
    p=object.__new__(PanelTable);p.pa,p.pb,p.na,p.nb=cfg[4:];p.coef=L;table.L=p
    raw=table.channels(D,R)
    cx=np.cos(angle);cy=np.sin(angle);cx[-1]=1.;cy[-1]=0.
    ref=np.stack((raw[:,0],raw[:,1]*cx,raw[:,1]*cy,raw[:,2]*cx,raw[:,2]*cy,raw[:,3]*cx*cx+raw[:,4]*cy*cy,(raw[:,3]-raw[:,4])*cx*cy,(raw[:,3]-raw[:,4])*cx*cy,raw[:,3]*cy*cy+raw[:,4]*cx*cx),1)
    ref[-2]=0.
    assert np.max(abs(actual.cpu().numpy()-ref)/np.maximum(np.max(abs(ref),axis=0),1e-20))<=(1e-4 if kernel=='cone' else 5e-6)


def test_disk_slots_exact_order_and_reach(monkeypatch):
    wp.init();rep=DiskArrayRep([[0.,0.],[.45,.1],[-.3,.5]],[.15,.25,.4]).to(DEVICE)
    rng=np.random.default_rng(337);x=torch.tensor(rng.uniform(-1.,1.,(128,2)),device=DEVICE,dtype=torch.float64)
    h=torch.linspace(.1,.4,len(x),device=DEVICE,dtype=torch.float64);valid=torch.ones(len(x),device=DEVICE,dtype=torch.bool);valid[::7]=False
    expected=fixed_disk_topology(rep,x,h,valid,.4)
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native');monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp disk slots')))
    actual=fixed_disk_topology(rep,x,h,valid,.4)
    assert actual.K==expected.K and torch.equal(actual.e,expected.e) and torch.equal(actual.qi,expected.qi)
    distance=torch.linalg.vector_norm(x[:,None]-rep.centres[None],dim=2)
    wanted=(distance<h[:,None]+rep.radii[None]) & valid[:,None]
    ids=torch.arange(len(rep.radii),device=DEVICE)
    present=(actual.e.reshape(-1,actual.K,1)==ids[None,None]).any(1)
    assert torch.equal(present,wanted)


def test_disk_import_and_execution_without_warp():
    if PRECISION=='float32':pytest.skip('Native FP32 disk table accuracy gate is explicitly unsupported')
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native.disk import disk_channels
out=disk_channels([0],[0],[[.1,.2]],[1.],[[0.,0.]],[.3],('w2',),device=DEVICE,precision=PRECISION)
assert out.shape==(1,9) and out.isfinite().all() and out.abs().max()>0
""".replace('device=DEVICE','device='+repr(DEVICE)).replace('precision=PRECISION','precision='+repr(PRECISION))
    result=subprocess.run([sys.executable,'-c',code],env=os.environ,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_disk_provider_complete_primal_and_contact(monkeypatch):
    from warpSPHCore import KernelFunctions,ParticleState
    from warpSPHBoundaries.scene import Scene,Body,AnalyticBoundary,WallOutput
    from warpSPHBoundaries.scene.viscosity import lap_factor
    from warpSPHBoundaries.scene import tensile
    lap_factor(1.,'w2');tensile._register('w2')
    def scene():return Scene([Body(bodyId=0,center=(.15,-.1),angle=.5,reps=[DiskArrayRep([[0.,0.],[.45,.1],[-.3,.5]],[.03,.18,.6])])],DEVICE)
    rng=np.random.default_rng(347);x=torch.tensor(rng.uniform(-1.,1.,(64,2)),device=DEVICE,dtype=torch.float64)
    h=torch.full((64,),.3,device=DEVICE,dtype=torch.float64)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(64,device=DEVICE,dtype=torch.int32))
    a1=torch.tensor(rng.normal(size=(1,64,2)),device=DEVICE,dtype=torch.float64);axes=a1[0];vectors=a1.clone();vectors[0,2]=0.
    def aggregate():return AnalyticBoundary(scene()).aggregate(ps,.3,KernelFunctions.Wendland2,laplacian=True)
    if PRECISION=='float32':
        monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
        with pytest.raises(NotImplementedError,match='FP32 disk tables'):aggregate()
        return
    expected=aggregate();ref=dict(expected.out)
    ref['A']=expected.evaluate((WallOutput('A',0,'a1g1'),),a1)['A'];ref['direction']=expected.dir_extreme(vectors)
    areas=[expected.cone_area(axes,a) for a in (.3,math.pi/2,math.pi)]
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Complete native disk provider launched Warp')))
    actual=aggregate();got=dict(actual.out)
    got['A']=actual.evaluate((WallOutput('A',0,'a1g1'),),a1)['A'];got['direction']=actual.dir_extreme(vectors)
    budget=3e-6 if PRECISION=='float32' else 3e-12
    for k in ref:torch.testing.assert_close(got[k],ref[k],rtol=budget,atol=budget*max(float(ref[k].abs().max()),1e-20))
    for a,refarea in zip((.3,math.pi/2,math.pi),areas):torch.testing.assert_close(actual.cone_area(axes,a),refarea,rtol=0,atol=2e-12)


@pytest.mark.skipif(not DEVICE.startswith('cuda') or PRECISION=='float32',reason='Qualified FP64 CUDA disk provider graph')
def test_disk_provider_capture_replay_and_copy(monkeypatch):
    from warpSPHCore import KernelFunctions,ParticleState
    from warpSPHBoundaries.scene import Scene,Body,AnalyticBoundary,WallOutput
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp disk graph')))
    x=torch.tensor([[.1,.1],[.3,.4],[-.3,.5],[2.,2.]],dtype=torch.float64,device=DEVICE);h=torch.full((4,),.3,dtype=torch.float64,device=DEVICE)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(4,dtype=torch.int32,device=DEVICE))
    scene=Scene([Body(bodyId=0,reps=[DiskArrayRep([[0.,0.],[.45,.1],[-.3,.5]],[.03,.18,.6])])],DEVICE)
    def make():return AnalyticBoundary(scene).aggregate(ps,.3,KernelFunctions.Wendland2)
    axes=torch.ones((4,2),dtype=torch.float64,device=DEVICE);vec=axes[None]
    current=make();outputs=(WallOutput('lam',0,'lam'),WallOutput('G',0,'g0'))
    current.evaluate(outputs);current.cone_area(axes,.4);current.dir_extreme(vec);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result=current.evaluate(outputs);area=current.cone_area(axes,.4);direction=current.dir_extreme(vec)
    x.add_(.07);axes[:,0].mul_(-1.);updated=make();current.copy_from(updated);graph.replay()
    expected=updated.evaluate(outputs)
    for k in result:assert torch.equal(result[k],expected[k])
    assert torch.equal(area,updated.cone_area(axes,.4));assert torch.equal(direction,updated.dir_extreme(vec))


def test_disk_fp32_accuracy_policy_is_explicit():
    with pytest.raises(NotImplementedError,match='FP32 disk tables'):
        disk_channels([0],[0],[[.1,.2]],[1.],[[0.,0.]],[.3],('w4p5',),device=DEVICE,precision='float32')
