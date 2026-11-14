"""Actual provider construction and contraction under a run-wide Warp guard."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHCore import ParticleState,OperationProperties,WarpOperation
from warpSPHBoundaries.edge.warpfused import FusedGroup
from warpSPHBoundaries.scene.fused import FusedWall,WallOutput
from warpSPHBoundaries.scene.scene import Scene,Body,SurfaceRep,BoxRep
from warpSPHBoundaries.scene.viscosity import lap_factor
from warpSPHBoundaries.scene import tensile

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('box',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_provider_primal_no_warp_launches(monkeypatch,box,fixed):
    lap_factor(1.,'w2');tensile._register('w2')
    mk=lambda:Scene([Body(bodyId=0,center=(.2,-.3),angle=.4,reps=[BoxRep((-1.,-.1),(1.,.1),'outside') if box else SurfaceRep.box((-1.,-.1),(1.,.1),'outside')]),
                    Body(bodyId=1,center=(2.,.5),angle=-.7,reps=[SurfaceRep.polygon([[0.,0.],[1.,0.],[1.,.5],[.5,.5],[.5,1.],[0.,1.]])])],DEVICE)
    rng=np.random.default_rng(301);n=64
    x=torch.as_tensor(rng.uniform(-1.,3.,(n,2)),device=DEVICE);h=torch.as_tensor(rng.uniform(.3,.6,n),device=DEVICE)
    ps=ParticleState(positions=x,supports=h,masses=torch.ones(n,device=DEVICE,dtype=torch.float64),kinds=torch.zeros(n,device=DEVICE,dtype=torch.int32),densities=torch.ones(n,device=DEVICE,dtype=torch.float64))
    groups=(FusedGroup('w2'),FusedGroup('lw2'),FusedGroup('cone',(3,4)),FusedGroup('w2p5',(3,4)))
    outs=tuple(WallOutput(name,g,kind) for name,g,kind in [('lam',0,'lam'),('G',0,'g0'),('Cov',0,'cov'),('A',0,'a1g1'),('m1',0,'m1'),('lap',1,'lap'),('cover',2,'g0'),('tens',3,'g0')])
    if not box:outs += (WallOutput('m2',0,'m2'),)
    a1=torch.as_tensor(rng.normal(size=(2,n,2)),device=DEVICE)
    from warpSPHBoundaries.scene.fixedadj import fixed_adjacency
    adjacency=lambda sc,ps,pr:fixed_adjacency(sc,ps,pr,.6) if fixed else sc.adjacency(ps,pr)
    sc=mk();pr=OperationProperties(kernel='w2',operation=WarpOperation.Density)
    expected=FusedWall(sc,adjacency(sc,ps,pr),groups).evaluate(outs,a1)
    def reject(*a,**kw):raise AssertionError('Native provider primal launched Warp')
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(wp,'capture_launch',reject);monkeypatch.setattr(wp.Launch,'launch',reject)
    sc=mk();fw=FusedWall(sc,adjacency(sc,ps,pr),groups)
    actual=fw.evaluate(outs,a1)
    for key in expected:
        scale=max(float(expected[key].abs().max()),1.)
        assert float((actual[key]-expected[key]).abs().max())<=1e-12*scale,key
    repeated=fw.evaluate(outs,a1)
    for key in actual:assert torch.equal(repeated[key],actual[key])


def test_provider_cold_table_factory_without_warp_launches():
    import subprocess,sys
    code="""
import os
os.environ['warpSPHCore_PRECISION']='float64'
os.environ['WARPSPHBOUNDARIES_BACKEND']='native'
import warpSPHBoundaries
import torch,warp as wp
from warpSPHCore import ParticleState,OperationProperties,WarpOperation
from warpSPHBoundaries.scene.scene import Scene,Body,BoxRep,_BOX_COEFFS
from warpSPHBoundaries.scene.fused import FusedWall,WallOutput
from warpSPHBoundaries.edge.warpfused import FusedGroup
assert not _BOX_COEFFS

def reject(*args,**kwargs):raise AssertionError('Cold native provider launched Warp')
wp.launch=wp.capture_launch=wp.Launch.launch=reject
x=torch.tensor([[.1,.2],[3.,3.]],dtype=torch.float64,device=DEVICE)
h=torch.ones(2,dtype=torch.float64,device=DEVICE)
ps=ParticleState(positions=x,supports=h,masses=h,kinds=torch.zeros(2,dtype=torch.int32,device=DEVICE),densities=h)
s=Scene([Body(bodyId=0,reps=[BoxRep((-1.,-1.),(1.,1.))])],DEVICE)
p=OperationProperties(kernel='w2',operation=WarpOperation.Density)
f=FusedWall(s,s.adjacency(ps,p),(FusedGroup('w2'),))
y=f.evaluate((WallOutput('lam',0,'lam'),WallOutput('G',0,'g0')))
assert _BOX_COEFFS and y['lam'][0,0]>.5 and y['G'].isfinite().all()
""".replace('DEVICE',repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],env=os.environ,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
