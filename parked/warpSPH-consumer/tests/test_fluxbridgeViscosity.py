from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
import warp as wp
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer
from warpSPH.enumTypes import ViscosityTerm
from warpSPHCore import KernelFunctions
from warpSPH.configurations.moduleConfigurations.gravity import GravityType


def fixture(device,precision,law,closure,bc):
 dtype=getattr(torch,precision);f=lambda x:torch.tensor(x,dtype=dtype,device=device)
 state=SimpleNamespace(positions=f([[-.2,-.85],[-.88,-.86],[0.,0.]]),supports=f([.4]*3),masses=f([.01]*3),densities=f([1.,.97,1.02]),velocities=f([[.3,-.5],[.1,-.2],[.3,.4]]),kinds=torch.zeros(3,dtype=torch.int32,device=device))
 config=SimpleNamespace(domain=SimpleNamespace(min=f([-1.5,-1.5]),max=f([1.5,1.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)),dx=.1,kernel=KernelFunctions.Wendland2)
 scheme=SimpleNamespace(fluxbridgeProjection=True,fluxbridgeBodies=(rectangleContainer(f([-1.,-1.]),f([1.,1.])),),fluid=SimpleNamespace(restDensity=1.,fixedSoundSpeed=10.),surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3),gravityConfig=SimpleNamespace(active=True,type=GravityType.Directional,direction=[0.,-1.],magnitude=9.81),diffusionParams=SimpleNamespace(inviscid=False,inviscidAlpha=.01,viscidNu=.017,viscousTerm=ViscosityTerm.morris1997 if law=='morris' else ViscosityTerm.monaghanGingold),analyticWallMass=.93,wallViscosityClosure=closure,fluxbridgeWallBC=bc,complementMoments=False,morrisCalibration=1.,alphaCalibration=1.)
 return state,config,scheme


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_morris_discrete_complement_on_wall_lattice(device,precision):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 from warpSPHCore import AdjacencyList
 from warpSPHCore.type_config import index_t,offset_t
 state,config,scheme=fixture(device,precision,'morris','noslipMoment','noSlip')
 dtype=state.positions.dtype
 positions=np.array([(i*.1,j*.1-.95) for i in range(-4,5) for j in range(6)])
 N=len(positions)
 state.positions=torch.tensor(positions,dtype=dtype,device=device)
 state.supports=torch.full((N,),.4,dtype=dtype,device=device)
 state.masses=torch.full((N,),.01,dtype=dtype,device=device)
 state.densities=torch.ones(N,dtype=dtype,device=device)
 state.kinds=torch.zeros(N,dtype=torch.int32,device=device)
 state.velocities=torch.stack((state.positions[:,1]+1,(state.positions[:,1]+1).square()),1)
 scheme.complementMoments=True
 index_dtype={wp.int32:torch.int32,wp.int64:torch.int64}[index_t]
 offset_dtype={wp.int32:torch.int32,wp.int64:torch.int64}[offset_t]
 adj=AdjacencyList(None,torch.arange(N,dtype=index_dtype,device=device).repeat(N),torch.full((N,),N,dtype=torch.int32,device=device),torch.arange(N,dtype=offset_dtype,device=device)*N,N,N)
 resolveFluxBridgeWall(state,config,scheme)
 scheme._fluxbridgeWall=None
 wall=resolveFluxBridgeWall(state,config,scheme)
 x=state.positions.cpu().numpy().astype(float);v=state.velocities.cpu().numpy().astype(float)
 h=state.supports.cpu().numpy().astype(float);mass=state.masses.cpu().numpy().astype(float)
 occupancy=wall.evaluator['occupancy'].numpy().astype(float);moments=wall.evaluator['morris_moments'].numpy().astype(float);normal=wall.normal.numpy()[:,:2].astype(float);distance=wall.distance.numpy().astype(float)
 expected=[];fluid=[];blends=[];nu=scheme.diffusionParams.viscidNu;packing=scheme.analyticWallMass
 for i in range(N):
  y=x-x[i];q2=(y*y).sum(1)/h[i]**2;u=np.maximum(1-np.sqrt(q2),0)
  K=-140/np.pi*q2*u**3/(q2+.0025)/h[i]**4
  weight=mass*K
  f=2*nu*(weight[:,None]*(v[i]-v)).sum(0);fluid.append(f)
  d=max(distance[i],h[i]/16);st=d+y@normal[i]
  S0,S1,S2=weight.sum(),(weight*st).sum(),(weight*st*st).sum()
  coverage=np.sum(mass*7/np.pi/h[i]**2*u**4*(1+4*np.sqrt(q2)))+packing*occupancy[i]
  blend=np.clip((coverage-.92)/.05,0,1);blends.append(blend)
  if S0-S1/d<=0 or -S2+d*S1<=0:blend=0
  m0,mx,my,mxx,mxy,myy=moments[i];nx,ny=normal[i]
  m1=nx*mx+ny*my;m2=nx*nx*mxx+2*nx*ny*mxy+ny*ny*myy
  T0=-blend*S0+(1-blend)*packing*m0
  T1=-blend*S1+(1-blend)*packing*(d*m0+m1)
  T2=blend*(-1-S2)+(1-blend)*packing*(d*d*m0+2*d*m1+m2)
  G=T1/d-T0;H=(T2-d*T1)/2
  L=(f-2*nu*G*v[i])/(nu+2*nu*H)
  A=-2*nu*(G*v[i]+H*L)
  expected.append(A if distance[i]<h[i] else np.zeros(2))
 assert min(blends)<.1 and max(blends)>.9
 f=torch.tensor(np.array(fluid),dtype=dtype,device=device)
 result=wall.no_slip_viscosity(state,f,adj)
 budget=1e-5 if precision=='float32' else 1e-10
 np.testing.assert_allclose(result.cpu().numpy(),expected,rtol=budget,atol=budget)
 pointer=result.data_ptr();baseline=result.detach().clone()
 state.velocities.mul_(2);f.mul_(2)
 changed=wall.no_slip_viscosity(state,f,adj)
 assert changed.data_ptr()==pointer
 torch.testing.assert_close(changed,2*baseline,rtol=budget,atol=budget)
 f.zero_()
 damping=wall.no_slip_viscosity(state,f,adj)
 assert float((damping*state.velocities).sum(1).max())<=budget


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_actual_dambreak_rejects_nonpassive_complement(device,precision):
 if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
 import json
 from pathlib import Path
 from warpSPHCore import AdjacencyList
 from warpSPHCore.type_config import index_t,offset_t
 data=json.loads(Path(__file__).with_name('fixtures').joinpath('fluxbridge/morris-invalid-complement.json').read_text())
 state,config,scheme=fixture(device,precision,'morris','noslipMoment','noSlip');dtype=state.positions.dtype
 for name in ('positions','velocities','densities','masses','supports'):setattr(state,name,torch.tensor(data[name],dtype=dtype,device=device))
 N=len(data['positions']);state.kinds=torch.zeros(N,dtype=torch.int32,device=device)
 ed=np.array(data['edges']);lo=ed.min(axis=(0,1));hi=ed.max(axis=(0,1))
 scheme.fluxbridgeBodies=(rectangleContainer(*(torch.tensor(z,dtype=dtype,device=device) for z in (lo,hi))),)
 config.domain.min=torch.tensor(lo-.5,dtype=dtype,device=device);config.domain.max=torch.tensor(hi+.5,dtype=dtype,device=device)
 scheme.fluxbridgeLatticeNormalization=True;scheme.analyticWallMass=data['packing'];scheme.diffusionParams.viscidNu=data['nu'];scheme.morrisCalibration=None
 scheme.complementMoments=True
 td={wp.int32:torch.int32,wp.int64:torch.int64}
 adj=AdjacencyList(None,torch.arange(N,dtype=td[index_t],device=device).repeat(N),torch.full((N,),N,dtype=torch.int32,device=device),torch.arange(N,dtype=td[offset_t],device=device)*N,N,N)
 wall=resolveFluxBridgeWall(state,config,scheme);f=torch.tensor(data['fluid'],dtype=dtype,device=device)
 comp=wall.no_slip_viscosity(state,f,adj)
 comp=comp.detach().clone();wall.complement_moments=False
 geometric=wall.no_slip_viscosity(state,f)
 budget=1e-5 if precision=='float32' else 1e-10
 torch.testing.assert_close(comp[0],geometric[0],rtol=budget,atol=budget)
 assert bool(torch.isfinite(comp).all())
 assert float(comp[0].abs().max())<1000  # recorded unguarded value: 20,257
