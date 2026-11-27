"""Matched geometric/complement actions on an n_h=4 shallow fluid lattice.

The integer CSR is a benchmark input, not a runtime search implementation.
Production receives the solver's existing Core CSR. Every retained floating
value and all moment/closure work run through the canonical device consumer.
"""
import argparse,json,math,os,hashlib,inspect
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import torch
import warp as wp
from fluxbridge_primal import provenance,timed
from fluxbridge_memory import retained_bytes
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_kernels
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPHCore import AdjacencyList,KernelFunctions
from warpSPHCore.type_config import index_t,offset_t
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',default='cpu');p.add_argument('--precision',default='float32')
p.add_argument('--counts',type=int,nargs='+',default=[32768,262144,1048576]);p.add_argument('--repeats',type=int,default=3)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);wp.init();device=wp.get_device(a.device)
dtype=getattr(torch,a.precision);f=lambda x:torch.tensor(x,dtype=dtype,device=a.device)
consumer_path=Path(inspect.getsourcefile(inspect.unwrap(_kernels)))
report=dict(source=provenance(),consumer_source=dict(path=str(consumer_path),sha256=hashlib.sha256(consumer_path.read_bytes()).hexdigest()),
 device=str(device),device_name=device.name,precision=a.precision,rows=[],
 workload='Eight-row shallow fluid lattice; dx=.1, h=.4, length grows with query count. Existing CSR is an input; no native/AD path.')
for N in a.counts:
 if N%8:raise ValueError('query counts must be multiples of eight')
 nx=N//8;ix=np.repeat(np.arange(nx,dtype=np.int64),8);iy=np.tile(np.arange(8,dtype=np.int64),nx)
 x=np.column_stack(((ix+.5)*.1,(iy+.5)*.1)).astype(a.precision)
 # Include support-touching neighbors; the actual device distance test owns
 # inclusion. This is an exact integer lattice stencil, not a profile rule.
 stencil=tuple((i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16)
 counts=np.zeros(N,dtype=np.int32)
 for dx,dy in stencil:counts+=((ix+dx>=0)&(ix+dx<nx)&(iy+dy>=0)&(iy+dy<8))
 offsets=np.zeros(N,dtype=np.int64);offsets[1:]=np.cumsum(counts[:-1],dtype=np.int64)
 ids=np.empty(int(counts.sum()),dtype=np.int64);cursor=offsets.copy()
 for dx,dy in stencil:
  mask=(ix+dx>=0)&(ix+dx<nx)&(iy+dy>=0)&(iy+dy<8)
  ids[cursor[mask]]=(ix[mask]+dx)*8+iy[mask]+dy;cursor[mask]+=1
 state=SimpleNamespace(positions=f(x),supports=torch.full((N,),.4,dtype=dtype,device=a.device),
  velocities=f(np.column_stack((x[:,1]*(.8-x[:,1]),np.zeros(N)))),densities=torch.ones(N,dtype=dtype,device=a.device),
  masses=torch.full((N,),.01,dtype=dtype,device=a.device),kinds=torch.zeros(N,dtype=torch.int32,device=a.device))
 fluid=torch.full((N,2),.01,dtype=dtype,device=a.device)
 td={wp.int32:torch.int32,wp.int64:torch.int64}
 adj=AdjacencyList(None,torch.tensor(ids,dtype=td[index_t],device=a.device),torch.tensor(counts,device=a.device),torch.tensor(offsets,dtype=td[offset_t],device=a.device),N,N)
 config=SimpleNamespace(domain=SimpleNamespace(min=f([-.5,-.5]),max=f([nx*.1+.5,1.3]),periodic=torch.zeros(2,dtype=torch.bool,device=a.device)),dx=.1,kernel=KernelFunctions.Wendland2)
 scheme=SimpleNamespace(fluxbridgeDomain=(f([0.,0.]),f([nx*.1,.8])),fluxbridgeProjection=True,fluxbridgeWallBC='noSlip',
  fluxbridgeOffset=0.,fluxbridgeCellCapacity=max(512,20*((nx+3)//4+4)),fluid=SimpleNamespace(restDensity=1.,fixedSoundSpeed=10.),
  surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3),gravityConfig=SimpleNamespace(active=False,type=GravityType.Directional,direction=[0.,-1.],magnitude=9.81),
  diffusionParams=SimpleNamespace(inviscid=False,inviscidAlpha=.01,viscidNu=.01,viscousTerm=ViscosityTerm.morris1997),
  analyticWallMass=1.,wallViscosityClosure='noslipMoment',complementMoments=True,morrisCalibration=1.)
 wp.synchronize_device(device);start=perf_counter();wall=resolveFluxBridgeWall(state,config,scheme);wp.synchronize_device(device)
 preparation=perf_counter()-start;live=wall.batch.neighbors.check()
 row=dict(queries=N,live_query_edge_interactions=live,fluid_csr_candidate_visits=int(counts.sum()),preparation_seconds=preparation,
          analytic_workspace_bytes=wall.batch.work_storage.capacity,actions={})
 for complement in (False,True):
  wall.complement_moments=complement
  def action():
   wall.batch.launch();wall.batch.contact_device(wall.distance,wall.normal,wall.feature)
   wall.no_slip_viscosity(state,fluid,adj)
  action()
  if not bool(torch.isfinite(wall.output_views['viscosity']).all()):raise RuntimeError('Nonfinite physical result')
  with ResidentExecution(device,allocations=True,precision=a.precision) as audit:action()
  cost=timed(action,device,a.repeats)
  pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
  if pool:pool.reset_high()
  with AllocationPeak() as peak:action();wp.synchronize_device(device);native_peak=peak.snapshot()
  row['actions']['complement' if complement else 'geometric']=dict(cost=cost,
   M_query_edge_interactions_s=live/(cost['median_ms']/1e3)/1e6,
   M_fluid_csr_visits_s=int(counts.sum())/(cost['median_ms']/1e3)/1e6 if complement else 0,
   launches=audit.launches,native_allocator=native_peak,cuda_pool=pool.snapshot() if pool else None)
 row['retained_device_bytes']=retained_bytes(wall.batch,wall.slots,wall.outputs,wall.q,wall.edges,wall.distance,wall.normal,wall.feature,
  *(wp.from_torch(t) for t in (state.positions,state.supports,state.velocities,state.densities,state.masses,state.kinds,fluid,adj.paddedJ,adj.edgeOffsets,adj.numNeighbors)),device=device)
 report['rows'].append(row);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(row),flush=True)
