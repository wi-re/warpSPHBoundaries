"""Complete ACSPH spatial residual on a resolved tank lattice; no pseudo-time solve.

Actual fluid CSR pairs and analytic wall-edge interactions are counted separately.
Diagnostic readback and timing synchronization are explicit, outside production.
"""
import argparse,hashlib,json,math,os,statistics,sys
from pathlib import Path
from time import perf_counter
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',default='cpu');p.add_argument('--precision',choices=('float32','float64'),default='float32')
p.add_argument('--counts',type=int,nargs='+',default=[4096]);p.add_argument('--repeats',type=int,default=5)
p.add_argument('--smoothing',action='store_true',help='Include completed AC-2L on an exactly representable hydrostatic pressure field')
p.add_argument('--wall-cavitation',action='store_true',help='Positive wall pressure with its matched analytic pressure-active continuity coupling')
p.add_argument('--gravity-y',type=float,default=0.,help='Wall continuation gradient for the supplied-pressure workload; nonzero values exercise affine pressure clipping')
p.add_argument('--pressure-step',type=float,default=0.,help='Positive local implicit RK coefficient; requires wall cavitation')
p.add_argument('--compiler-output',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.pressure_step and not a.wall_cavitation:p.error("--pressure-step requires --wall-cavitation")
os.environ.update(warpSPHCore_PRECISION=a.precision,WARPSPH_FRONTEND_OPERATORS='warp',WARPSPHCORE_OPERATORS='warp',WARPSPHCORE_BACKEND='warp')
import torch,warp as wp
from types import SimpleNamespace as NS
from warpSPH.configurations import ArtificialCompressibleSPHConfig
from warpSPH.modules.artificialCompressible.residual import spatialResidual
from warpSPH.modules.artificialCompressible.wp_residual import _resident_kernel
from warpSPH.modules.artificialCompressible.pressureSmoothing import computePressureSmoothing
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
from warpSPHCore import KernelFunctions,SupportScheme,buildVerletList
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool
from warpSPHBoundaries.validation.acsph import area_moments,positive_pressure_moments,pressure_chord_curvature
from fluxbridge_memory import retained_bytes
wp.init();torch.set_num_threads(1);device=wp.get_device(a.device);dtype=getattr(torch,a.precision)
def timed(call):
    samples=[]
    begin=wp.Event(device,enable_timing=True) if device.is_cuda else None
    end=wp.Event(device,enable_timing=True) if device.is_cuda else None
    wall=[]
    for _ in range(a.repeats):
        wp.synchronize_device(device);t=perf_counter()
        if begin:wp.record_event(begin)
        call()
        if end:wp.record_event(end)
        wp.synchronize_device(device);wall.append((perf_counter()-t)*1000)
        samples.append(wp.get_event_elapsed_time(begin,end) if begin else wall[-1])
    return dict(median_ms=statistics.median(samples),samples_ms=samples,wall_ms=wall)
rows=[];modules={}
for n in a.counts:
    nx=2**((n.bit_length()-1)//2)
    if n%nx:raise ValueError('Counts must be divisible by their power-of-two lattice width')
    ny=n//nx
    f=lambda v:torch.tensor(v,dtype=dtype,device=a.device)
    full=lambda v:torch.full((n,),v,dtype=dtype,device=a.device)
    index=torch.arange(n,dtype=dtype,device=a.device)
    x=torch.stack(((index%nx+.5)*.125,(index//nx+.5)*.125),1)
    velocity=torch.stack((.1*torch.sin(x[:,1]),-.13*torch.cos(x[:,0])),1)
    st=NS(positions=x,supports=full(.5),masses=full(2*.125**2),densities=full(2.),
        velocities=velocity,pressures=.2*torch.sin(x[:,0])+.1*torch.cos(x[:,1]),
        kinds=torch.zeros(n,dtype=torch.int32,device=a.device))
    hi=(nx*.125,ny*.125)
    cfg=NS(kernel=KernelFunctions.Wendland2,dx=.125,dim=2,
        domain=NS(dim=2,min=f([-.5,-.5]),max=f([hi[0]+.5,hi[1]+.5]),periodic=torch.zeros(2,dtype=torch.bool,device=a.device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.
    if a.wall_cavitation:sc.acParams.cavitationProjection='wall'
    if a.gravity_y:
        sc.gravityConfig.active=True;sc.gravityConfig.direction=[0.,1. if a.gravity_y>0 else -1.]
        sc.gravityConfig.magnitude=abs(a.gravity_y)
    sc.fluxbridgeDomain=(f([0.,0.]),f(hi));sc.fluxbridgeOffset=0.;sc.fluxbridgeCellCapacity=max(512,8*(nx+ny)+64)
    if a.smoothing:
        st.pressures=2-2*x[:,1]
        sc.gravityConfig.active=True;sc.gravityConfig.direction=[0.,-1.];sc.gravityConfig.magnitude=1.
    nu=.017*(1+.1*torch.sin(x[:,0]));k1=full(64.);k2=full(.03);diff=full(-.04)
    body=f([0.,-.1]).expand(n,2).contiguous()
    t=perf_counter();adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True,acsph_smoothing=a.smoothing)
    def contraction():
        D=computePressureSmoothing(st,cfg,sc,adj) if a.smoothing else diff
        return spatialResidual(st,cfg,sc,adj,k1,k2,D,body,nu,pressure_step=a.pressure_step)
    def complete():wall.batch.launch();return contraction()
    def refresh():st.positions.add_(0.);return contraction()
    with _stream(st):
        complete();refresh();wp.synchronize_device(device);prep=perf_counter()-t
        live=wall.batch.neighbors.check();wall.batch.check()
        fluid_pairs=int(adj.numNeighbors.sum())
        with ResidentExecution(device,precision=a.precision,allocations=True) as audit:complete()
        with ResidentExecution(device,precision=a.precision,allocations=True) as changed:refresh()
        cost=timed(complete);resident=timed(contraction);refreshed=timed(refresh)
        moments=timed(lambda:wall.batch.integrate_into(wall.batch.pairs));reduction=timed(wall.batch.reduce_into)
        smoothing_cost=timed(lambda:computePressureSmoothing(st,cfg,sc,adj)) if a.smoothing else None
        prepared_D=wall.output_views['pressure_smoothing'] if a.smoothing else diff
        residual_only=timed(lambda:spatialResidual(st,cfg,sc,adj,k1,k2,prepared_D,body,nu,pressure_step=a.pressure_step))
        pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
        if pool:pool.reset_high()
        with AllocationPeak() as peak:
            complete();wp.synchronize_device(device);allocation=peak.snapshot()
        pool_peak=pool.snapshot() if pool else None
    all_tensors=(st.positions,st.supports,st.masses,st.densities,st.velocities,st.pressures,st.kinds,
        cfg.domain.min,cfg.domain.max,cfg.domain.periodic,*sc.fluxbridgeDomain,nu,k1,k2,diff,body,
        adj.paddedJ,adj.edgeOffsets,adj.numNeighbors,*wall.output_views.values())
    storage=retained_bytes(wall.batch,wall.slots,wall.q,wall.edges,wall.search,adj,
        tuple(wp.from_torch(t) for t in all_tensors),device=device)
    # Independent sampled pair sums and polar wall area references.
    indices=sorted(set((0,nx-1,n//2,n//2+nx//2,n-1)))
    rate,acc=contraction();got_r=rate.cpu().double();got_a=acc.cpu().double()
    X=x.cpu().double();V=velocity.cpu().double();P=st.pressures.cpu().double();N=nu.cpu().double()
    offsets=adj.edgeOffsets.cpu().tolist();counts=adj.numNeighbors.cpu().tolist();js=adj.paddedJ.cpu().tolist()
    errors=[]
    for i in indices:
        div=0.;fp=torch.zeros(2,dtype=torch.float64);fv=fp.clone()
        for j in js[offsets[i]:offsets[i]+counts[i]]:
            d=X[i]-X[j];r=float(d.norm());z=r/.5
            if r==0 or z>=1:continue
            grad=-140/(math.pi*.5**3)*z*(1-z)**3*d/r
            div+=.125**2*float((V[j]-V[i])@grad)
            fp-=.125**2*(P[j]+P[i])*grad/2
            fv+=.125**2*float((V[i]-V[j])@d)/(r*r+1e-14*.5**2)*8*N[i]*grad
        M=area_moments(X[i].tolist(),.5,hi=hi)
        g=sc.gravityConfig;gx,gy=[d*g.magnitude if g.active else 0. for d in g.direction]
        vx,vy=V[i].tolist();q=X[i].tolist()
        distances=(q[0],hi[0]-q[0],q[1],hi[1]-q[1]);feature=min((2,1,3,0),key=lambda k:distances[k]);axis=feature//2
        if axis==0:vy=0.
        else:vx=0.
        expected=torch.stack((fp[0]+fv[0]-(2*P[i]*M[0]+2*(gx*M[2]+gy*M[4]))/2+16*N[i]*(M[6]*vx+M[7]*vy),
            fp[1]+fv[1]-.1-(2*P[i]*M[1]+2*(gx*M[3]+gy*M[5]))/2+16*N[i]*(M[7]*vx+M[8]*vy)))
        reference_rate=64*2*(2*float(V[i,0]*M[0]+V[i,1]*M[1])-div)+.03*(0. if a.smoothing else -.04)
        if a.wall_cavitation:
            clipped=positive_pressure_moments(X[i].tolist(),.5,float(P[i]),(2*gx,2*gy),hi=hi)
            old=torch.tensor([(2*P[i]*M[0]+2*(gx*M[2]+gy*M[4]))/2,
                              (2*P[i]*M[1]+2*(gx*M[3]+gy*M[5]))/2],dtype=torch.float64)
            new=torch.tensor([(max(float(P[i]),0)*M[0]+clipped[0])/2,
                              (max(float(P[i]),0)*M[1]+clipped[1])/2],dtype=torch.float64)
            expected+=old-new
            cx=(M[0] if P[i]>0 else 0.)+clipped[2]
            cy=(M[1] if P[i]>0 else 0.)+clipped[3]
            reference_rate=64*2*(float(V[i,0]*cx+V[i,1]*cy)-div)+.03*(0. if a.smoothing else -.04)
        if a.pressure_step:
            curve=pressure_chord_curvature(X[i].tolist(),.5,float(P[i]),(2*gx,2*gy),hi=hi)
            diagonal=64*2*sum(float(v)*c for v,c in zip(V[i],curve))
            reference_rate/=1-a.pressure_step*min(diagonal,0.)
        errors.extend((abs(float(got_r[i])-reference_rate)/(1+abs(reference_rate)),float(((got_a[i]-expected).abs()/(1+expected.abs())).max())))
    if a.smoothing:errors.append(float(wall.output_views['pressure_smoothing'].abs().max()))
    assert max(errors)<(1e-5 if a.precision=='float32' else 1e-10),errors
    row=dict(queries=n,fluid_csr_pairs=fluid_pairs,query_edge_interactions=live,preparation_compile_csr_search_s=prep,
        smoothing=smoothing_cost,residual_with_prepared_smoothing=residual_only,complete=cost,contraction=resident,changed_query=refreshed,moments=moments,reduction=reduction,
        complete_M_fluid_plus_wall_interactions_s=(fluid_pairs+live)/cost['median_ms']/1000,
        complete_M_wall_interactions_s=live/cost['median_ms']/1000,
        independent_scaled_error=max(errors),analytic_scratch_bytes=wall.batch.work_storage.capacity,
        retained_device_bytes=storage,physical_output_bytes=sum(v.capacity for v in wall.outputs.values()),
        launch_inventory=audit.launches,changed_query_launch_inventory=changed.launches,native_allocator=allocation,cuda_pool=pool_peak)
    rows.append(row);print(json.dumps(row),flush=True)
    kernel=_resident_kernel(a.precision,True,False,wall.ac_pressure_term,wall.positive_gradient,
        wall.unilateral,wall.edge_relax,wall.morris,wall.moment_viscosity,
        wall.complement_moments,wall.ac_coverage_offset,wall.positive_coupling,wall.pressure_curvature,a.pressure_step>0)
    modules[kernel.module.name]=kernel.module
    if a.smoothing:
        from warpSPH.modules.artificialCompressible.wp_fluxbridgeSmoothing import kernels
        for kernel in kernels(a.precision)[:2]:modules[kernel.module.name]=kernel.module
source={}
for name in ('warpSPH','warpSPHBoundaries','warpSPHCore','warpSPHIntegrators'):
    root=Path(__import__(name).__file__).resolve().parents[2]
    source[str(root)]={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'src').rglob('*.py')}
report=dict(pressure_step=a.pressure_step,smoothing=a.smoothing,wall_cavitation=a.wall_cavitation,gravity_y=a.gravity_y,device=str(device),name=device.name,precision=a.precision,rows=rows,source=source,
    scope='Complete fluid-plus-analytic-wall spatial residual, supplied pressure diffusion; resolved lattice, shared GPU access. Pressure smoothing is included only when smoothing=True; pseudo-time iteration is excluded. Query refresh reuses frozen fluid CSR, appropriate only within its existing validity domain.')
if a.compiler_output:
    from fluxbridge_precision_audit import compile_rows
    import subprocess
    compiled=compile_rows(NS(output=a.compiler_output,arch=120),a.precision,modules,{})
    for row in compiled:
        path=Path(row['ptx']);ptx=path.with_suffix('.standalone.ptx');ptx.write_bytes(path.read_bytes().rstrip(b'\0'))
        result=subprocess.run([str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(ptx),'-o',str(path.with_suffix('.cubin'))],capture_output=True,text=True,check=True)
        row['static_resources']=result.stdout+result.stderr
    (a.compiler_output/'audit.json').write_text(json.dumps(compiled,indent=2))
    assert not any(r['unexpected_float_instructions'] for r in compiled)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
