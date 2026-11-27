"""ACSPH Eq. (23) wall-completed pressure rate, given fluid div(v) and D^p.

The full ACSPH solver is deliberately not enabled by this operator benchmark.
Fixtures are constructed in the selected type/device. Synchronization/readback
below is explicit measurement, outside resident production actions.
"""
import argparse,hashlib,json,os,statistics,subprocess,sys
from pathlib import Path
from time import perf_counter

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',default='cpu');p.add_argument('--precision',choices=('float32','float64'),default='float32')
p.add_argument('--counts',type=int,nargs='+',default=(4096,16384));p.add_argument('--repeats',type=int,default=5)
p.add_argument('--momentum',action='store_true',help='Measure the completed pressure-rate and signed momentum wall bundle with caller-owned fluid terms')
p.add_argument('--compiler-output',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
os.environ.update(warpSPHCore_PRECISION=a.precision,WARPSPH_FRONTEND_OPERATORS='warp',WARPSPHCORE_OPERATORS='warp',WARPSPHCORE_BACKEND='warp')
import torch,warp as wp
from types import SimpleNamespace as NS
from warpSPH.configurations import ArtificialCompressibleSPHConfig
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
from warpSPH.modules.artificialCompressible.residual import pressureEvolution
from warpSPHCore import KernelFunctions
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool
from fluxbridge_memory import retained_bytes
wp.init();torch.set_num_threads(1);device=wp.get_device(a.device);dtype=getattr(torch,a.precision)

def timed(call):
    samples=[];events=[]
    begin=wp.Event(device,enable_timing=True) if device.is_cuda else None
    end=wp.Event(device,enable_timing=True) if device.is_cuda else None
    for _ in range(a.repeats):
        wp.synchronize_device(device);t=perf_counter()
        if begin:wp.record_event(begin)
        call()
        if end:wp.record_event(end)
        wp.synchronize_device(device);samples.append((perf_counter()-t)*1000)
        if begin:events.append(wp.get_event_elapsed_time(begin,end))
    return dict(median_ms=statistics.median(samples),samples_ms=samples,device_event_ms=events)

def edge_gradient(point,h):
    # Independent validation only: line quadrature of the rectangle identity.
    import mpmath as mp
    with mp.workdps(45):
        x=tuple(mp.mpf(v) for v in point);H=mp.mpf(h);G=[mp.mpf(0),mp.mpf(0)]
        for axis,plane,sign in ((0,0,-1),(0,2,1),(1,0,-1),(1,2,1)):
            off=abs(x[axis]-plane)
            if off>=H:continue
            other=1-axis;extent=mp.sqrt(H*H-off*off)
            lo=max(mp.mpf(0),x[other]-extent);hi=min(mp.mpf(2),x[other]+extent)
            if hi<=lo:continue
            def W(t):
                q=mp.sqrt(off*off+(t-x[other])**2)/H
                return 7/(mp.pi*H*H)*(1-q)**4*(1+4*q)
            cuts=[lo]+([x[other]] if lo<x[other]<hi else [])+[hi]
            G[axis]+=sign*mp.quad(W,cuts)
        return tuple(float(v) for v in G)

rows=[];modules={}
for n in a.counts:
    full=lambda value:torch.full((n,),value,dtype=dtype,device=a.device)
    f=lambda value:torch.tensor(value,dtype=dtype,device=a.device)
    # Binary coordinates are exact in both types; each 16,384-query block
    # repeats the same four-wall distribution for matched scaling.
    i=torch.arange(n,dtype=dtype,device=a.device);s=(i//4096)%4
    x=(i%128+.5)/64;d=((i//128)%32+.5)/64
    q=torch.stack((torch.where(s==1,2-d,torch.where(s==3,d,x)),
                   torch.where(s==0,d,torch.where(s==2,2-d,x))),1).contiguous()
    st=NS(positions=q,supports=full(.5),masses=full(.02),densities=full(2.),
        velocities=f([-.3,.2]).expand(n,2).contiguous(),kinds=torch.zeros(n,dtype=torch.int32,device=a.device))
    cfg=NS(domain=NS(dim=2,min=f([-.5,-.5]),max=f([2.5,2.5]),periodic=torch.zeros(2,dtype=torch.bool,device=a.device)),
        kernel=KernelFunctions.Wendland2,dx=.125,dim=2)
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.
    sc.fluxbridgeDomain=(f([0.,0.]),f([2.,2.]));sc.fluxbridgeOffset=0.;sc.fluxbridgeCellCapacity=512
    if a.momentum:
        st.pressures=full(-.2);nu=full(.017)
        fluid_p=f([.01,.02]).expand(n,2).contiguous();fluid_v=f([-.03,.01]).expand(n,2).contiguous()
        force=f([0.,-.1]).expand(n,2).contiguous()
    div=full(.2);k1=full(64.);k2=full(.03);diff=full(-.04)
    t=perf_counter();wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=a.momentum);wp.synchronize_device(device);preparation=perf_counter()-t
    def contraction():
        rate=pressureEvolution(st,cfg,sc,None,k1,k2,diff,divergence=div)
        if a.momentum:return rate,wall.momentum(st,nu,fluid_p,fluid_v,force)
        return rate
    def complete():wall.batch.launch();return contraction()
    def refresh():st.positions.add_(0.);return contraction()
    with _stream(st):
        complete();refresh();wall.batch.check();live=wall.batch.neighbors.check()
        with ResidentExecution(device,precision=a.precision,allocations=True) as audit:complete()
        with ResidentExecution(device,precision=a.precision,allocations=True) as refresh_audit:refresh()
        cost=timed(complete);moments=timed(lambda:wall.batch.integrate_into(wall.batch.pairs))
        reduction=timed(wall.batch.reduce_into);contraction_cost=timed(contraction)
        producer=timed(lambda:wall.slots.update_device(wp.from_torch(st.positions),wp.from_torch(st.supports)))
        search=timed(lambda:wall.batch.update_device(wall.q,wp.from_torch(st.supports)))
        refreshed=timed(refresh)
        pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
        if pool:pool.reset_high()
        with AllocationPeak() as peak:
            refresh();wp.synchronize_device(device);native_peak=peak.snapshot()
        pool_peak=pool.snapshot() if pool else None
    tensors=(st.positions,st.supports,st.masses,st.densities,st.velocities,st.kinds,
        cfg.domain.min,cfg.domain.max,cfg.domain.periodic,*sc.fluxbridgeDomain,div,k1,k2,diff,*wall.output_views.values())
    if a.momentum:tensors+=(st.pressures,nu,fluid_p,fluid_v,force)
    storage=retained_bytes(wall.batch,wall.slots,wall.q,wall.edges,wall.search,
        tuple(wp.from_torch(v) for v in tensors),device=device)
    assert wall.batch.work_storage.capacity==0 and wall.batch.values.shape[1]==(9 if a.momentum else 2)
    row=dict(queries=n,live_query_edge_interactions=live,prepare_compile_search_seconds=preparation,
        complete_action=cost,moments=moments,deterministic_reduction=reduction,pressure_contraction=contraction_cost,
        core_producer=producer,search_update=search,changed_query_action=refreshed,
        complete_M_interactions_s=live/cost['median_ms']/1000,
        changed_query_M_interactions_s=live/refreshed['median_ms']/1000,
        contraction_M_queries_s=n/contraction_cost['median_ms']/1000,
        retained_all_device_bytes=storage,retained_bytes_per_live_interaction=storage/live,
        analytic_workspace_bytes=0,pair_result_bytes=wall.batch.pairs.capacity,
        query_gradient_bytes=wall.batch.values.capacity,physical_pressure_rate_bytes=wall.outputs['pressure_rate'].capacity,
        physical_acceleration_bytes=wall.outputs['ac_momentum'].capacity if a.momentum else 0,
        launch_inventory=audit.launches,changed_query_launch_inventory=refresh_audit.launches,
        warmed_native_allocation_peak=native_peak,warmed_cuda_pool=pool_peak,
        translations='Local endpoint contractions for requested gradients, first moments and viscosity tensor; no retained translation pack')
    # Explicit diagnostic readbacks; never participate in warmed actions.
    indices=sorted(set(min(n-1,j) for j in (0,63,127,2048,4095,4096,8192,12288,16383)))
    errors=[]
    for j in indices:
        G=edge_gradient(st.positions[j].detach().cpu().tolist(),float(st.supports[j].detach().cpu()))
        vx,vy=st.velocities[j].detach().cpu().tolist();rho=float(st.densities[j].detach().cpu())
        expected=float(k1[j].detach().cpu())*(2*rho*(vx*G[0]+vy*G[1])-rho*float(div[j].detach().cpu()))
        expected+=float(k2[j].detach().cpu())*float(diff[j].detach().cpu())
        got=float(wall.output_views['pressure_rate'][j].detach().cpu())
        errors.append(abs(got-expected)/(1+abs(expected)))
    row['independent_pressure_rate_scaled_error']=max(errors)
    if a.momentum:
        from warpSPHBoundaries.validation.acsph import area_moments
        for j in indices:
            q=st.positions[j].detach().cpu().tolist();h=float(st.supports[j].detach().cpu())
            M=area_moments(q,h);vx,vy=st.velocities[j].detach().cpu().tolist()
            # Default free slip: reflect the closest rectangle feature.
            distances=(q[0],2-q[0],q[1],2-q[1]);feature=min((2,1,3,0),key=lambda k:distances[k]);axis=feature//2
            if axis==0:vy=0.
            else:vx=0.
            rho=float(st.densities[j].detach().cpu());nu_j=float(nu[j].detach().cpu());p_j=float(st.pressures[j].detach().cpu())
            gravity=sc.gravityConfig
            gx,gy=(d*gravity.magnitude if gravity.active else 0. for d in gravity.direction)
            ref_p=fluid_p[j].detach().cpu().tolist();ref_v=fluid_v[j].detach().cpu().tolist();bf=force[j].detach().cpu().tolist()
            expected=[ref_p[0]+ref_v[0]+bf[0]-(2*p_j*M[0]+sc.fluid.restDensity*(gx*M[2]+gy*M[4]))/rho+16*nu_j*sc.fluid.restDensity*(M[6]*vx+M[7]*vy)/rho,
                ref_p[1]+ref_v[1]+bf[1]-(2*p_j*M[1]+sc.fluid.restDensity*(gx*M[3]+gy*M[5]))/rho+16*nu_j*sc.fluid.restDensity*(M[7]*vx+M[8]*vy)/rho]
            actual=wall.output_views['ac_momentum'][j].detach().cpu().tolist()
            errors.extend(abs(a-b)/(1+abs(b)) for a,b in zip(actual,expected))
    row['independent_scaled_error']=max(errors)
    row['independent_oracle_samples']=len(indices)
    assert max(errors)<(1e-5 if a.precision=='float32' else 1e-10)
    row['suspicious_submillion']=row['complete_M_interactions_s']<1
    rows.append(row);print(json.dumps({k:row[k] for k in ('queries','live_query_edge_interactions','complete_M_interactions_s','changed_query_M_interactions_s','analytic_workspace_bytes')}),flush=True)
    for kernel in (*wall.evaluator.api.integration_stages,wall.batch.reduce_polygon,wall.k.pack,wall.k.pressure_rate,*((wall.k.ac_momentum,) if a.momentum else ())):modules[kernel.module.name]=kernel.module
roots=[Path(__import__(name).__file__).resolve().parents[2] for name in ('warpSPH','warpSPHBoundaries','warpSPHCore','warpSPHIntegrators')]
source={str(root):{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'src').rglob('*.py')} for root in roots}
report=dict(momentum=a.momentum,device=str(device),device_name=device.name,precision=a.precision,rows=rows,source=source,
    scope='Analytic wall moments/reduction plus Eqs. (23)/(25) contractions when momentum=True, with caller-owned fluid sums and pressure diffusion. Excludes fluid CSR evaluation and full pseudo-time solve. Shared device access; explicit measurement synchronization.')
if a.compiler_output:
    from fluxbridge_precision_audit import compile_rows
    compiled=compile_rows(NS(output=a.compiler_output,arch=120),a.precision,modules,{})
    for row in compiled:
        path=Path(row['ptx']);ptx=path.with_suffix('.standalone.ptx');ptx.write_bytes(path.read_bytes().rstrip(b'\0'))
        cmd=[str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(ptx),'-o',str(path.with_suffix('.cubin'))]
        result=subprocess.run(cmd,capture_output=True,text=True,check=True);row['static_resources']=result.stdout+result.stderr
    (a.compiler_output/'audit.json').write_text(json.dumps(compiled,indent=2))
    if any(r['unexpected_float_instructions'] for r in compiled):raise RuntimeError('Opposite precision in ACSPH pressure rate path')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
