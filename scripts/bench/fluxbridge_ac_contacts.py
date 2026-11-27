"""Requested ACSPH contact geometry: accuracy, full refresh and scaling.

Contact rates count N*E unique query-edge pairs (the complete boundary is
visited for nearest geometry/winding), not support candidates or scalar outputs.
Full geometry actions also recompute the actual twelve-component ACSPH bundle.
Fluid residuals, smoothing and the pseudo-time solve are excluded.
"""
import argparse,hashlib,json,os,statistics,sys,subprocess
from pathlib import Path
from time import perf_counter
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',default='cpu');p.add_argument('--precision',choices=('float32','float64'),default='float32')
p.add_argument('--counts',type=int,nargs='+',default=[32768]);p.add_argument('--repeats',type=int,default=7)
p.add_argument('--compiler-output',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
os.environ.update(warpSPHCore_PRECISION=a.precision,WARPSPH_FRONTEND_OPERATORS='warp',WARPSPHCORE_OPERATORS='warp',WARPSPHCORE_BACKEND='warp')
import torch,warp as wp
from types import SimpleNamespace as NS
from warpSPHCore import KernelFunctions
from warpSPH.configurations import ArtificialCompressibleSPHConfig
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
from warpSPHBoundaries.fluxbridge._device_polygon import kernels
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool
from fluxbridge_memory import retained_bytes
wp.init();torch.set_num_threads(1);device=wp.get_device(a.device);dtype=getattr(torch,a.precision)
def timed(call):
    samples=[];wall=[]
    begin=wp.Event(device,enable_timing=True) if device.is_cuda else None
    end=wp.Event(device,enable_timing=True) if device.is_cuda else None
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
    if n<32 or n%32:raise ValueError('counts must be positive multiples of 32')
    f=lambda v:torch.tensor(v,dtype=dtype,device=a.device)
    full=lambda v:torch.full((n,),v,dtype=dtype,device=a.device)
    template=f([[x,y] for x,y in ((1,.125),(1,1.875),(.125,1),(1.875,1),(.125,.125),
        (1,1),(0,1),(0,0),(2,2),(1,-.125),(-.125,-.125),(2.125,2.125),(2.25,1),
        (.5,1),(1.5,1.5),(1,2.25))])
    template=torch.cat((template,template+f([.03125,-.03125])),0)
    x=template.repeat(n//32,1).contiguous()
    st=NS(positions=x,supports=full(.5),masses=full(.02),densities=full(2.),
          velocities=torch.zeros_like(x),kinds=torch.zeros(n,dtype=torch.int32,device=a.device))
    cfg=NS(kernel=KernelFunctions.Wendland2,dx=.125,dim=2,
        domain=NS(dim=2,min=f([-.5,-.5]),max=f([2.5,2.5]),periodic=torch.zeros(2,dtype=torch.bool,device=a.device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.
    sc.fluxbridgeDomain=(f([0.,0.]),f([2.,2.]));sc.fluxbridgeOffset=0.;sc.fluxbridgeCellCapacity=512
    sc._fluxbridgeACStep=True;sc.surfaceDetectionConfig.active=True
    t=perf_counter();wall=resolveFluxBridgeWall(st,cfg,sc);wp.synchronize_device(device);prep=perf_counter()-t
    before=retained_bytes(vars(wall),tuple(wp.from_torch(v) for v in (x,st.supports)),device=device)
    t=perf_counter();wall.prepare_contact_geometry();got=wall.contact_geometry(st);wp.synchronize_device(device);contact_prep=perf_counter()-t
    def contact():wall.batch.contact_device(wall.distance,wall.normal,wall.feature,solid_support=wall.solid_support)
    def complete():wall.batch.launch();contact()
    def refresh():st.positions.add_(0.);return wall.contact_geometry(st)
    with _stream(st):
        complete();refresh();wall.batch.check();live=wall.batch.neighbors.check()
        with ResidentExecution(device,precision=a.precision,allocations=True) as action:complete()
        with ResidentExecution(device,precision=a.precision,allocations=True) as update:refresh()
        contact_cost=timed(contact);cost=timed(complete);changed=timed(refresh)
        moments=timed(lambda:wall.batch.integrate_into(wall.batch.pairs));reduction=timed(wall.batch.reduce_into)
        pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
        if pool:pool.reset_high()
        with AllocationPeak() as peak:complete();wp.synchronize_device(device);allocation=peak.snapshot()
        pool_peak=pool.snapshot() if pool else None
    # Independent box projection and face-distance reference, diagnostic readback.
    q=st.positions[:32].cpu().double();clamped=q.clamp(0.,2.);r=(q-clamped).norm(dim=1)
    inside=((q>=0)&(q<=2)).all(1)
    planes=torch.stack((q[:,1],2-q[:,0],2-q[:,1],q[:,0]),1)
    faces=torch.stack(((q[:,0]-clamped[:,0]).square()+q[:,1].square(),
        (2-q[:,0]).square()+(q[:,1]-clamped[:,1]).square(),
        (q[:,0]-clamped[:,0]).square()+(2-q[:,1]).square(),
        q[:,0].square()+(q[:,1]-clamped[:,1]).square()),1)
    feature=faces.argmin(1);distance=torch.where(inside,planes.min(1).values,-r)
    axis=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.],[1.,0.,0.]],dtype=torch.float64)
    projected=torch.cat(((clamped-q)/r.clamp_min(1e-100)[:,None],torch.zeros((32,1))),1)
    normal=torch.where(inside[:,None],axis[feature],projected)
    errors=[float(((got[name][:32].cpu().double()-ref).abs()/(1+ref.abs())).max()) for name,ref in (('distance',distance),('normal',normal))]
    assert got['feature'][:32].cpu().tolist()==feature.tolist()
    assert got['solid_support'][:32].cpu().tolist()==(distance<.5).tolist()
    assert max(errors)<(1e-5 if a.precision=='float32' else 1e-10)
    after=retained_bytes(vars(wall),tuple(wp.from_torch(v) for v in (x,st.supports)),device=device)
    physical=sum(t.numel()*t.element_size() for t in got.values())
    assert after-before==physical and wall.batch.work_storage.capacity==0
    row=dict(queries=n,edges=4,contact_query_edge_interactions=4*n,live_moment_candidates=live,
        prepare_compile_search_s=prep,contact_prepare_compile_s=contact_prep,contact=contact_cost,
        complete_geometry=cost,changed_query=changed,moments=moments,reduction=reduction,
        contact_M_interactions_s=4*n/contact_cost['median_ms']/1000,
        complete_geometry_M_interactions_s=4*n/cost['median_ms']/1000,
        changed_query_M_interactions_s=4*n/changed['median_ms']/1000,
        independent_scaled_error=max(errors),contact_result_bytes=physical,contact_bytes_per_query=physical/n,
        retained_bytes_before_contacts=before,retained_bytes_with_contacts=after,analytic_workspace_bytes=0,
        launch_inventory=action.launches,changed_query_launch_inventory=update.launches,
        native_allocator=allocation,cuda_pool=pool_peak)
    rows.append(row);print(json.dumps(row),flush=True)
    for k in (kernels(a.precision).contact,*wall.evaluator.api.integration_stages,wall.batch.reduce_polygon):modules[k.module.name]=k.module
source={}
for name in ('warpSPH','warpSPHBoundaries','warpSPHCore'):
    root=Path(__import__(name).__file__).resolve().parents[2]
    source[str(root)]={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'src').rglob('*.py')}
report=dict(device=str(device),name=device.name,precision=a.precision,rows=rows,source=source,scope=__doc__)
if a.compiler_output:
    from fluxbridge_precision_audit import compile_rows
    compiled=compile_rows(NS(output=a.compiler_output,arch=120),a.precision,modules,{})
    for row in compiled:
        path=Path(row['ptx']);clean=path.with_suffix('.standalone.ptx');clean.write_bytes(path.read_bytes().rstrip(b'\0'))
        result=subprocess.run([str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(clean),'-o',str(path.with_suffix('.cubin'))],capture_output=True,text=True,check=True)
        row['static_resources']=result.stdout+result.stderr
    (a.compiler_output/'audit.json').write_text(json.dumps(compiled,indent=2));assert not any(r['unexpected_float_instructions'] for r in compiled)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
