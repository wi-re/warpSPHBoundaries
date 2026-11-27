"""ACSPH Michel wall contributions and complete shift/transport proposals.

wall: repeated independent near-wall queries; no particle-particle search.
fluid: growing regular full-tank lattices, actual Core CSR/hash, free-surface
classification/projection, Michel proposal and pressure/vector Taylor remap.
Neither workload advances physical time or rolls BDF history. The live-step
regression and simulations qualify those separately. Unique physical pairs are
counted once, regardless of how many operator passes consume them.
"""
import argparse,hashlib,json,math,os,statistics,subprocess,sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',default='cpu');p.add_argument('--precision',choices=('float32','float64'),default='float32')
p.add_argument('--workload',choices=('wall','fluid'),default='fluid');p.add_argument('--counts',type=int,nargs='+',default=[8192,32768])
p.add_argument('--repeats',type=int,default=5);p.add_argument('--output',type=Path,required=True);p.add_argument('--compiler-output',type=Path)
p.add_argument('--profile-output',type=Path)
a=p.parse_args()
os.environ.update(warpSPHCore_PRECISION=a.precision,WARPSPH_FRONTEND_OPERATORS='warp',WARPSPHCORE_OPERATORS='warp',WARPSPHCORE_BACKEND='warp')
import torch,warp as wp
from types import SimpleNamespace as NS
from warpSPHCore import KernelFunctions
from warpSPH.configurations import ArtificialCompressibleSPHConfig
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall,_stream
from warpSPH.modules.shifting.wrapper import solveShifting
from warpSPH.modules.shifting.michel import computeMichelShift
from warpSPH.modules.shifting.transport import taylorShiftFields
from warpSPHCore.radiusSearch.compactHash._warp_csr import ResidentCSR
from warpSPHBoundaries.validation.acsph import area_moments
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool
from fluxbridge_memory import retained_bytes
wp.init();torch.set_num_threads(1);device=wp.get_device(a.device);dtype=getattr(torch,a.precision)

def timed(call):
    samples=[];walls=[]
    start=wp.Event(device,enable_timing=True) if device.is_cuda else None
    stop=wp.Event(device,enable_timing=True) if device.is_cuda else None
    for _ in range(a.repeats):
        wp.synchronize_device(device);t=perf_counter()
        if start:wp.record_event(start)
        call()
        if stop:wp.record_event(stop)
        wp.synchronize_device(device);walls.append((perf_counter()-t)*1000)
        samples.append(wp.get_event_elapsed_time(start,stop) if start else walls[-1])
    return dict(median_ms=statistics.median(samples),samples_ms=samples,wall_ms=walls)


def wall_reference(q,h,velocity,upper):
    # Validation only: independent boundary quadrature, circle extrema and polar
    # area reference. No runtime primitive/profile schedule is called here.
    import mpmath as mp
    lo=(0.,0.);hi=upper
    distance=[q[1],hi[0]-q[0],hi[1]-q[1],q[0]]
    normals=((0.,1.),(-1.,0.),(0.,-1.),(1.,0.));normal=normals[min(range(4),key=lambda e:distance[e])]
    vn=sum(velocity[k]*normal[k] for k in range(2));rel=[-2*vn*normal[k] for k in range(2)]
    angles=[math.atan2(rel[1],rel[0]),math.atan2(rel[1],rel[0])+math.pi]
    for axis in range(2):
        for plane in (0.,hi[axis]):
            z=(plane-q[axis])/h
            if abs(z)<1:
                angles.extend((math.acos(z),-math.acos(z)) if axis==0 else (math.asin(z),math.pi-math.asin(z)))
    uchar=0.
    for angle in angles:
        e=[math.cos(angle),math.sin(angle)];point=[q[k]+h*e[k] for k in range(2)]
        if any(point[k]<=2e-14*h or point[k]>=hi[k]-2e-14*h for k in range(2)):
            uchar=max(uchar,abs(sum(rel[k]*e[k] for k in range(2))))
    power=[0.,0.]
    with mp.workdps(45):
        for axis,plane,sign in ((0,0.,-1),(0,hi[0],1),(1,0.,-1),(1,hi[1],1)):
            d=abs(mp.mpf(q[axis])-plane);H=mp.mpf(h)
            if d>=H:continue
            other=1-axis;r=mp.sqrt(H*H-d*d);center=mp.mpf(q[other])
            low=max(mp.mpf(0),center-r);high=min(mp.mpf(hi[other]),center+r)
            if high<=low:continue
            def W(t):
                z=mp.sqrt(d*d+(t-center)**2)/H
                return (7/(mp.pi*H*H)*(1-z)**4*(1+4*z))**5
            cuts=[low]+([center] if low<center<high else [])+[high]
            power[axis]+=float(sign*mp.quad(W,cuts))
    moment=area_moments(q,h,lo=lo,hi=hi,order=128)
    return torch.tensor(moment,dtype=torch.float64),torch.tensor(power,dtype=torch.float64),uchar,torch.tensor(rel,dtype=torch.float64)


rows=[];modules={}
for n in a.counts:
    if n<32 or n%32:raise ValueError('counts must be multiples of 32')
    f=lambda value:torch.tensor(value,dtype=dtype,device=a.device)
    full=lambda value:torch.full((n,),value,dtype=dtype,device=a.device)
    if a.workload=='fluid':
        nx=2**(int(math.log2(n))//2);ny=n//nx
        if nx*ny!=n:raise ValueError('fluid counts must describe an exact rectangular lattice')
        index=torch.arange(n,dtype=dtype,device=a.device)
        x=torch.stack(((index%nx+.5)*.125,(index//nx+.5)*.125),1);upper=(nx*.125,ny*.125)
    else:
        base=f([[x,y] for x,y in ((1,.125),(.125,1),(.125,.125),(1.875,.125),(1.875,1),
            (1.875,1.875),(1,1.875),(.125,1.875),(1,1),(.0625,.125),(.125,.0625),(.25,.125),
            (.125,.25),(1.75,.125),(.125,1.75),(1.75,1.75))])
        base=torch.cat((base,base+f([.015625,-.015625])),0);x=base.repeat(n//32,1).contiguous();upper=(2.,2.)
    v=torch.stack((.2+.03*x[:,1],-.1+.02*x[:,0]),1)
    st=NS(positions=x,supports=full(.5),masses=full(.03125),densities=full(2.),velocities=v,
        pressures=2*(upper[1]-x[:,1]),kinds=torch.zeros(n,dtype=torch.int32,device=a.device))
    cfg=NS(kernel=KernelFunctions.Wendland2,dx=.125,dim=2,verletScale=1.5,
        domain=NS(dim=2,min=f([-.5,-.5]),max=f([upper[0]+.5,upper[1]+.5]),periodic=torch.zeros(2,dtype=torch.bool,device=a.device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.;sc._fluxbridgeACStep=True
    sc.surfaceDetectionConfig.active=True;sc.shiftProperties.active=True
    sc.gravityConfig.active=True;sc.gravityConfig.direction=[0.,-1.];sc.gravityConfig.magnitude=1.
    sc.fluxbridgeDomain=(f([0.,0.]),f(upper));sc.fluxbridgeOffset=0.;sc.fluxbridgeCellCapacity=max(512,8*sum(int(z/.125) for z in upper)+64)
    t=perf_counter();wall=resolveFluxBridgeWall(st,cfg,sc)
    delta=torch.full_like(x,.001);p_out=st.pressures.clone();v_out=st.velocities.clone()
    if a.workload=='fluid':
        # A lattice-specific declared capacity, not an inferred host count.
        # The 9x9 square bounds every point in radius 4dx, including self.
        with _stream(st):
            csr=ResidentCSR(wall.grid,n,81*n,store_i=False)
            adj=csr.update(wall.grid,wp.from_torch(st.positions),wp.from_torch(st.supports))
        wall.shift_adjacency=adj
        def proposal():
            dx,neighbors=solveShifting(st,cfg,sc,adj,dt=.0005,returnAdjacency=True)
            p,v=taylorShiftFields(st,dx,cfg,neighbors,wall=wall)
            return dx,p,v
        def complete():
            # Match a newly accepted query generation: one hash/search/moment
            # refresh, not an extra leading integration of the old generation.
            st.positions.add_(0.)
            return proposal()
        refresh=complete
    else:
        def contractions():
            p_out.copy_(st.pressures);v_out.copy_(st.velocities)
            S=wall.shift(st,.2,True);U=wall.characteristic(st)
            wall.remap(st,delta,p_out,v_out)
            return S,U,p_out,v_out
        def complete():wall.batch.launch();return contractions()
        def refresh():st.positions.add_(0.);wall.update(st);return contractions()
    with _stream(st):
        complete();refresh();wall.batch.check()
        if a.workload=='fluid':wall.shift_adjacency.residentOwner.check()
        wp.synchronize_device(device);preparation=perf_counter()-t
        live=wall.batch.neighbors.check()
        scalar_abi={};launch=wp.launch
        def record_abi(kernel,*args,**kwargs):
            real_args={}
            for index,arg in enumerate(kernel.adj.args):
                scalar=getattr(arg.type,'_wp_scalar_type_',arg.type)
                if scalar is float:scalar=wp.float32
                if scalar in (wp.float16,wp.float32,wp.float64):
                    real_args[getattr(arg,'label',str(index))]=scalar.__name__
                    if scalar!=getattr(wp,a.precision):raise AssertionError((kernel.key,real_args))
            if real_args:scalar_abi[kernel.key]=real_args
            return launch(kernel,*args,**kwargs)
        with patch.object(wp,'launch',record_abi):
            with ResidentExecution(device,precision=a.precision,allocations=a.workload=='wall') as guard:complete()
        with ResidentExecution(device,precision=a.precision,allocations=a.workload=='wall') as changed:refresh()
        result=complete()
        cost=timed(complete);resident=timed(proposal if a.workload=='fluid' else contractions)
        changed_cost=cost if a.workload=='fluid' else timed(refresh)
        stages={'moments':timed(lambda:wall.batch.integrate_into(wall.batch.pairs)),
                'reduction':timed(wall.batch.reduce_into),
                'wall_tensile_contraction':timed(lambda:wall.shift(st,.2,True)),
                'wall_characteristic':timed(lambda:wall.characteristic(st))}
        stages['wall_taylor_kernel']=timed(lambda:wall.remap(st,delta,p_out,v_out))
        pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
        if pool:pool.reset_high()
        if device.is_cuda:torch.cuda.reset_peak_memory_stats(st.positions.device)
        with AllocationPeak() as peak:complete();wp.synchronize_device(device);native_peak=peak.snapshot()
        torch_peak=dict(allocated=torch.cuda.memory_allocated(st.positions.device),peak=torch.cuda.max_memory_allocated(st.positions.device)) if device.is_cuda else None
        pool_peak=pool.snapshot() if pool else None
        result=complete()
    # Independent checks are outside every measured/resident action.
    indices=list(range(32)) if a.workload=='wall' else sorted(set((0,nx-1,n//2,n//2+nx//2,n-1)))
    X=st.positions.detach().cpu().double();V=st.velocities.cpu().double();P=st.pressures.cpu().double()
    errors=[];wall_S=wall.shift(st,.2,True).detach().cpu().double().clone();wall_U=wall.characteristic(st).detach().cpu().double().clone()
    if a.workload=='fluid':
        adjacency=wall.shift_adjacency;J=adjacency.paddedJ.cpu();counts=adjacency.numNeighbors.cpu();offsets=adjacency.edgeOffsets.cpu()
        fluid_pairs=sum((nx-abs(i))*(ny-abs(j)) for i in range(-4,5) for j in range(-4,5) if 0<i*i+j*j<16)
        closed_pairs=sum((nx-abs(i))*(ny-abs(j)) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16)
        assert int(counts.sum())==closed_pairs
        raw=computeMichelShift(st,cfg,sc,cfg.domain,adjacency,(st.supports/.125)**3,.0005,iters=1,returnVelocity=True,returnCharacteristic=True)
        uchar=raw[3].cpu().double()
        # Exact full-field maximum for this linear-velocity lattice: the
        # wall-normal reflection dominates the fluid's <=.0125 relative scale.
        global_u=max(2*(.2+.03*(upper[1]-.0625)),2*abs(-.1+.02*.0625),2*abs(-.1+.02*(upper[0]-.0625)))
        assert abs(float(uchar.max())-global_u)/(1+global_u)<(1e-5 if a.precision=='float32' else 1e-10)
        assert not wall.raw_surface_view.any(), 'This full-tank workload should have no free surface'
    else:fluid_pairs=0;closed_pairs=0
    for i in indices:
        q=X[i].tolist();velocity=V[i];M,Q,U,rel=wall_reference(q,.5,velocity.tolist(),upper)
        z=.125/1.897367/.5;W0=7/(math.pi*.5**2)*(1-z)**4*(1+4*z)
        S=M[:2]+.2/(5*W0**4)*Q
        errors.extend((float(((wall_S[i]-S).abs()/(1+S.abs())).max()),abs(float(wall_U[i])-U)/(1+U)))
        gp=M[2:6].reshape(2,2).T@torch.tensor([0.,-2.],dtype=torch.float64)
        gv=torch.outer(rel,M[:2])
        if a.workload=='fluid':
            for j in J[int(offsets[i]):int(offsets[i])+int(counts[i])].tolist():
                d=X[i]-X[j];r=float(d.norm());z=r/.5
                if r==0 or z>=1:continue
                W=7/(math.pi*.5**2)*(1-z)**4*(1+4*z)
                gradient=-140/(math.pi*.5**3)*z*(1-z)**3*d/r
                S+=.125**2*(1+.2*(W/W0)**4)*gradient
                U=max(U,abs(float((V[j]-velocity)@d/r)))
                gp+=.125**2*(P[j]-P[i])*gradient
                gv+=.125**2*torch.outer(V[j]-velocity,gradient)
            cap=2.;norm=float(S.norm());du=-.5*U*(cap*S/norm if 64*.5*norm>=cap else 64*.5*S)
            dx=du*.0005;limit=.5*global_u*.0005
            if float(dx.norm())>limit:dx*=limit/float(dx.norm())
            dx=dx.clamp(-.0625,.0625)
            errors.append(float(((result[0][i].cpu().double()-dx).abs()/(1+dx.abs())).max()))
            # Transport consumes the actual rounded proposal, whose accuracy
            # against the independent shift was checked immediately above.
            applied=result[0][i].cpu().double();actual_p=result[1][i];actual_v=result[2][i]
        else:applied=delta[i].cpu().double();actual_p=result[2][i];actual_v=result[3][i]
        expected_p=P[i]+gp@applied;expected_v=velocity+gv@applied
        errors.extend((float((actual_p.cpu().double()-expected_p).abs()/(1+expected_p.abs())),float(((actual_v.cpu().double()-expected_v).abs()/(1+expected_v.abs())).max())))
    budget=1e-5 if a.precision=='float32' else 1e-10
    assert max(errors)<budget,(n,max(errors))
    unique=fluid_pairs+live if a.workload=='fluid' else 4*n
    retained=retained_bytes(vars(wall),tuple(wp.from_torch(v) for v in (st.positions,st.supports,st.masses,st.densities,st.velocities,st.pressures,st.kinds,delta,p_out,v_out,*result)),device=device)
    profiler=None
    if a.profile_output and device.is_cuda:
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as trace:
                complete();wp.synchronize_device(device)
            kernels=[event.name for event in trace.events() if str(event.device_type).endswith('CUDA')]
            a.profile_output.mkdir(parents=True,exist_ok=True)
            trace.export_chrome_trace(str(a.profile_output/f'{n}.json'))
            profiler=dict(cuda_kernel_launches=len(kernels) if kernels else None,kernels=kernels,
                limitation=None if kernels else 'CUPTI returned no GPU kernel events')
        except RuntimeError as error:
            profiler=dict(cuda_kernel_launches=None,limitation=str(error))
    row=dict(queries=n,unique_interactions=unique,nonself_interior_fluid_pairs=fluid_pairs,csr_pairs_including_self_tangency=closed_pairs,
        live_moment_candidates=live,wall_direction_query_edge_visits=4*n,preparation_compile_search_s=preparation,
        complete=cost,resident_proposal_or_wall_contractions=resident,changed_query=changed_cost,stages=stages,
        complete_M_interactions_s=unique/cost['median_ms']/1000,changed_M_interactions_s=unique/changed_cost['median_ms']/1000,
        max_independent_scaled_error=max(errors),retained_bytes=retained,retained_bytes_per_unique_interaction=retained/unique,
        analytic_workspace_bytes=wall.batch.work_storage.capacity,
        physical_neighbor_list_bytes=wall.shift_adjacency.residentOwner.array_bytes if a.workload=='fluid' else 0,
        analytic_components=wall.batch.values.shape[1],wall_output_bytes=sum(t.capacity for t in wall.outputs.values()),
        native_allocator=native_peak,torch_allocator=torch_peak,cuda_pool=pool_peak,cuda_profiler=profiler,
        real_scalar_kernel_abi=scalar_abi,
        storage_components=dict(particle_hash=wall.slots.array_bytes,pair_moment_results=wall.batch.pairs.capacity,
            query_moments=wall.batch.values.capacity,wall_outputs=sum(t.capacity for t in wall.outputs.values()),
            particle_neighbors=wall.shift_adjacency.residentOwner.array_bytes if a.workload=='fluid' else 0),
        translation_scope='Query-centred analytic moments; translation is fused in the producer, with no separate weights or launch',
        warp_launch_inventory=guard.launches,changed_query_warp_launch_inventory=changed.launches,
        warmed_allocation_free_scope='wall analytic actions only; complete fluid proposal retains ordinary Torch temporaries')
    rows.append(row);print(json.dumps(row),flush=True)
    for record in guard.launches.values():
        name=record['module'];module=wp.get_module(name);modules[name]=module
source={}
for name in ('warpSPH','warpSPHCore','warpSPHBoundaries','warpSPHIntegrators'):
    root=Path(__import__(name).__file__).resolve().parents[2]
    source[str(root)]={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in (root/'src').rglob('*.py')}
report=dict(device=str(device),device_name=device.name,precision=a.precision,workload=a.workload,rows=rows,source=source,
    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope=__doc__)
if a.compiler_output:
    from fluxbridge_precision_audit import compile_rows
    compiled=compile_rows(NS(output=a.compiler_output,arch=120),a.precision,modules,{})
    for row in compiled:
        path=Path(row['ptx']);clean=path.with_suffix('.standalone.ptx');clean.write_bytes(path.read_bytes().rstrip(b'\0'))
        result=subprocess.run([str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(clean),'-o',str(path.with_suffix('.cubin'))],capture_output=True,text=True,check=True)
        row['static_resources']=result.stdout+result.stderr
    (a.compiler_output/'audit.json').write_text(json.dumps(compiled,indent=2))
    assert not any(row['unexpected_float_instructions'] for row in compiled)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
