"""Polygon delta+ wall quantities against a frozen previous wall implementation.

Reference mode must run in a separate process with PYTHONPATH selecting the
frozen package. It may use historical quadrature/wider arithmetic as an oracle;
none is imported by canonical execution. Evidence belongs outside the checkout.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def fixture(n):
    # Fixed tank, particle queries approaching its four walls and corners.
    k=np.arange(n)
    p=np.array([[0,0],[1,0],[2,0],[2,1],[2,2],[1,2],[0,2],[0,1]],float)
    x=.01+1.98*((k*.6180339887498949)%1)
    d=.005+.395*((k*.4142135623730951)%1)
    q=np.column_stack((x,d))
    side=k%4
    q[side==1]=np.column_stack((2-d[side==1],x[side==1]))
    q[side==2]=np.column_stack((x[side==2],2-d[side==2]))
    q[side==3]=np.column_stack((d[side==3],x[side==3]))
    return p,q,np.full(n,.4)


def reference(args):
    import torch
    import warpSPHBoundaries
    from warpSPHBoundaries import scene as scene_package
    if not hasattr(scene_package, 'AnalyticBoundary'):
        raise RuntimeError('Historical reference mode requires a separately frozen package via PYTHONPATH; the current package has no legacy provider and never falls back')
    from warpSPHCore import ParticleState,KernelFunctions
    from warpSPHBoundaries.scene import Scene,Body,SurfaceRep,AnalyticBoundary
    from warpSPHBoundaries.scene.viscosity import lap_factor
    from warpSPHBoundaries.scene.tensile import tensile_factor
    p,q,h=fixture(args.reference_count)
    # Exactly the selected-type canonical inputs, explicitly widened in the
    # independent historical oracle process, never in the production path.
    p=p.astype(args.precision).astype(float);q=q.astype(args.precision).astype(float)
    h=h.astype(args.precision).astype(float);H=float(h[0]);n=len(q)
    x=torch.tensor(q,dtype=torch.float64,device=args.device)
    ps=ParticleState(positions=x,supports=torch.full((n,),H,dtype=torch.float64,device=args.device),
        masses=torch.ones(n,dtype=torch.float64,device=args.device),kinds=torch.zeros(n,dtype=torch.int32,device=args.device),
        densities=torch.ones(n,dtype=torch.float64,device=args.device))
    family=KernelFunctions.Wendland2 if args.kernel=='w2' else KernelFunctions.Wendland4
    rep=SurfaceRep.polygon(p,solid='outside',conditioned=False)
    owner=AnalyticBoundary(Scene([Body(reps=[rep])],args.device),box_mode='polygon')
    aggregate=owner.aggregate(ps,H,family,laplacian=True)
    out=aggregate.out
    values=dict(lam=out['lam'][0].cpu().numpy(),G=out['G'][0].cpu().numpy(),
        Cov=out['Cov'][0].cpu().numpy(),cover=out['cover'][0].cpu().numpy(),
        lap=lap_factor(H,args.kernel)*out['lap'][0].cpu().numpy(),
        tensile=tensile_factor(H,args.kernel)*out['tens'][0].cpu().numpy())
    axes=torch.tensor(np.column_stack((np.cos(np.arange(n)),np.sin(np.arange(n)))),dtype=torch.float64,device=args.device)
    values['sector']=aggregate.cone_area(axes,np.pi/6)[0].cpu().numpy()
    values['full_area']=aggregate.cone_area(axes,np.pi/6)[1].cpu().numpy()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.output,**values,positions=q,supports=h,source_root=str(Path(warpSPHBoundaries.__file__).resolve().parents[2]),
             reference_revision=args.reference_revision,kernel=args.kernel,input_precision=args.precision)


def requests():
    from warpSPHBoundaries.fluxbridge import Request
    z=(0,0)
    return ((Request(z),)+tuple(Request(z,(j,)) for j in range(2))+
        tuple(Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2))+
        tuple(Request(z,(j,),profile='cone') for j in range(2))+
        tuple(Request(z,(j,j)) for j in range(2))+
        tuple(Request(z,(j,),profile='kernel_power5') for j in range(2))+
        (Request(z,profile='support'),))


def canonical(args):
    import warp as wp
    from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,DeviceSearch
    from fluxbridge_primal import provenance,timed
    from fluxbridge_particle_hash import typed_core_grid
    from fluxbridge_memory import retained_bytes
    from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if args.precision=='float32' else wp.vec3d
    req=requests();rows=[]
    action_terms=args.terms.endswith('-action') or args.terms.endswith('-noslip')
    morris=args.terms.startswith('morris')
    noslip=args.terms.endswith('-noslip')
    if args.terms!='wall':
        from warpSPHBoundaries.fluxbridge import Request,monomials
        if morris:alphas=((0,0),) if args.terms in ('morris','morris-action') else monomials(2,2)
        else:alphas=((2,0),(1,1),(0,2)) if args.terms in ('alpha','alpha-action') else tuple(a for a in monomials(2,4) if sum(a)>=2)
        req=tuple(Request(a,profile='viscosity_morris' if morris else 'viscosity_alpha') for a in alphas)
    report=dict(source=provenance(),scope='Canonical analytic polygon delta+ wall quantities; no full fluid simulation claim',
                kernel=args.kernel,terms=args.terms,requests=[dict(alpha=r.alpha,derivative=r.derivative,profile=r.profile) for r in req],precision=args.precision,device=str(device),device_name=device.name,rows=rows)
    for n in args.counts:
        p,q,h=fixture(n);p=p.astype(args.precision);q=q.astype(args.precision);h=h.astype(args.precision)
        source=wp.array(np.stack((p,np.roll(p,-1,axis=0)),axis=1),dtype=real,device=device)
        x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);r=wp.array(h,dtype=real,device=device)
        # Production Core builder, not validation's host particle-hash fixture.
        grid,width,bound,producer,slots=typed_core_grid(q,h,device,args.precision,domain_min=(-1.,-1.),domain_max=(3.,3.))
        wp.synchronize_device(device);start=perf_counter();g=Geometry.polygon(source,solid='outside');wp.synchronize_device(device)
        geometry_seconds=perf_counter()-start
        start=perf_counter();search=DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,
                cell_capacity=512,device=device);ev=Evaluator(g,req,kernel=args.kernel,precision=args.precision,device=device,search=search)
        # H=.4 and unit-length tank edges admit at most two segment AABBs per
        # query. This is the fixture's bound, not a dense N*E default.
        b=ev.prepare_device(x,r,pair_capacity=2*n);b.launch();wp.synchronize_device(device)
        preparation_seconds=perf_counter()-start;live=b.neighbors.check()
        axes=halves=area=None
        if not action_terms:
            axes=wp.array(np.column_stack((np.cos(np.arange(n)),np.sin(np.arange(n)),np.zeros(n))),dtype=vec,device=device)
            halves=wp.full(n,np.pi/6,dtype=real,device=device);area=wp.empty(n,dtype=real,device=device)
        distance=wp.empty(n,dtype=real,device=device);normal=wp.empty(n,dtype=vec,device=device);feature=wp.empty(n,dtype=int,device=device)
        physical=()
        def contraction():pass
        if action_terms:
            from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels
            import inspect,hashlib
            consumer_path=Path(inspect.getsourcefile(inspect.unwrap(_kernels)))
            report['consumer_source']=dict(path=str(consumer_path),sha256=hashlib.sha256(consumer_path.read_bytes()).hexdigest())
            k=_kernels(args.precision,False,0,0,morris,not noslip)
            velocity=wp.full((n,2),1.,dtype=real,device=device)
            density=wp.full(n,1.,dtype=real,device=device)
            acceleration=wp.empty((n,2),dtype=real,device=device)
            physical=(velocity,density,acceleration)
            if noslip:
                fluid=wp.full((n,2),.01,dtype=real,device=device)
                physical+=(fluid,)
            def contraction():
                if noslip:wp.launch(k.noslip_viscosity,n,[velocity,density,fluid,b.values,normal,distance,r,real(1.),real(1.),real(.01),real(1.),acceleration],device=device)
                elif morris:wp.launch(k.morris_viscosity,n,[velocity,b.values,normal,real(1.),real(.01),acceleration],device=device)
                else:wp.launch(k.alpha_viscosity,n,[velocity,density,r,b.values,normal,real(1.),real(1.),real(0.),real(0.),real(.01),real(2.8213846683502197),False,False,acceleration],device=device)
        def action():
            b.launch()
            if not action_terms:b.sector_area_device(axes,halves,area)
            b.contact_device(distance,normal,feature)
            contraction()
        b.update_device(x,r);action();b.check()
        if physical and not np.isfinite(acceleration.numpy()).all():raise RuntimeError('Nonfinite physical viscosity output')
        with ResidentExecution(device,allocations=True,precision=args.precision) as audit:action()
        full=timed(action,device,args.repeats)
        integration=timed(lambda:b.integrate_into(b.pairs),device,args.repeats)
        reduction=timed(b.reduce_into,device,args.repeats)
        sector_cost=timed(lambda:b.sector_area_device(axes,halves,area),device,args.repeats) if area is not None else None
        contact_cost=timed(lambda:b.contact_device(distance,normal,feature),device,args.repeats)
        contraction_cost=timed(contraction,device,args.repeats) if physical else None
        update=timed(lambda:b.update_device(x,r),device,args.repeats)
        producer_cost=timed(producer,device,args.repeats)
        def refreshed_action():producer();b.update_device(x,r);action()
        refreshed_action()
        with ResidentExecution(device,allocations=True,precision=args.precision) as whole_audit:refreshed_action()
        refreshed=timed(refreshed_action,device,args.repeats)
        b.update_device(x,r);action();b.check()
        wp.synchronize_device(device)
        pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
        if pool:pool.reset_high()
        with AllocationPeak() as peak:
            refreshed_action();wp.synchronize_device(device);native_peak=peak.snapshot()
        pool_peak=pool.snapshot() if pool else None
        row=dict(queries=n,edges=len(p),live_query_edge_interactions=live,geometry_seconds=geometry_seconds,
            prepare_compile_search_seconds=preparation_seconds,core_producer=producer_cost,search_update=update,
            complete_action=full,moments=integration,reduction_winding=reduction,
            physical_viscosity_contraction=contraction_cost,translations='query-centred polynomial weights consumed locally; no staged translation',
            refreshed_action=refreshed,refreshed_launch_inventory=whole_audit.launches,
            sector_area=sector_cost,closest_contact=contact_cost,warmed_native_allocation_peak=native_peak,warmed_cuda_pool=pool_peak,
            analytic_workspace_bytes=b.work_storage.capacity,pair_result_bytes=b.pairs.capacity,
            query_result_bytes=b.values.capacity,sector_contact_result_bytes=sum(a.capacity for a in (area,distance,normal,feature) if a is not None),
            retained_geometry_search_batch_bytes=g.array_bytes+search.array_bytes+b.bytes,
            retained_all_device_bytes=retained_bytes(b,source,x,r,slots,axes,halves,area,distance,normal,feature,physical,device=device),
            storage_breakdown=dict(geometry=g.array_bytes,search=search.array_bytes,adjacency=b.neighbors.array_bytes,
                primitive_workspace=b.work_storage.capacity,pair_results=b.pairs.capacity,query_results=b.values.capacity,
                sector_contact_results=sum(a.capacity for a in (area,distance,normal,feature) if a is not None),
                physical_viscosity_inputs_outputs=sum(a.capacity for a in physical),
                static_plan=retained_bytes(ev.plan,ev.scales,device=device),core_producer=retained_bytes(slots,device=device)),
            output_bytes_per_capacity_interaction=b.pairs.capacity/b.count,
            launch_inventory=audit.launches,storage_note='No retained winding/contact/sector scratch; existing bounded primitive workspace; pair values and requested query outputs are explicit',
            conditioning_note='Published finite polygon checks; no universal conditioning bound')
        seconds=full['median_ms']/1e3;row['complete_M_interactions_s']=live/seconds/1e6
        row['refreshed_M_interactions_s']=live/(refreshed['median_ms']/1e3)/1e6
        row['suspicious_submillion']=row['complete_M_interactions_s']<1
        if args.reference is not None and n==args.reference_count:
            ref=np.load(args.reference);v=b.numpy();data=dict(lam=v[:,0],G=v[:,1:3],Cov=v[:,3:7].reshape(n,2,2),
                cover=v[:,7:9],lap=v[:,9]+v[:,10],tensile=v[:,11:13]/5,full_area=v[:,13],sector=area.numpy())
            errors={}
            for name,values in data.items():
                scale={'lam':0,'G':1,'Cov':0,'cover':1,'lap':2,'tensile':9,'full_area':-2,'sector':-2}[name]
                shape=(n,)+(1,)*(values.ndim-1);factor=h.reshape(shape).astype(float)**scale
                errors[name]=float(np.max(abs((values-ref[name])*factor)/(1+abs(ref[name]*factor))))
            row['historical_reference']=str(args.reference);row['normalized_scaled_errors']=errors
            row['accuracy_passed']=max(errors.values())<= (1e-5 if args.precision=='float32' else 1e-10)
        rows.append(row)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,default=str)+'\n')
        print(json.dumps({k:row[k] for k in ('queries','live_query_edge_interactions','complete_M_interactions_s','analytic_workspace_bytes')}),flush=True)
        print(f'{device} {args.kernel} {args.precision} polygon-wall',flush=True)
    if any(not row.get('accuracy_passed',True) for row in rows):raise RuntimeError('historical wall comparison failed unchanged numerical budget')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('canonical','reference'),default='canonical')
    parser.add_argument('--device',default='cpu');parser.add_argument('--precision',choices=('float32','float64'),default='float32')
    parser.add_argument('--kernel',choices=('w2','w4'),default='w2')
    parser.add_argument('--terms',choices=('wall','alpha','alpha-distance','alpha-action','alpha-noslip','morris','morris-distance','morris-action','morris-noslip'),default='wall')
    parser.add_argument('--counts',type=int,nargs='+',default=[64,32768,262144,1048576])
    parser.add_argument('--reference-count',type=int,default=64);parser.add_argument('--reference',type=Path)
    parser.add_argument('--reference-revision',default='8e03502');parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.terms!='wall' and (args.mode=='reference' or args.reference is not None):
        parser.error('Historical wall reference compares the wall bundle only; alpha uses an independent area oracle')
    if args.mode=='reference':reference(args)
    else:canonical(args)
