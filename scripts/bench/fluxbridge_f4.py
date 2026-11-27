"""F4 matched full-batch/stream execution and differential physical transpose.

Independent validation only uses NumPy/angular or area quadrature. Runtime uses
Core's retained typed hash and the canonical FluxBridge consumers. Each element
has 32 distinct particles; elements grow with batch size. No concentrated-query
stress workload, host numerical fallback, native work or CPU tuning.
"""
import argparse,gc,hashlib,importlib.util,inspect,json,sys
from math import comb
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,Evaluator,Request,PolynomialField,FieldEvaluator,ResistanceMaterial,AffineResistanceMaterial,monomials
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_memory import retained_bytes
from fluxbridge_differential_foundation import polar_moments


def measure(call,device,repeats,I,stages):
    for _ in range(2):call()
    t=timed(call,device,repeats)
    t['wall_M_interactions_s']=I/t['median_ms']/1000
    t['device_M_interactions_s']=I/median(t['device_event_ms'])/1000 if device.is_cuda else None
    t['audit']=audit(call,device)
    assert all(t['audit'][k]==0 for k in ('allocations','allocator_calls','readbacks','synchronizations'))
    if stages:t['stages']=kernel_stages(call,device,1)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:call()
        t['graph']=timed(lambda:wp.capture_launch(capture.graph),device,repeats)
        t['graph']['wall_M_interactions_s']=I/t['graph']['median_ms']/1000
    return t


def unit_weights(degree,q,origin,order):
    alphas=monomials(2,degree);moment=polar_moments(degree,q=q,order=order);weights=np.zeros_like(moment)
    for a,(ax,ay) in enumerate(alphas):
        for bx in range(ax+1):
            for by in range(ay+1):weights[:,a]+=comb(ax,bx)*comb(ay,by)*(q[0]-origin[0])**(ax-bx)*(q[1]-origin[1])**(ay-by)*moment[:,alphas.index((bx,by))]
    return weights


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
    boundary_root=Path(__import__('warpSPHBoundaries').__file__).resolve().parents[2]
    boundary_files={str(p.relative_to(boundary_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((boundary_root/'src').rglob('*.py')) if '__pycache__' not in p.parts}
    core_root=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    core_files={str(p.relative_to(core_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core_root/'src').rglob('*.py')) if '__pycache__' not in p.parts}
    report=dict(source=provenance(),core_source=dict(root=str(core_root),files=core_files,runtime_sha256=hashlib.sha256(json.dumps(core_files,sort_keys=True).encode()).hexdigest()),
        boundary_source=dict(root=str(boundary_root),files=boundary_files,runtime_sha256=hashlib.sha256(json.dumps(boundary_files,sort_keys=True).encode()).hexdigest()),
        scope=__doc__,device=str(device),device_name=device.name,precision=args.precision,warp=wp.__version__,rows=[])
    control=None
    if args.transpose_control:
        name='warpSPHBoundaries.fluxbridge._transpose_control'
        spec=importlib.util.spec_from_file_location(name,args.transpose_control)
        control=importlib.util.module_from_spec(spec);sys.modules[name]=control;spec.loader.exec_module(control)
        report['transpose_control']=dict(path=str(args.transpose_control.resolve()),sha256=hashlib.sha256(args.transpose_control.read_bytes()).hexdigest())
    grouped_control=None
    if args.grouped_control:
        name='warpSPHBoundaries.fluxbridge._grouped_control'
        spec=importlib.util.spec_from_file_location(name,args.grouped_control)
        grouped_control=importlib.util.module_from_spec(spec);sys.modules[name]=grouped_control;spec.loader.exec_module(grouped_control)
        report['grouped_control']=dict(path=str(args.grouped_control.resolve()),sha256=hashlib.sha256(args.grouped_control.read_bytes()).hexdigest())
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    for N in args.counts:
        if N%32:raise ValueError('counts must be multiples of 32')
        E=N//32;side=int(np.ceil(np.sqrt(E)));eid=np.arange(E);corners=np.column_stack((eid%side,eid//side))*4
        local=np.column_stack((.25+.002*(np.arange(32)%8),.25+.004*(np.arange(32)//8)))
        q=(corners[:,None,:]+local).reshape(N,2).astype(args.precision);v=(corners[:,None,:]+[[[0.,0.],[2.,0.],[0.,2.]]]).astype(args.precision)
        source=wp.array(q,dtype=real,device=device);h=wp.ones(N,dtype=real,device=device);x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
        domain=SimpleNamespace(dim=2,min=wp.full(2,-2.,dtype=real,device=device),max=wp.full(2,side*4+2.,dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
        slots=makeHashMapSlots(N,domain,wp.ones(1,dtype=real,device=device),device=device);grid=slots.update_device(source,h)
        geo=Geometry(wp.array(v,dtype=real,device=device),2)
        search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=E*64,device=device)
        producer=lambda:slots.update_device(source,h)
        for op in args.operators:
            start=perf_counter();degree=int(op[-1]) if op[-1].isdigit() else 0;field_op=op.startswith('transpose') or op.startswith('field')
            if op.startswith('raw'):owner=Evaluator(geo,[Request(a) for a in monomials(2,degree)],precision=args.precision,device=device,search=search)
            elif field_op:
                a=monomials(2,degree);rng=np.random.default_rng(33);coeff=rng.normal(size=(E,len(a),2)).astype(args.precision)*.1
                cw=wp.array(coeff,dtype=real,device=device);field=PolynomialField(geo,cw,degree=degree)
                owner=FieldEvaluator(field,differential=op.startswith('transpose'),hessian=op.startswith('transpose'),precision=args.precision,device=device,search=search)
            else:
                rng=np.random.default_rng(22);D=np.broadcast_to(np.array([[2.,.25],[.25,1.]],dtype=args.precision),(E,1,2,2)).copy()
                controls=rng.normal(size=(E,(degree+1)*(degree+2)//2,2)).astype(args.precision)*.1
                Dw=wp.array(D,dtype=real,device=device);sw=wp.array(controls,dtype=real,device=device)
                cls=AffineResistanceMaterial if op.startswith('affine') else ResistanceMaterial
                model=cls(geo,Dw,sw,resistance_degree=0,velocity_degree=degree,precompute=args.expanded)
                owner=model.compile(precision=args.precision,device=device,search=search)
            differential=op.startswith('transpose');transpose=differential or op.startswith('field-transpose');material=op.startswith(('point','affine'));affine=op.startswith('affine')
            b=owner.prepare_device(x,h,pair_capacity=N,**({'transpose':True} if transpose else {}))
            s=owner.prepare_streamed_device(x,h,query_capacity=args.window,pair_capacity=min(args.window,N),transpose=transpose)
            if differential and (grouped_control or args.element_joint or args.atomic_joint or control):
                from fluxbridge_moment_storage import configure
                for bb in [b,*s.batches]:configure(bb,'retained',args.output.parent/'generated')
            if grouped_control and differential:
                if degree!=0:raise ValueError('pinned grouped control is the degree-zero baseline')
                for bb in [b,*s.batches]:
                    bb.transpose_api=grouped_control.transpose_kernels(args.precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),degree)
                    bb.combined_api=grouped_control.grouped_kernels(args.precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),args.grouped_block or 256)
            elif args.grouped_block and differential:
                from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels as channel_kernels
                for bb in [b,*s.batches]:bb.combined_api=channel_kernels(args.precision,degree,args.grouped_block)
            elif args.element_joint and differential:
                from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
                for bb in [b,*s.batches]:
                    bb.combined_api=combined_kernels(args.precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),degree,owner.evaluator.width>=owner.components*len(owner.alphas) and owner.components<=len(owner.derivatives),atomic=False)
            elif args.atomic_joint and differential:
                from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
                for bb in [b,*s.batches]:
                    bb.combined_api=combined_kernels(args.precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),degree,owner.evaluator.width>=owner.components*len(owner.alphas) and owner.components<=len(owner.derivatives),atomic=True)
            if control and differential:
                for bb in [b,*s.batches]:
                    options={'degree':degree} if 'degree' in inspect.signature(control.transpose_kernels).parameters else {}
                    bb.transpose_api=control.transpose_kernels(args.precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),**options)
                    # The pinned host helper preserves the old kernel ABI and
                    # separate forward/transpose path, including stream windows.
                    original=bb.launch
                    def old_launch(*,loads=None,volumes=None,coefficient_loads=None,_b=bb,_launch=original):
                        result=_launch()
                        if loads is not None:control.transpose_into(_b,loads,volumes,coefficient_loads)
                        return result
                    bb.launch=old_launch
                    bb.transpose_device=lambda ell,vol,out,_b=bb:control.transpose_into(_b,ell,vol,out)
            if material:
                u=wp.full((N,2),.3,dtype=real,device=device);mass=wp.full(N,.7,dtype=real,device=device);L=wp.full((N,2,2),.1,dtype=real,device=device)
                action=lambda:b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)
                stream=lambda:s.apply_device(u,mass,L) if affine else s.apply_device(u,mass)
                update=lambda:owner.update_device(Dw,sw)
            elif transpose:
                b.launch();loads={k:wp.full(vv.shape,.13,dtype=vv.dtype,device=device) for k,vv in b.results.items()} if differential else wp.full(b.values.shape,.13,dtype=real,device=device)
                # mat22 fill broadcasts to each scalar, as do the scalar arrays.
                volumes=wp.full(N,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients);sout=wp.empty_like(out)
                action=lambda:b.transpose_device(loads,volumes,out)
                stream=lambda:s.transpose_device(loads,volumes,sout)
                update=lambda:owner.update_coefficients_device(cw)
            else:
                action=b.launch;stream=s.launch
                update=(lambda:owner.update_coefficients_device(cw)) if field_op else (lambda:None)
            search_update=lambda:b.update_device(x,h)
            def combined():return b.launch(loads=loads,volumes=volumes,coefficient_loads=out)
            moment_control=None
            if args.moment_storage!='baseline':
                if not differential:raise ValueError('moment storage controls require a differential joint operator')
                from fluxbridge_moment_storage import configure
                moment_control=configure(b,args.moment_storage,args.output.parent/'generated',None if args.worker_multiplier==1. else int(b.work.shape[0]*args.worker_multiplier))
                for bb in s.batches:configure(bb,args.moment_storage,args.output.parent/'generated')
                # Only the earlier stream/local/shared controls are joint-only.
                # The adopted channel layout and retained baseline support all methods.
            def complete():
                update();producer();search_update()
                if differential and control is None:combined()
                else:
                    if transpose:b.launch()
                    action()
            def streamed():update();producer();stream()
            complete();b.check()
            if args.profile:
                inner=b.batch if material else b
                args.output.parent.mkdir(parents=True,exist_ok=True)
                profile=dict(source=report['source'],core_source=report['core_source'],atomic_joint=args.atomic_joint,element_joint=args.element_joint,grouped_block=args.grouped_block,operator=op,precision=args.precision,device=str(device),queries=N,elements=E,interactions=N,
                    workspace_rows=inner.work.shape[0],workspace_columns=inner.work.shape[1],workspace_bytes=inner.work_storage.capacity,moments_bytes=getattr(inner,'moments_storage',inner.work).capacity,
                    workspace_strides=inner.work.strides,batch_bytes=b.bytes)
                profile['moment_control']=moment_control
                if args.stages:profile['complete_kernel_stages']=kernel_stages(complete,device,1)
                if args.stages and differential and moment_control is None:profile['required_forward']=measure(b.launch,device,args.repeats,N,True)
                if args.transpose_stages and differential:
                    from fluxbridge_transpose_stages import measure_controls,measure_joint_controls
                    control_measure=measure_joint_controls if args.joint_profile else measure_controls
                    profile['transpose_ablations']=control_measure(b,loads,volumes,out,args.repeats,args.output.parent/('controls-'+args.precision+'-'+str(N)+'-'+op))
                args.output.write_text(json.dumps(profile,indent=2)+'\n')
                if device.is_cuda:wp.synchronize_device(device)
                (stream if args.profile=='stream' else combined if args.joint_profile else action)()
                wp.synchronize_device(device)
                return
            streamed();s.check();wp.synchronize_device(device)
            construction=(perf_counter()-start)*1000
            names=('force','power','reaction','dissipation')+(('gradient_load','rhs') if affine else ()) if material else ()
            actual={k:getattr(s,k).numpy() for k in names} if material else ({'transpose':sout.numpy()} if transpose else {k:v.numpy() for k,v in s.outputs.items()})
            target={k:getattr(b,k).numpy() for k in names} if material else ({'transpose':out.numpy()} if transpose else {'values':b.values.numpy()})
            matched=max((float(np.max(abs(actual[k]-z)/(1+abs(z)))) if z.size else 0 for k,z in target.items()),default=0)
            work=0.;independent=0.;refinement=0.
            if material:
                work_lhs=np.sum(s.force.numpy().astype(float)*u.numpy())+np.sum(s.reaction.numpy().astype(float)*owner.material.controls.numpy())
                if affine:work_lhs+=np.sum(s.gradient_load.numpy().astype(float)*L.numpy())
                energy=float(s.dissipation.numpy()[0]);work=abs(work_lhs+energy)/(1+abs(energy))
                sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests/fluxbridge'))
                from test_triangle_primals import material_oracle
                for qi in sorted(set([0,N//2,N-1])):
                    e=qi//32;ql=q[qi].astype(float)-corners[e];vl=v[e].astype(float)-corners[e]
                    refs=[material_oracle(vl,D[e],controls[e],ql,[.3,.3],np.full((2,2),.1) if affine else np.zeros((2,2)),float(np.array(.7,dtype=args.precision)),'w2',order,rd=0,vd=degree) for order in (360,512)]
                    observed=(b.force.numpy()[qi],b.gradient_load.numpy()[qi] if affine else refs[1][1],None,b.power.numpy()[qi])
                    for j in (0,1,3):
                        independent=max(independent,float(np.max(abs(observed[j]-refs[1][j])/(1+abs(refs[1][j])))))
                        refinement=max(refinement,float(np.max(abs(refs[0][j]-refs[1][j])/(1+abs(refs[1][j])))))
            elif transpose:
                lhs=(sum(np.sum(val.numpy().astype(float)*loads[k].numpy()) for k,val in b.results.items()) if differential else np.sum(b.values.numpy().astype(float)*loads.numpy()))*float(np.array(.7,dtype=args.precision))
                rhs=np.sum(out.numpy().astype(float)*owner.coefficients.numpy());work=abs(lhs-rhs)/(1+abs(lhs))
                # Independent angular oracle for every contributing particle of
                # one element; all six differential load types have nonzero work.
                expected=np.zeros((len(a),2));coarse=np.zeros_like(expected);origin=geo.origins.numpy()[0,:2].astype(float)
                for i in range(32):
                    for order,acc in ((128,expected),(64,coarse)):
                        weights=unit_weights(degree,q[i].astype(float),origin,order)
                        ell=np.zeros((6,2));ell[0]=.13;ell[1:3]=.13;ell[3]=.26;ell[4]=.26;ell[5]=.26
                        ell[1,0]+=.13;ell[2,1]+=.13;ell[1,1]+=.13;ell[2,0]-=.13
                        if not differential:ell[1:]=0
                        acc[:]+=weights.T@ell*float(np.array(.7,dtype=args.precision))
                independent=float(np.max(abs(out.numpy()[0]-expected)/(1+abs(expected))));refinement=float(np.max(abs(expected-coarse)/(1+abs(expected))))
            elif field_op or op.startswith('raw'):
                weights=unit_weights(degree,q[0].astype(float),geo.origins.numpy()[0,:2].astype(float),128)
                expected=weights[0]@coeff[0] if field_op else polar_moments(degree,q=q[0].astype(float),order=128)[0]
                independent=float(np.max(abs(b.values.numpy()[0]-expected)/(1+abs(expected))))
            budget=1e-5 if real==wp.float32 else 1e-10
            row=dict(operator=op,atomic_joint=args.atomic_joint,element_joint=args.element_joint,grouped_block=args.grouped_block,queries=N,elements=E,interactions=N,window=min(args.window,N),expanded=args.expanded,
                moment_control=moment_control,
                construction_ms=construction,accuracy=dict(matched=matched,work=work,independent=independent,oracle_refinement=refinement,budget=budget,passed=bool(max(matched,work,independent,refinement)<=budget)),
                storage=dict(batch_bytes=b.bytes,stream_bytes=s.bytes,stream_workspace_bytes=s.workspace_bytes,full_retained_bytes=retained_bytes(owner,b,x,h,slots,device=device),stream_retained_bytes=retained_bytes(owner,s,x,h,slots,device=device),
                    analytic_workspace_bytes=b.work_storage.capacity+(b.moments_storage.capacity if hasattr(b,'moments_storage') and not (getattr(b,'cache_weights',False) and not differential) else 0),
                    retained_weight_bytes=b.field_weights.capacity if hasattr(b,'field_weights') else 0,
                    work_columns=b.work.shape[1],moment_columns=b.moments.shape[1] if hasattr(b,'moments') else 0,workspace_rows=b.work.shape[0],
                    stream_pair_capacity=sum((bb.batch if material else bb).count for bb in s.batches),stream_windows=len(s.windows)))
            for name,call in [('producer',producer),('search',search_update),('full_action',action),('stream_action',stream),('full_complete',complete),('stream_complete',streamed),('coefficient_update',update)]:
                if moment_control is not None and args.moment_storage in ('stream','local','shared') and name=='full_action':continue
                if args.full_timing_only and name.startswith('stream_'):continue
                row[name]=measure(call,device,args.repeats,N,args.stages and name in ('full_action','stream_action','full_complete'))
                if name in ('search','coefficient_update') and transpose:
                    if moment_control is not None:combined()
                    else:b.launch()
            if differential and (moment_control is None or args.moment_storage in ('channel','retained')):row['forward_action']=measure(b.launch,device,args.repeats,N,args.stages)
            if differential and control is None:row['combined_action']=measure(combined,device,args.repeats,N,args.stages)
            if args.transpose_stages and differential:
                from fluxbridge_transpose_stages import measure_controls
                row['transpose_ablations']=measure_controls(b,loads,volumes,out,args.repeats,args.output.parent/('controls-'+args.precision+'-'+str(N)+'-'+op))
            # Search timing advances the batch generation; a transpose always
            # reuses a current launch. Complete calls leave it current as well.
            report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(N,op,row['accuracy'],{k:round(row[k]['wall_M_interactions_s'],3) for k in ('full_action','stream_action','full_complete','stream_complete') if k in row},flush=True)
            del action,stream,complete,streamed,update,search_update,b,s,owner
            gc.collect()
        del grid,slots,search,geo,x,h,source;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit('Unaccepted accuracy cell')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--operators',nargs='+',default=['raw','field3','field-transpose3','transpose0','transpose3','transpose9','point0','point3','affine3'])
    p.add_argument('--grouped-block',type=int,choices=[32,128,256],help='Polynomial joint action with block-local equal-triangle reductions')
    p.add_argument('--moment-storage',choices=['baseline','stream','local','shared','channel','retained'],default='baseline',help='Moment lifetime experiment; not a runtime option')
    p.add_argument('--worker-multiplier',type=float,default=1.,help='Explicit experimental worker-pool scaling; default fixes concurrency')
    p.add_argument('--element-joint',action='store_true',help='Matched element-owned joint control')
    p.add_argument('--atomic-joint',action='store_true',help='Trial COO interaction-parallel joint action with atomic coefficient scatter')
    p.add_argument('--joint-profile',action='store_true',help='Profile the shared forward/physical-transpose launch')
    p.add_argument('--full-timing-only',action='store_true',help='Keep stream accuracy checks but omit stream timing scopes')
    p.add_argument('--transpose-stages',action='store_true',help='Time exact-source interaction suffix ablations; diagnostic outputs only')
    p.add_argument('--grouped-control',type=Path,help='Pinned constant-vector grouped runtime for the P0 regression control')
    p.add_argument('--transpose-control',type=Path,help='Pinned pre-change differential module; transpose only, same shared prepared inputs')
    p.add_argument('--profile',choices=['full','stream']);p.add_argument('--window',type=int,default=65536);p.add_argument('--expanded',action='store_true');p.add_argument('--repeats',type=int,default=5);p.add_argument('--stages',action='store_true');p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
