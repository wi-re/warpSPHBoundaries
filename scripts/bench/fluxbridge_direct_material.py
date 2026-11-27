"""Matched control-only versus expanded material actions; independent oracles.

32 distinct particles per element, fixed source size/support/resolution. The
number of elements grows with N, on a two-dimensional lattice. Search uses the typed Core particle-hash producer. Complete timings include
control updates, Core production, resident search and the complete action. Receipts record all runtime sources.
"""
import argparse,gc,hashlib,json
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_memory import retained_bytes


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
    report=dict(source=provenance(),device=str(device),device_name=device.name,precision=args.precision,rows=[],
        scope=__doc__,warp=wp.__version__,kernel=args.kernel,geometry=args.geometry,query_position=args.query_position,
        workload=f'P{args.resistance_degree} Bernstein resistance; P0-P3 Lagrange skeleton/test; support 1; element spacing 4; 32 particles per element; physical controls differ by element')
    # Hash the loaded package as well as the checkout: PYTHONPATH may select
    # an immutable A/B snapshot rather than this script's current repository.
    boundary=Path(__import__('warpSPHBoundaries').__file__).resolve().parents[2]
    loaded_files={str(p.relative_to(boundary)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((boundary/'src').rglob('*.py')) if '__pycache__' not in p.parts}
    report['boundary_source']=dict(root=str(boundary),files=loaded_files,runtime_sha256=hashlib.sha256(json.dumps(loaded_files,sort_keys=True).encode()).hexdigest())
    core=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    files={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core/'src').rglob('*.py')) if '__pycache__' not in p.parts}
    report['core_source']=dict(root=str(core),files=files,runtime_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    for count in args.counts:
        if count%32:raise ValueError('counts must be multiples of 32')
        elements=count//32;side=int(np.ceil(np.sqrt(elements)));eid=np.arange(elements)
        origins=np.column_stack((eid%side,eid//side))*4
        if args.geometry in ('thin','rotated','small'):
            # The existing conditioning fixture, replicated at fixed resolution.
            # Distinct interior particles use barycentric coordinates, not a
            # concentrated repeated-query throughput probe.
            triangle=np.array([[[0.,0.],[1.,0.],[.2,.03]]])
            a=.24+.02*(np.arange(32)%8);b=.24+.04*(np.arange(32)//8)
            local=np.column_stack((a+.2*b,.03*b))
            if args.geometry=='rotated':
                rotation=np.array([[.8,-.6],[.6,.8]])
                triangle=triangle@rotation;local=local@rotation
            if args.geometry=='small':
                triangle=np.array([[[0.,0.],[.3,0.],[.06,.24]]])
                local=np.column_stack((.3*a+.06*b,.24*b))
        else:
            triangle=np.array([[[0.,0.],[2.,0.],[0.,2.]]])
            local=np.column_stack((.14+.04*(np.arange(32)%8),.14+.04*(np.arange(32)//8)))
        if args.query_position=='exterior':
            if args.geometry=='thin':local[:,1]+=.05
            else:local[:,0]=-.1-.01*(np.arange(32)%8)
        v=(origins[:,None]+triangle).astype(args.precision)
        q=(origins[:,None]+local[None]).reshape(count,2).astype(args.precision)
        qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(count,dtype=real,device=device)
        geometry_start=perf_counter();vw=wp.array(v,dtype=real,device=device);geo=Geometry(vw,2)
        wp.synchronize_device(device);geometry_ms=(perf_counter()-geometry_start)*1000
        grid_start=perf_counter()
        from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
        source_positions=wp.array(q,dtype=real,device=device)
        domain=SimpleNamespace(dim=2,min=wp.full(2,-2.,dtype=real,device=device),max=wp.full(2,side*4+2.,dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
        slots=makeHashMapSlots(count,domain,wp.ones(1,dtype=real,device=device),device=device)
        grid=slots.update_device(source_positions,h)
        wp.synchronize_device(device);grid_ms=(perf_counter()-grid_start)*1000;search_start=perf_counter()
        search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=elements*64,device=device)
        wp.synchronize_device(device);search_ms=(perf_counter()-search_start)*1000
        producer=lambda:slots.update_device(source_positions,h)
        rng=np.random.default_rng(22);A=rng.normal(size=(elements,(args.resistance_degree+1)*(args.resistance_degree+2)//2,2,2))*.2
        D=(A@A.swapaxes(-1,-2)+np.eye(2)*.5).astype(args.precision)
        dw=wp.array(D,dtype=real,device=device)
        u=np.tile(np.array([.3,-.2],dtype=args.precision),(count,1));L=np.tile(np.array([[.1,.2],[-.1,.3]],dtype=args.precision),(count,1,1))
        physical=any(f!='integrals' for f in args.families)
        uw=wp.array(u,dtype=real,device=device) if physical else None;lw=wp.array(L,dtype=real,device=device) if physical else None;mw=wp.full(count,.7,dtype=real,device=device) if physical else None
        for p in args.degrees:
            for family in args.families:
                affine=family=='affine';integrals=family=='integrals'
                if affine and p==0:continue
                n=(p+1)*(p+2)//2;controls=(rng.normal(size=(elements,n,2))*.2).astype(args.precision)
                sw=wp.array(controls,dtype=real,device=device);cls=AffineResistanceMaterial if affine else ResistanceMaterial
                states={};construction={};calls={};outputs={};storage={};update_calls={};search_calls={};complete_calls={}
                for name in args.variants:
                    start=perf_counter();options={'precompute':True} if name=='expanded' else {}
                    m=cls(geo,dw,sw,resistance_degree=args.resistance_degree,velocity_degree=p,**options)
                    o=m.compile(precision=args.precision,device=device,search=search,kernel=args.kernel)
                    b=(o.prepare_integrals_device(qw,h,pair_capacity=count) if integrals else o.prepare_device(qw,h,pair_capacity=count))
                    wp.synchronize_device(device);construction[name]=(perf_counter()-start)*1000
                    states[name]=(m,o,b)
                    calls[name]=b.launch if integrals else ((lambda b=b:b.apply_device(uw,mw,lw)) if affine else (lambda b=b:b.apply_device(uw,mw)))
                    update_calls[name]=lambda o=o:o.update_device(dw,sw)
                    search_calls[name]=lambda b=b:b.update_device(qw,h)
                    def complete(name=name):update_calls[name]();producer();search_calls[name]();calls[name]()
                    complete_calls[name]=complete
                    for _ in range(3):calls[name]()
                    b.check();assert b.batch.neighbors.check()==count
                    outputs[name]=([b.resistance.numpy(),b.forcing.numpy()] if integrals else [b.force.numpy(),b.reaction.numpy(),b.power.numpy()]+([b.gradient_load.numpy(),b.rhs.numpy()] if affine else []))
                    storage[name]=dict(unique_retained_bytes=retained_bytes(m,o,b,slots,source_positions,device=device),source_model_retained_bytes=retained_bytes(m,device=device),compiled_retained_bytes=retained_bytes(o,device=device),physical_input_bytes=sum(a.capacity for a in (uw,lw,mw) if isinstance(a,wp.array)),batch_bytes=b.bytes,
                        integration_workspace_bytes=b.batch.work_storage.capacity,
                        moment_workspace_bytes=b.batch.moments_storage.capacity,interaction_output_bytes=b.batch.pairs.capacity,
                        interaction_output_scalars=b.batch.pairs.shape[1],workspace_rows=b.batch.work.shape[0],workspace_columns=b.batch.work.shape[1])
                    storage[name]['owner_and_active_input_bytes']=retained_bytes(m,o,b,slots,source_positions,uw,lw if affine else None,mw,dw,sw,qw,h,device=device)
                    storage[name]['prepared_forcing_bytes']=getattr(o.material,'forcing_coefficients',sw).capacity if o.material.precompute else 0
                    storage[name]['prepared_forcing_scalars_per_element']=o.material.forcing_coefficients.shape[1]*2 if o.material.precompute else 0
                    storage[name]['wide_field_export_retained']=getattr(m,'_field_export',None) is not None or getattr(o.material,'_field_export',None) is not None
                    storage[name]['query_intermediate_bytes']=b.batch.values.capacity
                    ev=b.batch.evaluator
                    storage[name]['analytic_plan_bytes']=sum(getattr(ev.plan,k).capacity for k in ev.plan._cls.vars
                        if isinstance(getattr(ev.plan,k),wp.array))
                    storage[name]['polynomial_table_entries']=ev.plan.data.shape[0]
                    storage[name]['primitive_records']=ev.plan.primitives.shape[0]
                    if name=='direct':
                        storage[name]['translation_schedule_bytes']=sum(getattr(o.evaluator,k).capacity
                            for k in ('terms','factors','term_offsets') if hasattr(o.evaluator,k))
                samples={name:[] for name in states};event_samples={name:[] for name in states}
                # Interleaved A/B with alternating order. Profile collection is
                # separate; all dependent state executes within each call.
                for repeat in range(0 if args.accuracy_only else args.repeats):
                    for name in (list(states) if repeat%2==0 else list(states)[::-1]):
                        t=timed(calls[name],device,1);samples[name]+=t['samples_ms'];event_samples[name]+=t['device_event_ms']
                errors={};uncertainty={};budget=1e-5 if real==wp.float32 else 1e-10
                if args.oracle:
                    import sys
                    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests/fluxbridge'))
                    from test_triangle_primals import material_oracle
                    for name,out in outputs.items():
                        error=0.;refinement=0.
                        for qi in sorted(set([0,count//2,count-1])):
                            e=qi//32;query=q[qi].astype(float)-origins[e]
                            if integrals:
                                for order in (360,512):
                                    A=np.stack([-material_oracle(v[e].astype(float)-origins[e],D[e],np.zeros_like(controls[e]),query,np.eye(2)[j],np.zeros((2,2)),1.,args.kernel,order,rd=args.resistance_degree,vd=p)[0] for j in range(2)],axis=-1)
                                    rhs=material_oracle(v[e].astype(float)-origins[e],D[e],controls[e],query,np.zeros(2),np.zeros((2,2)),1.,args.kernel,order,rd=args.resistance_degree,vd=p)[0]
                                    if order==360:coarse=(A,rhs)
                                    else:
                                        for actual,truth,lo in zip((out[0][qi],out[1][qi]),(A,rhs),coarse):
                                            error=max(error,float(np.max(abs(actual-truth)/(1+abs(truth)))))
                                            refinement=max(refinement,float(np.max(abs(lo-truth)/(1+abs(truth)))))
                                continue
                            ref=material_oracle(v[e].astype(float)-origins[e],D[e],controls[e],query,u[qi],L[qi] if affine else L[qi]*0,.7,args.kernel,512,rd=args.resistance_degree,vd=p)
                            low=material_oracle(v[e].astype(float)-origins[e],D[e],controls[e],query,u[qi],L[qi] if affine else L[qi]*0,.7,args.kernel,360,rd=args.resistance_degree,vd=p)
                            actual=(out[0][qi],out[3][qi] if affine else ref[1],None,out[2][qi])
                            for j in (0,1,3):
                                error=max(error,float(np.max(abs(actual[j]-ref[j])/(1+abs(ref[j])))))
                                refinement=max(refinement,float(np.max(abs(low[j]-ref[j])/(1+abs(ref[j])))))
                        errors[name]=error;uncertainty[name]=refinement
                reference=outputs.get('expanded',outputs.get('direct',[]))
                comparison=max((float(np.max(abs(a-z)/(1+abs(z)))) for name,out in outputs.items() for a,z in zip(out,reference)),default=0.)
                witnesses=[]
                component_names=('resistance','forcing') if integrals else ('force','reaction','power')+(('gradient','rhs') if affine else ())
                for name,out in outputs.items():
                    for component,(a,z) in enumerate(zip(out,reference)):
                        difference=abs(a-z)/(1+abs(z));position=tuple(int(i) for i in np.unravel_index(difference.argmax(),difference.shape))
                        if float(difference[position])<=budget:continue
                        element=position[0] if not integrals and component==1 else position[0]//32
                        sl=slice(element*32,(element+1)*32)
                        witnesses.append(dict(variant=name,component=component_names[component],index=position,normalized_difference=float(difference[position]),
                            observed=float(a[position]),reference=float(z[position]),element=element,
                            inputs=dict(vertices=v[element].tolist(),resistance=D[element].tolist(),skeleton=controls[element].tolist(),queries=q[sl].tolist(),velocity=u[sl].tolist(),gradient=L[sl].tolist(),support=1.,mass=float(np.asarray(.7,dtype=args.precision)))))
                row=dict(queries=count,elements=elements,interactions=count,degree=p,affine=affine,operator=family,resistance_degree=args.resistance_degree,construction_ms=construction,geometry_prepare_ms=geometry_ms,grid_prepare_ms=grid_ms,search_prepare_ms=search_ms,
                    storage=storage,accuracy=dict(independent_errors=errors,oracle_refinement=uncertainty,expanded_difference=comparison,budget=budget,
                        passed=max([comparison,*errors.values(),*uncertainty.values()])<=budget,comparison_witnesses=witnesses),variants={})
                if args.accuracy_only:
                    report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
                    print(count,p,family,'accuracy only',comparison,len(witnesses),flush=True)
                    del states,outputs,calls,complete_calls,search_calls,update_calls,m,o,b;gc.collect()
                    continue
                for name,(m,o,b) in states.items():
                    stats=dict(samples_ms=samples[name],median_ms=float(np.median(samples[name])),device_event_ms=event_samples[name])
                    stats['wall_M_interactions_s']=count/stats['median_ms']/1000
                    stats['device_M_interactions_s']=count/float(np.median(event_samples[name]))/1000 if device.is_cuda else None
                    search_calls[name]();calls[name]();b.check()
                    counters=audit(calls[name],device)
                    produced=timed(producer,device,args.repeats);search_calls[name]();calls[name]()
                    assert all(counters[k]==0 for k in ('allocations','allocator_calls','readbacks','synchronizations'))
                    update=timed(update_calls[name],device,args.repeats);calls[name]()
                    prep=timed(search_calls[name],device,args.repeats);calls[name]()
                    complete=timed(complete_calls[name],device,args.repeats)
                    complete_audit=audit(complete_calls[name],device)
                    assert all(complete_audit[k]==0 for k in ('allocations','allocator_calls','readbacks','synchronizations'))
                    b.check()
                    stages=kernel_stages(calls[name],device,2) if args.stages else []
                    row['variants'][name]=dict(action=stats,audit=counters,control_update=update,producer=produced,query_search=prep,update_search_action=complete,complete_audit=complete_audit,stages=stages)
                    if device.is_cuda:
                        with wp.ScopedCapture(device=device) as capture:calls[name]()
                        captured=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
                        row['variants'][name]['captured_action']=captured
                report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
                print(count,p,family,row['accuracy'],{k:round(v['action']['wall_M_interactions_s'],3) for k,v in row['variants'].items()},flush=True)
                del states,outputs,calls,complete_calls,search_calls,update_calls,m,o,b;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit('Failed accuracy cells remain unaccepted')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--degrees',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--variants',nargs='+',choices=['expanded','direct'],default=['direct']);p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--families',nargs='+',choices=['point','affine','integrals'],default=['point','affine'])
    p.add_argument('--resistance-degree',type=int,choices=range(4),default=3)
    p.add_argument('--kernel',choices=['w2','w4','w6','cubic'],default='w2')
    p.add_argument('--geometry',choices=['regular','thin','rotated','small'],default='regular',help='clipped regular matrix or the existing whole-support scalar fixtures, with 32 distinct interior particles per element')
    p.add_argument('--query-position',choices=['interior','exterior'],default='interior',help='matched particles inside the source triangle or outside its solid with overlapping support')
    p.add_argument('--oracle',action='store_true');p.add_argument('--stages',action='store_true');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--accuracy-only',action='store_true',help='construct/evaluate and retain actual disagreement inputs without timing actions')
    main(p.parse_args())
