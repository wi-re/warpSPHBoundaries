"""Matched control-only versus expanded material actions; independent oracles.

32 distinct particles per element, fixed source size/support/resolution. The
number of elements grows with N, on a two-dimensional lattice. Search uses an
explicit validation particle-grid producer; its host construction is NOT timed
or part of the resident execution claim. Receipts record all runtime sources.
"""
import argparse,gc,hashlib,json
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
        scope=__doc__,warp=wp.__version__,kernel=args.kernel,workload='P3 Bernstein resistance; P0-P3 Lagrange skeleton/test; support 1; triangle legs 2; element spacing 4; 32 particles per element; physical controls differ by element')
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
        v=(origins[:,None]+np.array([[[0.,0.],[2.,0.],[0.,2.]]])).astype(args.precision)
        local=np.column_stack((.14+.04*(np.arange(32)%8),.14+.04*(np.arange(32)//8)))
        q=(origins[:,None]+local[None]).reshape(count,2).astype(args.precision)
        qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(count,dtype=real,device=device)
        vw=wp.array(v,dtype=real,device=device);geo=Geometry(vw,2)
        grid=ParticleHashFixture(q,np.ones(count,dtype=args.precision),precision=args.precision,device=device,qmin=(-2.,-2.),cells=(side*4+6,side*4+6))
        search=DeviceSearch(geo,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=elements*64,device=device)
        rng=np.random.default_rng(22);A=rng.normal(size=(elements,10,2,2))*.2
        D=(A@A.swapaxes(-1,-2)+np.eye(2)*.5).astype(args.precision)
        dw=wp.array(D,dtype=real,device=device)
        u=np.tile(np.array([.3,-.2],dtype=args.precision),(count,1));L=np.tile(np.array([[.1,.2],[-.1,.3]],dtype=args.precision),(count,1,1))
        uw=wp.array(u,dtype=real,device=device);lw=wp.array(L,dtype=real,device=device);mw=wp.full(count,.7,dtype=real,device=device)
        for p in args.degrees:
            for affine in ([False] if p==0 else [False,True]):
                if ('affine' if affine else 'point') not in args.families:continue
                n=(p+1)*(p+2)//2;controls=(rng.normal(size=(elements,n,2))*.2).astype(args.precision)
                sw=wp.array(controls,dtype=real,device=device);cls=AffineResistanceMaterial if affine else ResistanceMaterial
                states={};construction={};calls={};outputs={};storage={};update_calls={};search_calls={};complete_calls={}
                for name in args.variants:
                    start=perf_counter();m=cls(geo,dw,sw,resistance_degree=3,velocity_degree=p,precompute=name=='expanded')
                    o=m.compile(precision=args.precision,device=device,search=search,kernel=args.kernel)
                    b=o.prepare_device(qw,h,pair_capacity=count)
                    wp.synchronize_device(device);construction[name]=(perf_counter()-start)*1000
                    states[name]=(m,o,b)
                    calls[name]=(lambda b=b:b.apply_device(uw,mw,lw)) if affine else (lambda b=b:b.apply_device(uw,mw))
                    update_calls[name]=lambda o=o:o.update_device(dw,sw)
                    search_calls[name]=lambda b=b:b.update_device(qw,h)
                    def complete(name=name):update_calls[name]();search_calls[name]();calls[name]()
                    complete_calls[name]=complete
                    for _ in range(3):calls[name]()
                    b.check();assert b.batch.neighbors.check()==count
                    outputs[name]=[b.force.numpy(),b.reaction.numpy(),b.power.numpy()]+([b.gradient_load.numpy(),b.rhs.numpy()] if affine else [])
                    storage[name]=dict(unique_retained_bytes=retained_bytes(m,o,b,device=device),batch_bytes=b.bytes,
                        integration_workspace_bytes=b.batch.work_storage.capacity,
                        moment_workspace_bytes=b.batch.moments_storage.capacity,interaction_output_bytes=b.batch.pairs.capacity,
                        interaction_output_scalars=b.batch.pairs.shape[1],workspace_rows=b.batch.work.shape[0],workspace_columns=b.batch.work.shape[1])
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
                for repeat in range(args.repeats):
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
                            ref=material_oracle(v[e].astype(float)-origins[e],D[e],controls[e],query,u[qi],L[qi] if affine else L[qi]*0,.7,args.kernel,512,vd=p)
                            low=material_oracle(v[e].astype(float)-origins[e],D[e],controls[e],query,u[qi],L[qi] if affine else L[qi]*0,.7,args.kernel,360,vd=p)
                            actual=(out[0][qi],out[3][qi] if affine else ref[1],None,out[2][qi])
                            for j in (0,1,3):
                                error=max(error,float(np.max(abs(actual[j]-ref[j])/(1+abs(ref[j])))))
                                refinement=max(refinement,float(np.max(abs(low[j]-ref[j])/(1+abs(ref[j])))))
                        errors[name]=error;uncertainty[name]=refinement
                comparison=max((float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(outputs.get('direct',[]),outputs.get('expanded',[]))),default=0.)
                row=dict(queries=count,elements=elements,interactions=count,degree=p,affine=affine,construction_ms=construction,
                    storage=storage,accuracy=dict(independent_errors=errors,oracle_refinement=uncertainty,expanded_difference=comparison,budget=budget,
                        passed=max([comparison,*errors.values(),*uncertainty.values()])<=budget),variants={})
                for name,(m,o,b) in states.items():
                    stats=dict(samples_ms=samples[name],median_ms=float(np.median(samples[name])),device_event_ms=event_samples[name])
                    stats['wall_M_interactions_s']=count/stats['median_ms']/1000
                    stats['device_M_interactions_s']=count/float(np.median(event_samples[name]))/1000 if device.is_cuda else None
                    counters=audit(calls[name],device)
                    assert all(counters[k]==0 for k in ('allocations','allocator_calls','readbacks','synchronizations'))
                    update=timed(update_calls[name],device,args.repeats);calls[name]()
                    prep=timed(search_calls[name],device,args.repeats);calls[name]()
                    complete=timed(complete_calls[name],device,args.repeats)
                    stages=kernel_stages(calls[name],device,2) if args.stages else []
                    row['variants'][name]=dict(action=stats,audit=counters,control_update=update,query_search=prep,update_search_action=complete,stages=stages)
                    if device.is_cuda:
                        with wp.ScopedCapture(device=device) as capture:calls[name]()
                        captured=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
                        row['variants'][name]['captured_action']=captured
                report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
                print(count,p,'affine' if affine else 'point',row['accuracy'],{k:round(v['action']['wall_M_interactions_s'],3) for k,v in row['variants'].items()},flush=True)
                del states,outputs,calls,complete_calls,search_calls,update_calls,m,o,b;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit('Failed accuracy cells remain unaccepted')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--degrees',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--variants',nargs='+',choices=['expanded','direct'],default=['expanded','direct']);p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--families',nargs='+',choices=['point','affine'],default=['point','affine'])
    p.add_argument('--kernel',choices=['w2','w4','w6','cubic'],default='w2')
    p.add_argument('--oracle',action='store_true');p.add_argument('--stages',action='store_true');p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
