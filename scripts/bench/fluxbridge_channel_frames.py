"""Matched periodic-channel frame/world complete-action measurements.

Fixed physical resolution: dx=dy=.125, support=.4, 16 fluid rows and .25 wall
cells. N scales domain length, not particle concentration. One source mesh tile
per period; no side walls. Numerical fixtures/oracles are outside runtime calls.
"""
import argparse,gc,json,hashlib
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.validation.periodic_channel import channel,strip_oracle
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_memory import retained_bytes
from fluxbridge_differential_foundation import milliseconds


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);framed=args.frame=='local'
    constant=args.family=='constant-point'
    if args.window_queries and not constant:raise ValueError('window comparison requires the constant-point family')
    budget=1e-5 if args.precision=='float32' else 1e-10
    core=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    hashes={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core/'src').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report=dict(source=provenance(),core_files=hashes,core_runtime_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        device=str(device),device_name=device.name,precision=args.precision,frame=args.frame,family=args.family,rows=[],
        scope='2D x-periodic channel with top/bottom walls. dx=dy=.125, h=.4, wall cells=.25; N scales length. Complete includes pose/geometry and coefficient refresh where required, Core hash, CSR, world/local velocity/gradient conversions, analytic material action and world body loads. World control begins from supplied device world vertices.')
    for n in args.counts:
        if n%32:raise ValueError('counts must be positive multiples of 32')
        columns=n//16;length=columns*.125;index=np.arange(n)
        q=np.column_stack(((index//16+.5)*.125,(index%16+.5)*.125)).astype(args.precision)
        c,prepare_ms=milliseconds(lambda:channel(device,args.precision,nx=columns//2,length=length,queries=q,framed=framed),device)
        e=len(c.v);mid=np.asarray([-.125,2.125],dtype=args.precision)
        base=np.asarray([[.1,0.],[-.07,0.]],dtype=args.precision);slope=np.asarray([[.2,0.],[-.15,0.]],dtype=args.precision)
        controls=(base[c.ids,None]+slope[c.ids,None]*(c.vertices[:,:,1]-mid[c.ids,None])[...,None]).astype(args.precision)
        if constant:
            controls=base[c.ids,None]
            slope.fill(0.)
        D=np.diag(np.asarray([2.,3.],dtype=args.precision))
        dw=wp.array(np.broadcast_to(D,(e,1,2,2)).copy(),dtype=real,device=device);us=wp.array(controls,dtype=real,device=device)
        model=AffineResistanceMaterial if args.family=='affine' else ResistanceMaterial
        options=dict(precision=args.precision,device=device,search=c.search)
        material_options=dict(resistance_degree=0,velocity_degree=0) if constant else {}
        owner,compile_ms=milliseconds(lambda:model(c.geo,dw,us,**material_options).compile(**options),device)
        b,batch_ms=milliseconds(lambda:owner.prepare_device(c.queries,c.hw,pair_capacity=3*n),device)
        velocity=np.asarray([.3,0.],dtype=args.precision);L=np.asarray([[0.,.2],[0.,0.]],dtype=args.precision)
        uw=wp.array(np.tile(velocity,(n,1)),dtype=real,device=device);lw=wp.array(np.tile(L,(n,1,1)),dtype=real,device=device)
        u=wp.empty_like(uw) if framed else uw;gradient=wp.empty_like(lw) if framed else lw
        mass=wp.full(n,.7,dtype=real,device=device);ids=wp.array(c.ids,dtype=int,device=device)
        centers=wp.array(np.column_stack((np.full(2,length/2),mid)),dtype=real,device=device)
        loads,body_ms=milliseconds(lambda:b.prepare_body_loads(ids,2),device)
        if constant:force_only=b.prepare_body_loads(ids,2,torque=False)
        reference=wp.array(c.v,dtype=real,device=device)

        def producer():c.slots.update_device(c.x,c.hw)
        def query_search():
            if framed:c.search.local_queries_device(c.x,out=c.queries,status=c.status)
            b.update_device(c.queries,c.hw)
        def conversions():
            if framed:
                c.search.vectors_to_local_device(uw,out=u,status=c.status)
                if args.family=='affine':c.search.tensors_to_local_device(lw,out=gradient,status=c.status)
        def material_action():
            b.apply_device(u,mass,gradient) if args.family=='affine' else b.apply_device(u,mass)
        def body_reduction():
            if constant:loads.apply_device(centers,velocity=u,masses=mass)
            else:loads.apply_device(centers)
        def action():
            conversions()
            if not constant:material_action()
            body_reduction()
        def force_action():
            conversions()
            material_action()
            force_only.apply_device()
        def refresh():
            if framed:c.search.update_frame_device(c.center,c.rotation)
            else:
                c.geo.update_device(reference)
                owner.update_device(dw,us)
                c.search.rebuild_device()
        def preparation_search():refresh();producer();query_search()
        def complete():preparation_search();action()
        for _ in range(3):complete()
        expected_count=n*11//4;assert b.batch.neighbors.check()==expected_count
        calls=dict(preparation_search=preparation_search,producer=producer,query_search=query_search,
                   conversions=conversions,material_action=material_action,body_reduction=body_reduction,action=action,complete=complete)
        if not framed:del calls['conversions']
        if constant:
            calls['material_and_body_force']=force_action
            calls['material_and_body_torque']=calls.pop('body_reduction')
        if args.window_queries:
            width=min(n,args.window_queries)
            stream=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=width,pair_capacity=3*width+32)
            stream_loads=stream.prepare_body_loads(ids,2)
            stream_force=stream.prepare_body_loads(ids,2,torque=False)
            def streamed(with_torque):
                refresh()
                producer()
                if framed:c.search.local_queries_device(c.x,out=c.queries,status=c.status)
                conversions()
                if with_torque:stream_loads.apply_device(centers,velocity=u,masses=mass)
                else:
                    stream.apply_device(u,mass)
                    stream_force.apply_device()
            def resident_force():
                preparation_search()
                force_action()
            calls['resident_complete_force']=resident_force
            calls['stream_complete_force']=lambda:streamed(False)
            calls['stream_complete_torque']=lambda:streamed(True)
            streamed(True)
            stream_loads.check()
        # Each stage starts from current dependencies; isolated update timings
        # otherwise invalidate the material/body stage that follows.
        timings={}
        for name,call in calls.items():
            complete();timings[name]=timed(call,device,args.repeats)
        if device.is_cuda:
            complete()
            with wp.ScopedCapture(device=device) as capture:complete()
            timings['captured_complete']=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
        for t in timings.values():
            samples=t['device_event_ms'] or t['samples_ms']
            t['million_interactions_s']=expected_count/np.median(samples)/1000
            t['wall_million_interactions_s']=expected_count/np.median(t['samples_ms'])/1000
        counters={}
        for name,call in calls.items():
            complete();counters[name]=audit(call,device)
            assert all(counters[name][k]==0 for k in ['allocations','allocator_calls','readbacks','synchronizations'])
        complete();stages=kernel_stages(material_action,device,3)
        complete();b.check();loads.check()
        # Independently integrate strips for each fluid y-row. Tangential shear
        # makes force/gradient/power and source-cell torque independent of x.
        expected=[];expected_body=np.zeros((2,3));uncertainty=0.
        for row in range(16):
            values=[np.zeros(2),np.zeros((2,2)),np.zeros(3),0.,np.zeros(3),np.zeros(2)]
            for body,(lo,hi) in enumerate(c.strips):
                args0=(tuple(q[row].astype(float)),float(c.h[row]),tuple(velocity.astype(float)),tuple((L if args.family=='affine' else np.zeros((2,2))).astype(float).ravel()),
                    float(np.asarray(.7,dtype=args.precision)),tuple(D.astype(float).ravel()),tuple(base[body].astype(float)),tuple(slope[body].astype(float)),lo,hi,0.,(length/2,float(mid[body])))
                target=strip_oracle(*args0,72,tile_length=length);coarse=strip_oracle(*args0,48,tile_length=length)
                uncertainty=max(uncertainty,max(float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(target,coarse)))
                for j,value in enumerate(target):values[j]+=value
                expected_body[body]+=columns*target[2]
            expected.append(values)
        def error(actual,target):return float(np.max(abs(actual-target)/(1+abs(target))))
        errors=dict(force=error(b.force.numpy(),np.tile([v[0] for v in expected],(columns,1))),
            power=error(b.power.numpy(),np.tile([v[3] for v in expected],columns)),
            body_force_torque=error(np.column_stack((loads.force.numpy(),loads.torque.numpy())),expected_body),
            dissipation=error(b.dissipation.numpy()[0],columns*sum(v[3] for v in expected)))
        if args.family=='affine':errors['gradient_load']=error(b.gradient_load.numpy(),np.tile([v[1] for v in expected],(columns,1,1)))
        forces=b.force.numpy().astype(float);reactions=b.reaction.numpy().astype(float)
        errors['force_balance']=float(np.max(abs(forces.sum(0)+loads.force.numpy().astype(float).sum(0))))/(1+np.abs(forces).sum())
        work=np.sum(forces*velocity.astype(float))+np.sum(reactions*controls.astype(float))
        if args.family=='affine':work+=np.sum(b.gradient_load.numpy().astype(float)*L.astype(float))
        errors['work']=abs(work+float(b.dissipation.numpy()[0]))/(1+columns*sum(v[3] for v in expected))
        if args.window_queries:
            streamed(True)
            stream_loads.check()
            errors['stream_body_force_torque']=error(np.column_stack((stream_loads.force.numpy(),stream_loads.torque.numpy())),expected_body)
            errors['stream_power']=error(stream.power.numpy(),np.tile([v[3] for v in expected],columns))
            errors['stream_dissipation']=error(stream.dissipation.numpy()[0],columns*sum(v[3] for v in expected))
        row=dict(queries=n,elements=e,period_x=length,interactions=expected_count,accuracy=dict(errors=errors,oracle_refinement=uncertainty,budget=budget,passed=max(errors.values())<=budget and uncertainty<budget/10),
            timings=timings,audits=counters,stages=stages,preparation_ms=dict(geometry_search=prepare_ms,material=compile_ms,batch=batch_ms,body_loads=body_ms),
            storage=dict(material_batch=b.bytes,material_static=owner.evaluator.static_bytes,geometry=c.geo.array_bytes,search=c.search.array_bytes,producer=c.slots.array_bytes,
                body_loads=loads.array_bytes,body_float_workspace=loads.workspace_bytes,
                caller_inputs=sum(a.capacity for a in (c.x,c.hw,c.queries,c.center,c.rotation,c.status,dw,us,uw,lw,mass,ids,centers,reference))+(u.capacity+gradient.capacity if framed else 0)),
            retained_material_work_bytes=b.batch.work_storage.capacity)
        row['unique_retained_bytes']=retained_bytes(c,owner,b,loads,dw,us,uw,lw,u,gradient,mass,ids,centers,reference,device=device)
        if args.window_queries:
            row['stream']=dict(query_capacity=width,window_count=len(stream.windows),pair_capacity=stream.pair_capacity,
                distinct_window_batches=len(stream.batches),stream_bytes=stream.bytes,body_load_bytes=stream_loads.array_bytes,
                material_work_bytes=sum(w.batch.work.capacity for w in stream.batches),
                extra_body_workspace_bytes=stream_loads.workspace_bytes-stream_force.workspace_bytes)
        report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:row[k] for k in ['queries','interactions','accuracy','storage','timings']}),flush=True)
        del c,b,loads,owner;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--frame',choices=['local','world'],required=True);p.add_argument('--family',choices=['point','affine','constant-point'],required=True)
    p.add_argument('--window-queries',type=int,default=0,help='compare streamed constant body torque against a resident complete action')
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--repeats',type=int,default=9);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
