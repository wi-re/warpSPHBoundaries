"""Isolated body-load scaling with exact rational validation fixtures.

This consumes already assembled element reactions. It is NOT an integration
benchmark; rates count element/nodal loads, not query-element interactions.
Use fluxbridge_reconstruction_foundation.py --bodies for complete action rates.
"""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHBoundaries.fluxbridge.material import MaterialBatch
from warpSPHBoundaries.fluxbridge._device_fields import lattice
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_memory import retained_bytes
from fluxbridge_differential_foundation import milliseconds


def reference(e,degree,bodies):
    """Integer sums of a 357-element periodic fixture, then one exact division.

    Integer numerators fit int64 for the tested counts. This has no dependency
    on device grouping/summation, production basis interpolation or geometry.
    """
    index=np.arange(e);ids=index*13%bodies;k=np.arange(357)[:,None];b=np.arange(bodies)[None,:]
    counts=np.bincount((index%357)*bodies+ids,minlength=357*bodies).reshape(357,bodies)
    Fx=np.zeros(bodies,dtype=np.int64);Fy=Fx.copy();T=Fx.copy()
    for a,(_,b1,b2) in enumerate(lattice(degree)):
        ix=k%17-8+a;iy=k%17-8-a
        Fx+=(counts*ix).sum(0);Fy+=(counts*iy).sum(0)
        if degree:
            nx=(k%7-b%5)*degree+8*b1;ny=(k%3+b%3)*degree+4*b2
            T+=(counts*(nx*iy-4*ny*ix)).sum(0)
    return np.column_stack((Fx/8,Fy/16)),T/(128*degree) if degree else None


def run(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision)
    report=dict(source=provenance(),device=str(device),device_name=device.name,precision=args.precision,warp=wp.__version__,rows=[],
        scope='Synthetic already-assembled P0/P1/P3 reactions, exact integer/rational oracle. No query interactions evaluated: rates are element loads/s and nodal reactions/s. Complete consumer is measured separately. Shared GPU, no peak claim.',framed=args.frame)
    budget=1e-5 if args.precision=='float32' else 1e-10
    for e in args.counts:
      index=np.arange(e);v=np.zeros((e,3,2),dtype=args.precision)
      v[:,:,0]=(index%7)[:,None]/8;v[:,:,1]=(index%3)[:,None]/4;v[:,1,0]+=1;v[:,2,1]+=1
      g,geo_ms=milliseconds(lambda:Geometry(wp.array(v,dtype=real,device=device),2),device)
      for degree in args.degrees:
        a=np.arange(len(lattice(degree)))[None,:];R=np.empty((e,len(lattice(degree)),2),dtype=args.precision)
        R[:,:,0]=((index%17-8)[:,None]+a)/8;R[:,:,1]=((index%17-8)[:,None]-a)/16
        batch=SimpleNamespace(material=SimpleNamespace(geometry=g,provenance={'velocity_degree':degree}),reaction=wp.array(R,dtype=real,device=device),
            action_status=wp.zeros(1,dtype=int,device=device),action_launched=True,check=lambda:None)
        batch.refresh_action_status=lambda out:wp.copy(out,batch.action_status)
        if args.frame:
            frame=SimpleNamespace(framed=True,frame_center=wp.array([.5,-.25],dtype=real,device=device),
                frame_rotation=wp.array([[0.,-1.],[1.,0.]],dtype=real,device=device),
                generation=wp.zeros(1,dtype=wp.int64,device=device),status=wp.zeros(1,dtype=int,device=device))
            batch.batch=SimpleNamespace(neighbors=SimpleNamespace(search=frame))
        for bodies in args.bodies:
            ids=wp.array((index*13%bodies).astype(np.int32),dtype=int,device=device)
            C=np.column_stack(((np.arange(bodies)%5)/8,-(np.arange(bodies)%3)/4)).astype(args.precision)
            if args.frame:C=np.column_stack((-C[:,1]+.5,C[:,0]-.25)).astype(args.precision)
            centers=wp.array(C,dtype=real,device=device)
            plan,prepare_ms=milliseconds(lambda:MaterialBatch.prepare_body_loads(batch,ids,bodies,torque=degree>0),device)
            def action():plan.apply_device(centers if degree else None)
            def update():plan.update_device(ids)
            for _ in range(3):update();action()
            timing=timed(action,device,args.repeats);update_time=timed(update,device,args.repeats)
            for value in (timing,update_time):
                ms=median(value['device_event_ms']) if device.is_cuda else value['median_ms']
                value['million_element_loads_s']=e/(ms*1000);value['million_nodal_reactions_s']=e*len(lattice(degree))/(ms*1000)
            counters=dict(action=audit(action,device),update=audit(update,device))
            stages=kernel_stages(action,device,3);action();plan.check();F,T=reference(e,degree,bodies)
            if args.frame:F=np.column_stack((-F[:,1],F[:,0]))
            errors=dict(force=float(np.max(abs(plan.force.numpy()-F)/(1+abs(F)))))
            if degree:errors['torque']=float(np.max(abs(plan.torque.numpy()-T)/(1+abs(T))))
            row=dict(elements=e,degree=degree,body_count=bodies,nodal_reactions=e*len(lattice(degree)),accuracy=dict(errors=errors,budget=budget,passed=bool(max(errors.values())<=budget)),
                geometry_preparation_ms=geo_ms,body_preparation_ms=prepare_ms,action=timing,ownership_update=update_time,audits=counters,stages=stages,
                storage=dict(geometry=g.array_bytes,body_loads=plan.array_bytes,float_workspace=plan.workspace_bytes,reactions=batch.reaction.capacity,output_force=plan.force.capacity,output_torque=plan.torque.capacity if degree else 0))
            row['unique_retained_bytes']=retained_bytes(g,batch,plan,ids,centers,device=device)
            report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ('elements','degree','body_count','accuracy','action','storage')}),flush=True)
            del plan;gc.collect()
        del batch;gc.collect()
      del g;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--degrees',nargs='+',type=int,default=[0,1,3]);p.add_argument('--bodies',nargs='+',type=int,default=[1,64])
    p.add_argument('--repeats',type=int,default=7);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frame',action='store_true',help='Return world loads for the same reactions in a rotated/translated body frame')
    run(p.parse_args())
