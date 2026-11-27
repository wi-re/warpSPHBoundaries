"""Full affine material -> supplied physical reconstruction transpose receipts.

All NumPy operations are explicit fixtures/oracles/readback outside measured
execution. The supplied fixed three-particle G is validation code, not a solver
or an automatic reconstruction selected by FluxBridge.
"""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,AffineResistanceMaterial,pullback_gradient
from warpSPHBoundaries.validation.affine_loads import reconstruction,area_oracle
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_differential_foundation import milliseconds


def run(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
    report=dict(source=provenance(),device=str(device),device_name=device.name,precision=args.precision,warp=wp.__version__,rows=[],
        scope='C2, fixed nonperiodic 2D typed triangles, constant PSD resistance/P1 skeleton; supplied three-particle linear G/G^T. Actual query-element interactions counted once. Shared GPU, no peak claim. Old host pullback is unsupported, not a performance control.')
    e=args.elements;side=int(np.ceil(np.sqrt(e)));corners=np.column_stack((np.arange(e)%side,np.arange(e)//side))*4
    vertices=(corners[:,None,:]+[[[0.,0.],[2.,0.],[0.,2.]]]).astype(args.precision)
    qlocal=np.array([[.25,.25],[.5,.25],[.25,.5]],dtype=args.precision)
    ulocal=np.array([[.3,-.2],[.4,.1],[-.2,.5]],dtype=args.precision)
    c=np.array([[.1,-.2],[.3,.1],[-.1,.2]],dtype=args.precision);D=np.array([[2.,.25],[.25,1.]],dtype=args.precision)
    G=reconstruction(args.precision)
    g,geometry_ms=milliseconds(lambda:Geometry(wp.array(vertices,dtype=real,device=device),2),device)
    material,material_ms=milliseconds(lambda:AffineResistanceMaterial(g,
        wp.array(np.broadcast_to(D,(e,1,2,2)).copy(),dtype=real,device=device),
        wp.array(np.broadcast_to(c,(e,3,2)).copy(),dtype=real,device=device),resistance_degree=0,velocity_degree=1,precompute=args.precompute),device)
    # Independent quadrature oracle, refined before timing; all physical values
    # represented in the selected dtype are taken as the actual input values.
    grad=np.array([[-4.,-4.],[4.,0.],[0.,4.]])
    Lref=ulocal.astype(float).T@grad;m=float(np.array(.7,dtype=args.precision))
    def reference(order):return [area_oracle(q,u,Lref,m,D,c,order) for q,u in zip(qlocal,ulocal)]
    lo=reference(96);ref=reference(128)
    uncertainty=max(float(np.max(abs(a[k]-b[k])/(1+abs(b[k])))) for a,b in zip(lo,ref) for k in a)
    expected_F=np.array([r['force'] for r in ref]);expected_M=np.array([r['gradient_load'] for r in ref]);expected_R=sum(r['reaction'] for r in ref)
    expected_P=np.array([r['power'] for r in ref]);expected_out=expected_F+grad@expected_M.sum(0).T
    budget=1e-5 if real==wp.float32 else 1e-10
    for n in args.counts:
        if n%3:raise ValueError('counts must be divisible by three')
        groups=n//3;index=np.repeat(np.arange(groups)%e,3)
        q=(corners[index]+np.tile(qlocal,(groups,1))).astype(args.precision);h=np.ones(n,dtype=args.precision)
        # This validation lattice grows with the element count. A fixed 258-cell
        # domain would clamp its outer particles into boundary cells, measuring
        # an invalid fixture's hash congestion instead of this consumer.
        domain_max=(4*side+1,4*side+1)
        assert np.all(q>=-1) and np.all(q<domain_max)
        (grid,width,bound,producer,slots),producer_ms=milliseconds(lambda:typed_core_grid(q,h,device,args.precision,domain_max=domain_max),device)
        search,search_ms=milliseconds(lambda:DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,cell_capacity=e*36,device=device),device)
        owner,compile_ms=milliseconds(lambda:material.compile(precision=args.precision,device=device,search=search),device)
        x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);hw=wp.array(h,dtype=real,device=device)
        b,batch_ms=milliseconds(lambda:owner.prepare_device(x,hw,pair_capacity=n),device)
        u=wp.array(np.tile(ulocal,(groups,1)),dtype=real,device=device);mass=wp.full(n,.7,dtype=real,device=device)
        L=wp.empty((n,2,2),dtype=real,device=device);out=wp.empty_like(u);status=wp.empty(1,dtype=int,device=device)
        bodies=None
        if args.bodies:
            body_rows=(np.arange(e)*13%args.bodies).astype(np.int32)
            ids=wp.array(body_rows,dtype=int,device=device)
            C=np.zeros((args.bodies,2))
            if args.body_center=='centroid':
                np.add.at(C,body_rows,vertices.astype(float).mean(1))
                C/=np.maximum(1,np.bincount(body_rows,minlength=args.bodies))[:,None]
            # Explicit fixture preparation only; selected device centres are
            # inputs, never computed by a runtime host helper.
            C=C.astype(args.precision);centers=wp.array(C,dtype=real,device=device)
            bodies,body_ms=milliseconds(lambda:b.prepare_body_loads(ids,args.bodies),device)
        def transpose(M,target,s):wp.launch(G.transpose,target.shape,inputs=[M,target,s],device=device)
        def finishing():pullback_gradient(b,transpose,out=out,status=status)
        def plain():
            wp.launch(G.forward,L.shape,inputs=[u,L],device=device)
            b.apply_device(u,mass,L)
        def action_without_body():plain();finishing()
        def action():
            action_without_body()
            if bodies is not None:bodies.apply_device(centers)
        def update():b.update_device(x,hw)
        def query_action():update();action()
        def complete():producer();query_action()
        for _ in range(3):complete()
        timings={};audits={};stages=[]
        if not args.accuracy_only:
            timings={key:timed(fn,device,args.repeats) for key,fn in (
                ('material_with_gradient',plain),('transpose_and_assembly',finishing),('action',action),
                ('search',update),('particle_index_rebuild',producer),('search_action',query_action),('complete',complete))}
            if bodies is not None:
                timings.update(body_reduction=timed(lambda:bodies.apply_device(centers),device,args.repeats),
                    body_ownership_update=timed(lambda:bodies.update_device(ids),device,args.repeats),
                    action_without_body=timed(action_without_body,device,args.repeats))
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:complete()
                timings['captured_complete']=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
            for value in timings.values():
                ms=median(value['device_event_ms']) if device.is_cuda else value['median_ms']
                value['million_interactions_s']=n/(ms*1000)
            audits={key:audit(fn,device) for key,fn in (('action',action),('finishing',finishing),('complete',complete))}
            if bodies is not None:audits['body_ownership_update']=audit(lambda:bodies.update_device(ids),device)
            stages=kernel_stages(action,device,3)
        complete();b.check();assert b.batch.neighbors.check()==n;assert status.numpy()[0]==0
        F,M,R,P,Y=(a.numpy().astype(float) for a in (b.force,b.gradient_load,b.reaction,b.power,out));E=float(b.dissipation.numpy()[0])
        groupcounts=np.bincount(np.arange(groups)%e,minlength=e)
        def error(a,target):return float(np.max(abs(a-target)/(1+abs(target))))
        errors=dict(force=error(F,np.tile(expected_F,(groups,1))),gradient_load=error(M,np.tile(expected_M,(groups,1,1))),
                    reaction=error(R,groupcounts[:,None,None]*expected_R),power=error(P,np.tile(expected_P,groups)),
                    final_force=error(Y,np.tile(expected_out,(groups,1))),dissipation=error(E,groups*expected_P.sum()))
        errors['force_balance']=float(np.max(abs(Y.sum(0)+R.sum((0,1)))))/(1+groups*np.abs(expected_out).sum())
        errors['work']=abs(np.sum(Y*u.numpy().astype(float))+np.sum(R*c)+E)/(1+groups*expected_P.sum())
        # Absolute world-space torque is checked with a force*length scale;
        # the local couple identity is also covered by strict unit tests.
        def cross(p,f):return p[...,0]*f[...,1]-p[...,1]*f[...,0]
        torque=float(cross(q,Y).sum()+cross(vertices,R).sum())
        torque_scale=float(np.abs(cross(q,np.tile(expected_out,(groups,1)))).sum()+np.abs(cross(vertices,groupcounts[:,None,None]*expected_R)).sum())
        errors['torque']=abs(torque)/(1+torque_scale)
        if bodies is not None:
            bodies.check();BF=np.zeros((args.bodies,2));BT=np.zeros(args.bodies)
            element_R=groupcounts[:,None,None]*expected_R
            np.add.at(BF,body_rows,element_R.sum(1));np.add.at(BT,body_rows,cross(vertices-C[body_rows,None,:],element_R).sum(1))
            errors['body_force']=error(bodies.force.numpy(),BF);errors['body_torque']=error(bodies.torque.numpy(),BT)
        row=dict(operator='affine-P0-resistance-P1-skeleton-physical-pullback',accuracy_only=args.accuracy_only,precompute=args.precompute,queries=n,elements=e,interactions=n,
            fixture_domain=dict(min=[-1,-1],max=list(domain_max),all_particles_inside=True),
            accuracy=dict(errors=errors,oracle_refinement=uncertainty,budget=budget,passed=bool(max(errors.values())<=budget and uncertainty<=budget/10)),
            preparation_ms=dict(geometry=geometry_ms,material=material_ms,particle_index=producer_ms,search=search_ms,compile=compile_ms,batch=batch_ms),
            storage=dict(batch=b.bytes,final_force=out.capacity,status=status.capacity,additional_global_scratch=0,gradient=L.capacity,
                caller_velocity_mass_query_support=sum(a.capacity for a in (u,mass,x,hw)),geometry=g.array_bytes,search=search.array_bytes,
                particle_index=slots.array_bytes,static=owner.evaluator.static_bytes),timings=timings,audits=audits,stages=stages)
        if bodies is not None:
            row.update(operator='affine-full-action-reconstruction-body-loads',body_count=args.bodies,body_center=args.body_center)
            row['preparation_ms']['body_ownership']=body_ms
            row['storage'].update(body_loads=bodies.array_bytes,body_float_workspace=bodies.workspace_bytes)
        report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({key:row[key] for key in ('queries','accuracy','storage','timings')}),flush=True)
        del b,owner,search,grid,slots;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--elements',type=int,default=4096);p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--bodies',type=int,default=0,help='also reduce element reactions into this many body loads')
    p.add_argument('--body-center',choices=['origin','centroid'],default='centroid',help='explicit independent body-centre fixture; origin retains long-lever cancellation stress')
    p.add_argument('--accuracy-only',action='store_true',help='Independent full-consumer checks without timing/profiling actions')
    p.add_argument('--precompute',action='store_true',help='Exercise the compact prepared D*us material variant')
    p.add_argument('--repeats',type=int,default=7);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
