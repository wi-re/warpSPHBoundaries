"""Borrow the existing SPH compact hash; measure the complete consumer scope.

--producer core exercises the actual Core fixed-slot builder, including its
known noncompliant setup/temporary allocations. Those costs are reported, not
hidden or claimed as accepted resident execution. --producer oracle is an
independent host fixture and is never timed/qualified as a runtime producer.
"""
import argparse
import json
import hashlib
from pathlib import Path
from time import perf_counter
import statistics
import subprocess
from types import SimpleNamespace

import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,Evaluator,Request,PolynomialField,FieldEvaluator,monomials
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from fluxbridge_primal import timed,audit,kernel_stages,provenance


def core_grid(q,h,device,precision):
    import torch
    from warpSPHCore.dataTypes import DomainDescription
    from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
    if not device.is_cuda:torch.set_num_threads(1)  # Reproducible CPU producer baseline; not runtime policy.
    dtype=torch.float32 if precision=='float32' else torch.float64
    domain=DomainDescription(torch.tensor([-1.,-1.],device=str(device),dtype=dtype),
                             torch.tensor([257.,257.],device=str(device),dtype=dtype),
                             torch.zeros(2,device=str(device),dtype=torch.bool),2)
    slots=makeHashMapSlots(len(q),domain,1.,device=str(device),dtype=dtype)
    slots.positions.copy_(torch.tensor(q,device=str(device),dtype=dtype))
    slots.supports.copy_(torch.tensor(h,device=str(device),dtype=dtype))
    grid=buildFixed(slots,backend='warp')
    real=wp.float32 if precision=='float32' else wp.float64
    # This fixture has exact unit cells. Do not read hCell back in the adapter.
    assert slots.hCell==1.
    width=wp.ones(1,dtype=real,device=device);bound=wp.ones(1,dtype=real,device=device)
    return grid,width,bound,lambda:buildFixed(slots,backend='warp')


def typed_core_grid(q,h,device,precision,*,domain_min=(-1.,-1.),domain_max=(257.,257.)):
    from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
    real=wp.float32 if precision=='float32' else wp.float64
    domain=SimpleNamespace(dim=2,min=wp.array(domain_min,dtype=real,device=device),
                           max=wp.array(domain_max,dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    slots=makeHashMapSlots(len(q),domain,wp.ones(1,dtype=real,device=device),device=device)
    grid=slots.update_device(wp.array(q,dtype=real,device=device),wp.array(h,dtype=real,device=device))
    return grid,slots.hCell,slots.radius,lambda:buildFixed(slots,backend='warp'),slots


def independent_reference(queries,precision,order,family):
    t,w=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((t+1)/2,(t+1)/2,indexing='ij');wa,wb=np.meshgrid(w/2,w/2,indexing='ij')
    s=np.column_stack((2*a.ravel(),(2*(1-a)*b).ravel()));measure=(4*(1-a)*wa*wb).ravel()
    dtype=np.dtype(precision).type
    out=[]
    for q in queries:
        origin=q[2:] if len(q)==4 else np.zeros(2)
        local=s-origin
        values=np.ones((len(s),1)) if family=='density' else np.column_stack((1+float(dtype(.3))*local[:,0]**3,2+float(dtype(-.2))*local[:,0]**3))
        r=np.linalg.norm(s-q[:2],axis=1)
        weights=measure*(7/np.pi)*np.maximum(1-r,0)**4*(1+4*r)
        out.append(weights@values)
    return np.asarray(out)


def main(args):
    device=wp.get_device(args.device);real=wp.float32 if args.precision=='float32' else wp.float64
    vec=wp.vec3 if args.precision=='float32' else wp.vec3d
    evidence=dict(source=provenance(),scope='Selected-type typed geometry + borrowed Core compact-hash traversal + CSR + shared analytic moments/weights/field contraction. No native or AD implementation. Core producer is separately timed; core-typed selects its new resident Warp specialization, while the older core builder remains unaccepted.',
                  device=str(device),device_name=device.name,warp=wp.__version__,producer=args.producer,precision=args.precision,core_cpu_threads=1,rows=[])
    import warpSPHCore
    core=Path(warpSPHCore.__file__).resolve().parents[2]
    evidence['core_loaded_root']=str(core)
    core_paths=sorted(p for p in (core/'src').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    evidence['core_source_files']={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in core_paths}
    evidence['core_runtime_sha256']=hashlib.sha256(json.dumps(evidence['core_source_files'],sort_keys=True).encode()).hexdigest()
    if (core/'.git').exists():
        evidence['core_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=core).decode().strip()
        evidence['core_dirty']=subprocess.check_output(['git','status','--porcelain'],cwd=core).decode()
    e=args.elements
    corners=np.column_stack((np.arange(e)%64,np.arange(e)//64))*4.
    vertices=(corners[:,None,:]+np.array([[[0.,0.],[2.,0.],[0.,2.]]])).astype(args.precision)
    for n in args.counts:
        q=(corners[np.arange(n)%e]+np.column_stack((.2+.02*(np.arange(n)%17)/17,np.full(n,.3)))).astype(args.precision)
        q[::8]=(corners[np.arange(n)[::8]%e]+[2.9,2.9]).astype(args.precision)
        h=np.ones(n,dtype=args.precision);active=np.arange(n)%8!=0;interactions=int(active.sum())
        producer_slots=None
        if args.producer=='core':grid,width,bound,producer=core_grid(q,h,device,args.precision)
        elif args.producer=='core-typed':grid,width,bound,producer,producer_slots=typed_core_grid(q,h,device,args.precision)
        else:
            grid=ParticleHashFixture(q,h,precision=args.precision,device=device,qmin=(-1,-1),cells=(258,258),width=1.,bound=1.)
            width=grid.width;bound=grid.bound;producer=None
        if producer_slots is not None:producer_slots.check()
        x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);r=wp.array(h,dtype=real,device=device)
        source=wp.array(vertices,dtype=real,device=device)
        g=Geometry(source,2)
        make_search=lambda:DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,cell_capacity=e*36,device=device)
        search=make_search();search.check()
        for family in args.families:
            opts=dict(precision=args.precision,device=device,search=search)
            if family=='density':owner=Evaluator(g,[Request((0,0))],**opts)
            else:
                alphas=monomials(2,3);coeff=np.zeros((e,len(alphas),2),dtype=args.precision)
                coeff[:,0]=[1.,2.];coeff[:,alphas.index((3,0))]=[.3,-.2]
                owner=FieldEvaluator(PolynomialField(g,wp.array(coeff,dtype=real,device=device),degree=3),**opts)
            ev=owner if family=='density' else owner.evaluator
            make=lambda:owner.prepare_device(x,r,pair_capacity=n)
            b=make()
            def update():b.update_device(x,r)
            def complete():update();b.launch()
            for _ in range(3):complete()
            b.check();assert b.neighbors.check()==interactions
            # Explicit area quadrature is confined to this independent oracle.
            local=q-corners[np.arange(n)%e]
            # Raw coefficients are about the explicit geometry origin. Include
            # its rounded local offset in the independent validation key.
            offsets=g.origins.numpy()[np.arange(n)%e,:2]-corners[np.arange(n)%e]
            key=local if family=='density' else np.column_stack((local,offsets))
            unique,inverse=np.unique(key,axis=0,return_inverse=True)
            high=independent_reference(unique,args.precision,512,family)
            low=independent_reference(unique,args.precision,360,family)
            expected=high[inverse];actual=b.numpy().copy()
            error=float(np.max(abs(actual-expected)/(1+abs(expected)))) if n else 0.
            uncertainty=float(np.max(abs(high-low)/(1+abs(high))))
            budget=1e-5 if args.precision=='float32' else 1e-10
            row=dict(family=family,queries=n,elements=e,interactions=interactions,pair_capacity=n,cell_tasks=search.check(),
                     accuracy=dict(metric='max |value-independent area integral|/(1+|integral|)',error=error,budget=budget,oracle_refinement=uncertainty,passed=error<=budget and uncertainty<=budget/10),
                     storage=dict(geometry=g.array_bytes,search=search.array_bytes,search_build_scratch=search.build_scratch_bytes,batch=b.bytes,static=owner.static_bytes,
                                  borrowed_grid=sum(wp.from_torch(getattr(grid,name)).capacity if not isinstance(getattr(grid,name),wp.array) else getattr(grid,name).capacity for name in ('sortedPositions','sortedSupports','sortIndex','hashTable','sortedCellTable','qMin','numCells'))),
                     update=timed(update,device,args.repeats),action=timed(b.launch,device,args.repeats),update_action=timed(complete,device,args.repeats),
                     update_audit=audit(update,device),action_audit=audit(b.launch,device),action_stages=kernel_stages(b.launch,device,args.repeats),
                     update_stages=kernel_stages(update,device,3))
            def prep_ms(call):
                wp.synchronize_device(device);start=perf_counter();result=call();wp.synchronize_device(device);return (perf_counter()-start)*1e3
            row['geometry_preparation_ms']=prep_ms(lambda:Geometry(source,2))
            row['search_preparation_ms']=prep_ms(make_search)
            row['batch_preparation_ms']=prep_ms(make)
            if producer:
                producer_key='typed_core_producer' if producer_slots is not None else 'unaccepted_core_producer'
                row[producer_key]=timed(producer,device,args.repeats)
                row['producer_audit']=audit(producer,device)
                row['producer_stages']=kernel_stages(producer,device,3)
                if producer_slots is not None:
                    row['producer_owned_bytes']=producer_slots.array_bytes
                    row['producer_preparation_ms']=prep_ms(lambda:typed_core_grid(q,h,device,args.precision))
                def with_producer():producer();complete()
                complete_key='typed_producer_search_action' if producer_slots is not None else 'unaccepted_producer_search_action'
                row[complete_key]=timed(with_producer,device,args.repeats)
                if producer_slots is not None and device.is_cuda:
                    with wp.ScopedCapture(device=device) as producer_capture:with_producer()
                    row['captured_producer_search_action']=timed(lambda:wp.capture_launch(producer_capture.graph),device,args.repeats)
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:complete()
                replay=lambda:wp.capture_launch(capture.graph)
                row['captured_update_action']=timed(replay,device,args.repeats)
                row['graph_nodes']=None
            for key in ('update','action','update_action','captured_update_action','unaccepted_core_producer','unaccepted_producer_search_action','typed_core_producer','typed_producer_search_action','captured_producer_search_action'):
                if key in row:
                    t=row[key];ms=statistics.median(t['device_event_ms']) if device.is_cuda else t['median_ms']
                    t['million_interactions_s']=interactions/(ms*1000)
                    if key.endswith('core_producer'):t['million_particles_s']=n/(ms*1000)
            if producer:producer()
            complete();b.check()
            post_error=float(np.max(abs(b.numpy()-expected)/(1+abs(expected)))) if n else 0.
            row['post_measurement_error']=post_error
            row['accuracy']['passed']=row['accuracy']['passed'] and post_error<=budget
            evidence['rows'].append(row)
            args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(evidence,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ('family','queries','interactions','accuracy','update','action','update_action')}),flush=True)
    if any(not r['accuracy']['passed'] for r in evidence['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--producer',choices=['core','core-typed','oracle'],default='core');p.add_argument('--elements',type=int,default=4096)
    p.add_argument('--counts',type=int,nargs='+',required=True);p.add_argument('--families',nargs='+',choices=['density','field'],default=['density','field'])
    p.add_argument('--repeats',type=int,default=11);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
