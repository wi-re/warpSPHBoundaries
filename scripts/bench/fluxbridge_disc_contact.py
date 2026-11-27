"""Scale local and rigid disc contact on spaced particle grids."""
import argparse
from hashlib import sha256
from math import isqrt
import json
from pathlib import Path

import numpy as np
import warp as wp
import warpSPHCore

from fluxbridge_disc_frontend import COUNTS, PRECISIONS, action_resources, rates, setup_time, warmed_audit
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.execution import CudaPool


def case(device,precision,operator,count,discs,repeats):
    width = isqrt(count)
    assert width*width == count and width > 0
    a = (np.arange(width,dtype=precision)-width/2)/64.
    x = np.stack(np.meshgrid(a,a),axis=-1).reshape(count,2)
    offsets = np.array([-.75,-.25,.25,.75],dtype=precision)
    centers = (np.array([[0.,0.]],dtype=precision) if discs==1
               else np.stack(np.meshgrid(offsets,offsets),axis=-1).reshape(16,2))
    radius,h = .25,.0625
    supports = np.full(count,h,dtype=precision)
    norm = np.linalg.norm(x.astype(float)[:,None,:]-centers.astype(float),axis=-1)
    expected_distances = norm-radius
    winner = np.argmin(abs(expected_distances),axis=1)
    rows = np.arange(count)
    expected_distance = expected_distances[rows,winner]
    expected_overlap = expected_distance<h
    fixed = rows[norm[rows,winner]==0.]
    expected_normal = (x.astype(float)-centers[winner])/np.where(norm[rows,winner]>0,norm[rows,winner],1.)[:,None]
    expected_normal[fixed,0]=1.
    expected_hit = centers[winner]+radius*expected_normal
    live = int(np.count_nonzero(expected_distances<h))
    del norm,expected_distances

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=="float32" else wp.vec3d
    arr=lambda y: wp.array(y,dtype=real,device=device)
    grid,spacing,bound,_,slots=typed_core_grid(x,supports,device,precision,domain_min=tuple(x[0]-2),
                                              domain_max=tuple(x[-1]+2))
    rigid=operator=="rigid"
    origin=np.array([.125,-.25],dtype=precision) if rigid else np.zeros(2,dtype=precision)
    g=Geometry.discs(arr(centers-origin),wp.full(discs,radius,dtype=real,device=device))
    frame=(arr(origin),arr(np.eye(2))) if rigid else None
    search=DeviceSearch(g,particle_grid=grid,cell_width=spacing,support_bound=bound,
                        cell_capacity=256*discs,device=device,frame=frame)
    q2=arr(x)
    q3=wp.array(np.pad(x-origin,((0,0),(0,1))),dtype=vec,device=device)
    qh=arr(supports)
    action=Evaluator(g,(Request((0,0),profile="support"),),precision=precision,device=device,search=search)
    batch=action.prepare_device(q3,qh,pair_capacity=live)
    assert batch.neighbors.check()==live
    d=wp.empty_like(qh)
    n=wp.empty_like(q3)
    feature=wp.empty(count,dtype=int,device=device)
    overlap=wp.empty(count,dtype=bool,device=device)
    status=wp.empty(1,dtype=int,device=device)
    setup_extra_bytes=0
    if rigid:
        point,velocity=wp.empty_like(q3),wp.empty_like(q3)
        ids=wp.empty_like(feature)
        linear,spin=arr([.375,-.1875]),arr([1.5])
        setup_extra_bytes=point.capacity+velocity.capacity+ids.capacity+linear.capacity+spin.capacity+status.capacity
        options=dict(world_point=point,wall_velocity=velocity,linear_velocity=linear,
                     angular_velocity=spin,body_id=15,status=status,body_ids=ids,solid_support=overlap)

        def evaluate():
            batch.rigid_contact_device(d,n,feature,**options)
    else:
        def evaluate():
            batch.contact_device(d,n,feature,solid_support=overlap)

    def update():
        if rigid:
            search.local_queries_device(q2,out=q3,status=status)
        batch.update_device(q3,qh)
        evaluate()

    def with_core():
        slots.update_device(q2,qh)
        update()

    _,first=setup_time(evaluate,device)
    candidates=count*discs
    timings,audits={},{}
    pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    for label,act in (("evaluate",evaluate),("complete",update),("with_core",with_core)):
        timings[label]=rates(act,device,repeats,count,candidates)
        audits[label]=warmed_audit(act,device,precision,pool)
    resources=action_resources(evaluate,device)
    batch.check()
    if rigid:
        assert status.numpy()[0]==0
        np.testing.assert_array_equal(ids.numpy(),15)
    np.testing.assert_array_equal(feature.numpy(),winner)
    np.testing.assert_array_equal(overlap.numpy(),expected_overlap)
    assert not batch.pairs.capacity and not batch.work.capacity
    errors=[np.max(abs(d.numpy()-expected_distance)/(h+abs(expected_distance))),
            np.max(abs(n.numpy()[:,:2]-expected_normal))]
    if rigid:
        expected_velocity=np.array([.375,-.1875])+1.5*(expected_hit-origin)[:,::-1]*[-1.,1.]
        errors.extend((np.max(abs(point.numpy()[:,:2]-expected_hit)),
                       np.max(abs(velocity.numpy()[:,:2]-expected_velocity))))
    error=float(max(errors))
    budget=1e-5 if precision=="float32" else 1e-10
    warm=all(not any(a["native"].values()) for a in audits.values())
    return dict(operator=operator,precision=precision,queries=count,discs=discs,candidates=candidates,
                integral_live=live,passed=error<=budget and warm,max_scaled_error=error,first_ms=first,
                timings=timings,audits=audits,resources=resources,
                storage_bytes=dict(geometry=g.array_bytes,search=search.array_bytes,batch=batch.bytes,
                                   contact_outputs=d.capacity+n.capacity+feature.capacity+overlap.capacity+setup_extra_bytes,
                                   analytic_pair_workspace=0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("output",type=Path)
    p.add_argument("--counts",type=int,nargs="+")
    p.add_argument("--precisions",choices=PRECISIONS,default=PRECISIONS,nargs="+")
    p.add_argument("--operators",choices=("local","rigid"),default=("local","rigid"),nargs="+")
    p.add_argument("--discs",type=int,choices=(1,16),default=(1,16),nargs="+")
    p.add_argument("--repeats",type=int,default=7)
    args=p.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("generated evidence must be outside the checkout")
    device=wp.get_device(args.device)
    counts=args.counts or COUNTS["cuda" if device.is_cuda else "cpu"]
    core=Path(warpSPHCore.__file__).resolve().parents[2]
    report=dict(source=provenance(),device=str(device),hardware=device.name,warp=wp.__version__,rows=[],
                core_source_files={str(x.relative_to(core)):sha256(x.read_bytes()).hexdigest()
                                   for x in sorted((core/"src").rglob("*.py"))})
    for precision in args.precisions:
        for operator in args.operators:
            for discs in args.discs:
                for count in counts:
                    r=case(device,precision,operator,count,discs,args.repeats)
                    report["rows"].append(r)
                    args.output.write_text(json.dumps(report,indent=2)+"\n")
                    print(precision,operator,count,discs,r["max_scaled_error"],
                          *(round(t["million_pairs_per_second"],4) for t in r["timings"].values()),flush=True)
    if not all(r["passed"] for r in report["rows"]):
        raise SystemExit(1)


if __name__=="__main__":
    main()
