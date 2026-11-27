"""Scale a periodic fixed circular wall using the Core particle grid."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
import warpSPHCore
from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots

from fluxbridge_disc_frontend import COUNTS, PRECISIONS, action_resources, rates, setup_time, warmed_audit
from fluxbridge_primal import provenance
from fluxbridge_disc_scalar import oracle as mass_oracle
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_directional import disc_sector_area
from warpSPHBoundaries.validation.disc_gradient import disc_gradient, disc_hessian
from warpSPHBoundaries.validation.execution import CudaPool


def case(device,precision,count,repeats):
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    # Unit-cell R=.2 Stokes geometry, placed across the corner of the
    # fundamental chart. Repeat one resolved 16-site wall stencil to scale.
    center=np.array([.953125,.9375],dtype=precision)
    radius=float(np.dtype(precision).type(.2))
    support=.0625
    stencil=np.array([[13,0],[13,2],[12,5],[10,8],[9,10],[5,12],[2,13],[0,13],
                      [-2,13],[-5,12],[-8,10],[-10,9],[-12,5],[-13,2],[-13,0],[-19,0]])
    points=(center+stencil/64).astype(precision)
    points%=1
    relative=points.astype(float)-center.astype(float)
    relative-=np.floor(relative+.5)
    distance=np.linalg.norm(relative,axis=1)
    touched=distance<radius+support
    axes=np.array([.8,.6],dtype=precision)
    half=float(np.dtype(precision).type(.9375))
    spin=float(np.dtype(precision).type(.875))
    linear=np.array([.375,-.3125],dtype=precision)
    domain=SimpleNamespace(dim=2,min=arr([0.,0.]),max=arr([1.,1.]),periodic=arr([True,True],wp.bool))
    slots=makeHashMapSlots(count,domain,arr([support]),device=device)
    assert count%len(points)==0
    copies=count//len(points)
    x=arr(np.tile(points,(copies,1)))
    h=wp.full(count,support,dtype=real,device=device)
    grid=slots.update_device(x,h)
    geometry=Geometry.discs(arr([[0.,0.]]),arr([radius]))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                        periodic=domain.periodic,domain_max=domain.max,image_capacity=16,cell_capacity=1024,
                        frame=(arr(center),arr(np.eye(2))),device=device)
    q=wp.empty(count,dtype=vec,device=device)
    frame_status=wp.empty(1,dtype=int,device=device)
    search.local_queries_device(x,out=q,status=frame_status)
    gradients=[(0,),(1,),(0,0),(0,1),(1,1)]
    requests=(Request((0,0)),*(Request((0,0),d) for d in gradients))
    evaluator=Evaluator(geometry,requests,precision=precision,device=device,search=search)
    live=int(touched.sum())*copies
    batch=evaluator.prepare_device(q,h,pair_capacity=live)
    contact_status=wp.empty(1,dtype=int,device=device)
    gap=wp.empty_like(h)
    normal,hit,velocity=(wp.empty_like(q) for _ in range(3))
    feature,body=(wp.empty(count,dtype=int,device=device) for _ in range(2))
    overlap=wp.empty(count,dtype=bool,device=device)
    rigid=dict(world_point=hit,wall_velocity=velocity,linear_velocity=arr(linear),angular_velocity=arr([spin]),
               body_id=1,body_ids=body,solid_support=overlap,status=contact_status,world_positions=x)
    directions=arr(np.tile(np.r_[axes,0],(count,1)),vec)
    angles=wp.full(count,half,dtype=real,device=device)
    sector=wp.empty_like(h)

    def evaluate():
        batch.launch()
        batch.rigid_contact_device(gap,normal,feature,**rigid)
        batch.sector_area_device(directions,angles,sector)

    def complete():
        search.local_queries_device(x,out=q,status=frame_status)
        batch.update_device(q,h)
        evaluate()

    def with_core():
        slots.update_device(x,h)
        complete()

    _,first=setup_time(complete,device)
    pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    timings,audits={},{}
    for label,action in (('evaluate',evaluate),('complete',complete),('with_core',with_core)):
        timings[label]=rates(action,device,repeats,count,live)
        audits[label]=warmed_audit(action,device,precision,pool)
    resources=action_resources(evaluate,device)
    batch.check()
    assert batch.neighbors.check()==live
    assert contact_status.numpy()[0]==frame_status.numpy()[0]==0
    np.testing.assert_array_equal(body.numpy(),1)
    np.testing.assert_array_equal(feature.numpy(),0)
    np.testing.assert_array_equal(overlap.numpy(),np.tile(touched,copies))

    def error(output,truth,scale=1.):
        expected=np.tile(truth,(copies,)+(1,)*(truth.ndim-1))
        return float(np.max(abs(output-expected)*scale/(1+abs(expected)*scale)))

    reference=[]
    for point in relative:
        mass=mass_oracle(radius/support,np.linalg.norm(point)/support,224)
        gradient=disc_gradient([0.,0.],radius,point,support,224)
        hessian=disc_hessian([0.,0.],radius,point,support,224)
        reference.append([mass,*gradient,*hessian[(0,0,1),(0,1,1)]])
    reference=np.array(reference)
    radial=relative/distance[:,None]
    clearance=distance-radius
    physical_hit=points.astype(float)-clearance[:,None]*radial
    angular_velocity=linear+spin*radius*radial[:,::-1]*[-1.,1.]
    sectors=np.array([disc_sector_area([0.,0.],radius,p,support,axes,half,256) for p in relative])
    limits=np.array([1.,support,support,support**2,support**2,support**2])
    maximum=max(error(batch.numpy(),reference,limits),error(gap.numpy(),clearance,1/support),
                error(normal.numpy()[:,:2],radial),error(hit.numpy()[:,:2],physical_hit,1/support),
                error(velocity.numpy()[:,:2],angular_velocity),error(sector.numpy(),sectors,1/support**2))
    budget=1e-5 if precision=='float32' else 1e-10
    warm=all(not any(a['native'].values()) for a in audits.values())
    return dict(operator='jet-contact-sector',precision=precision,queries=count,live=live,contact_candidates=count,
                passed=maximum<=budget and warm,max_scaled_error=maximum,first_ms=first,
                timings=timings,audits=audits,resources=resources,
                storage_bytes=dict(geometry=geometry.array_bytes,search=search.array_bytes,batch=batch.bytes,
                                   core=slots.array_bytes,pairs=batch.pairs.capacity,workspace=batch.work.capacity))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    parser.add_argument('--counts',nargs='+',type=int)
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('generated evidence must be outside the checkout')
    device=wp.get_device(args.device)
    counts=args.counts or COUNTS['cuda' if device.is_cuda else 'cpu']
    core=Path(warpSPHCore.__file__).resolve().parents[2]
    report=dict(source=provenance(),device=str(device),hardware=device.name,warp=wp.__version__,rows=[],
                core_source_files={str(p.relative_to(core)):sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((core/'src').rglob('*.py'))})
    for precision in PRECISIONS:
        for count in counts:
            row=case(device,precision,count,args.repeats)
            report['rows'].append(row)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(precision,count,row['live'],row['max_scaled_error'],row['passed'],flush=True)
    if not all(row['passed'] for row in report['rows']):
        raise SystemExit(1)


if __name__=='__main__':
    main()
