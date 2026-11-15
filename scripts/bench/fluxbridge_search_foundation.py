"""F2 device coordinate updates, Core hash, periodic image and sparse-CSR costs.

Independent structured candidate oracle is confined to this benchmark. No 3D
integration is timed or implied. Use large CUDA scaling; outputs are external.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import hashlib,json
from time import perf_counter
import numpy as np
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency
from fluxbridge_primal import timed,audit,kernel_stages,provenance


def main(args):
    device=wp.get_device(args.device);d=args.dimension;real=wp.float32 if args.precision=='float32' else wp.float64
    vec=wp.vec3 if args.precision=='float32' else wp.vec3d;e=args.elements
    side=int(np.ceil(e**(1/d)));extent=float(4*side)
    ids=np.arange(e);coords=np.column_stack([(ids//side**j)%side for j in range(d)])*4.
    rotation=np.eye(d,dtype=args.precision);rotation[:2,:2]=[[0.,-1.],[1.,0.]]
    center=np.full(d,extent/2+4,dtype=args.precision)
    if args.frame:
        coords-=2*(side-1)+1
        extent+=8
        if args.periodic:center[0]=0
    vertices=(coords[:,None,:]+np.vstack((np.zeros(d),np.eye(d)*2))[None]).astype(args.precision)
    if args.frame=='world':vertices=vertices@rotation.T+center
    def prepare(call):
        wp.synchronize_device(device);start=perf_counter();out=call();wp.synchronize_device(device)
        return out,(perf_counter()-start)*1e3
    reference=wp.array(vertices,dtype=real,device=device);geo,geometry_preparation_ms=prepare(lambda:Geometry(reference,d))
    core=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    hashes={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core/'src').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report=dict(source=provenance(),core_files=hashes,core_runtime_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),device=str(device),device_name=device.name,warp=wp.__version__,precision=args.precision,dimension=d,periodic=args.periodic,frame=args.frame,rows=[],scope='F2 preparation/search only; same-type geometry/frame update, Core producer and stable sparse forward/reverse CSR. Frame local/world modes use identical world particles and 90-degree rotated body, with matched exact candidate counts; local mode reuses geometry/bases. No analytic action or 3D integration rate is implied.')
    domain=SimpleNamespace(dim=d,min=wp.zeros(d,dtype=real,device=device),max=wp.full(d,extent,dtype=real,device=device),periodic=wp.full(d,args.periodic,dtype=bool,device=device))
    for n in args.counts:
        q=(coords[np.arange(n)%e]+np.asarray([.2,.3,.4][:d])).astype(args.precision)
        active=np.arange(n)%8!=7
        q[~active]=(coords[np.arange(n)[~active]%e]+2.9).astype(args.precision)
        seam=(np.arange(n)%side==0)&active
        if args.periodic and not args.frame:
            # Nonzero physical image shifts at an ordinary domain seam, not
            # merely wrapping translated interior queries back into the grid.
            q[seam,0]=-.2
            q+=np.asarray(extent,dtype=args.precision)
        if args.frame:q=q@rotation.T+center
        h=wp.ones(n,dtype=real,device=device);x=wp.array(q,dtype=real,device=device)
        packed=wp.array(np.pad(q,((0,0),(0,3-d))),dtype=vec,device=device)
        bound=wp.ones(1,dtype=real,device=device)
        center_device=wp.array(center,dtype=real,device=device);rotation_device=wp.array(rotation,dtype=real,device=device)
        slots,slots_ms=prepare(lambda:makeHashMapSlots(n,domain,bound,device=device))
        grid,initial_producer_ms=prepare(lambda:slots.update_device(x,h))
        image_capacity=e*8 if args.periodic else None
        search,search_ms=prepare(lambda:DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=e*(36 if d==2 else 216),device=device,
                            **(dict(frame=(center_device,rotation_device)) if args.frame=='local' else {}),
                            **(dict(periodic=slots.periodicT,image_capacity=image_capacity) if args.periodic else {})))
        adj,adjacency_ms=prepare(lambda:DeviceAdjacency(search,n,n))
        def geometry_update():geo.update_device(reference)
        def producer():slots.update_device(x,h)
        def search_rebuild():search.rebuild_device()
        def frame_update():search.update_frame_device(center_device,rotation_device)
        def query_transform():search.local_queries_device(x,out=packed,status=frame_status)
        def adjacency():adj.update(packed,h)
        frame_status=wp.empty(1,dtype=int,device=device)
        def complete():
            if args.frame=='local':frame_update();producer();query_transform()
            else:geometry_update();producer();search_rebuild()
            adjacency()
        for _ in range(3):complete()
        slots.check();geo.check();live=adj.check()
        expected=np.flatnonzero(active);count=len(expected)
        np.testing.assert_array_equal(adj.query.numpy()[:live],expected)
        np.testing.assert_array_equal(adj.element.numpy()[:live],expected%e)
        shifts=np.zeros((count,3),dtype=args.precision)
        if args.periodic and not args.frame:shifts[seam[expected],0]=extent
        if args.periodic and args.frame=='world':
            shifts[:,:d]=-extent*np.floor(q[expected]/extent)
        np.testing.assert_array_equal(adj.shift.numpy()[:live],shifts)
        accuracy=dict(passed=live==count,exact_pairs=True,forward_and_reverse=True)
        ei=expected%e
        np.testing.assert_array_equal(adj.reverse.numpy()[:live],np.argsort(ei,kind='stable'))
        np.testing.assert_array_equal(adj.reverse_offsets.numpy(),np.r_[0,np.cumsum(np.bincount(ei,minlength=e))])
        calls=dict(geometry_update=geometry_update,producer=producer,search_rebuild=search_rebuild,adjacency=adjacency,complete=complete)
        if args.frame=='local':
            del calls['geometry_update'];calls.update(frame_update=frame_update,query_transform=query_transform)
        timings={k:timed(v,device,args.repeats) for k,v in calls.items()}
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:complete()
            timings['captured_complete']=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
        for t in timings.values():
            samples=t['device_event_ms'] or t['samples_ms'];t['million_interactions_s']=count/np.median(samples)/1000
        pointers={k:v.ptr for k,v in vars(adj).items() if isinstance(v,wp.array)}
        audits={k:audit(v,device) for k,v in calls.items()}
        assert pointers=={k:v.ptr for k,v in vars(adj).items() if isinstance(v,wp.array)}
        assert all(all(a[k]==0 for k in ('allocations','allocator_calls','readbacks','synchronizations')) for a in audits.values())
        complete()  # Isolated frame/search stage measurements invalidate CSR.
        assert adj.check()==count
        np.testing.assert_array_equal(adj.query.numpy()[:count],expected)
        np.testing.assert_array_equal(adj.element.numpy()[:count],expected%e)
        row=dict(queries=n,elements=e,interactions=count,accuracy=accuracy,timings=timings,audits=audits,
                 preparation_ms=dict(geometry=geometry_preparation_ms,slots=slots_ms,initial_producer=initial_producer_ms,search=search_ms,adjacency=adjacency_ms),
                 cell_tasks=search.check(),image_capacity=search.image_capacity,cell_capacity=search.cell_capacity,
                 storage=dict(geometry=geo.array_bytes,search=search.array_bytes,adjacency=adj.array_bytes,producer=slots.array_bytes,reference=reference.capacity,
                              caller_inputs=x.capacity+h.capacity+packed.capacity+center_device.capacity+rotation_device.capacity+frame_status.capacity),
                 stages={k:kernel_stages(v,device,3) for k,v in calls.items()})
        report['rows'].append(row)
        print(json.dumps({k:row[k] for k in ('queries','interactions','accuracy','timings','storage')}))
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--dimension',type=int,choices=[2,3],required=True);p.add_argument('--periodic',action='store_true');p.add_argument('--elements',type=int,default=4096)
    p.add_argument('--frame',choices=['local','world'],help='Matched body-local frame update or world-coordinate rebuild control')
    p.add_argument('--counts',type=int,nargs='+',required=True);p.add_argument('--repeats',type=int,default=9);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
