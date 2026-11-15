"""F2 device geometry/pose, Core hash, periodic image and sparse-CSR costs.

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
    vertices=(coords[:,None,:]+np.vstack((np.zeros(d),np.eye(d)*2))[None]).astype(args.precision)
    def prepare(call):
        wp.synchronize_device(device);start=perf_counter();out=call();wp.synchronize_device(device)
        return out,(perf_counter()-start)*1e3
    reference=wp.array(vertices,dtype=real,device=device);geo,geometry_preparation_ms=prepare(lambda:Geometry(reference,d))
    rotation=wp.array(np.tile(np.eye(d),(e,1,1)),dtype=real,device=device)
    translation=wp.zeros((e,d),dtype=real,device=device)
    core=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    hashes={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core/'src').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report=dict(source=provenance(),core_files=hashes,core_runtime_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),device=str(device),device_name=device.name,warp=wp.__version__,precision=args.precision,dimension=d,periodic=args.periodic,rows=[],scope='F2 only: selected-type geometry/rigid pose preparation, actual Core producer, whole-element periodic images/cell tasks and stable sparse forward/reverse CSR. No 3D integration/material qualification.')
    domain=SimpleNamespace(dim=d,min=wp.zeros(d,dtype=real,device=device),max=wp.full(d,extent,dtype=real,device=device),periodic=wp.full(d,args.periodic,dtype=bool,device=device))
    for n in args.counts:
        q=(coords[np.arange(n)%e]+np.asarray([.2,.3,.4][:d])).astype(args.precision)
        q[::8]=(coords[np.arange(n)[::8]%e]+2.9).astype(args.precision)
        if args.periodic:q+=np.asarray(extent,dtype=args.precision)  # actual periodic producer wrapping
        h=wp.ones(n,dtype=real,device=device);x=wp.array(q,dtype=real,device=device)
        packed=wp.array(np.pad(q,((0,0),(0,3-d))),dtype=vec,device=device)
        bound=wp.ones(1,dtype=real,device=device)
        slots,slots_ms=prepare(lambda:makeHashMapSlots(n,domain,bound,device=device))
        grid,initial_producer_ms=prepare(lambda:slots.update_device(x,h))
        image_capacity=e*8 if args.periodic else None
        search,search_ms=prepare(lambda:DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=e*(36 if d==2 else 216),device=device,
                            **(dict(periodic=slots.periodicT,image_capacity=image_capacity) if args.periodic else {})))
        adj,adjacency_ms=prepare(lambda:DeviceAdjacency(search,n,n))
        def geometry_update():geo.update_pose_device(reference,rotation,translation)
        def producer():slots.update_device(x,h)
        def search_rebuild():search.rebuild_device()
        def adjacency():adj.update(packed,h)
        def complete():geometry_update();producer();search_rebuild();adjacency()
        for _ in range(3):complete()
        slots.check();geo.check();live=adj.check()
        expected=np.flatnonzero(np.arange(n)%8!=0);count=len(expected)
        np.testing.assert_array_equal(adj.query.numpy()[:live],expected)
        np.testing.assert_array_equal(adj.element.numpy()[:live],expected%e)
        np.testing.assert_array_equal(adj.shift.numpy()[:live],0)
        accuracy=dict(passed=live==count,exact_pairs=True,forward_and_reverse=True)
        ei=expected%e
        np.testing.assert_array_equal(adj.reverse.numpy()[:live],np.argsort(ei,kind='stable'))
        np.testing.assert_array_equal(adj.reverse_offsets.numpy(),np.r_[0,np.cumsum(np.bincount(ei,minlength=e))])
        calls=dict(geometry_update=geometry_update,producer=producer,search_rebuild=search_rebuild,adjacency=adjacency,complete=complete)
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
        assert adj.check()==count
        np.testing.assert_array_equal(adj.query.numpy()[:count],expected)
        np.testing.assert_array_equal(adj.element.numpy()[:count],expected%e)
        row=dict(queries=n,elements=e,interactions=count,accuracy=accuracy,timings=timings,audits=audits,
                 preparation_ms=dict(geometry=geometry_preparation_ms,slots=slots_ms,initial_producer=initial_producer_ms,search=search_ms,adjacency=adjacency_ms),
                 cell_tasks=search.check(),image_capacity=search.image_capacity,cell_capacity=search.cell_capacity,
                 storage=dict(geometry=geo.array_bytes,search=search.array_bytes,adjacency=adj.array_bytes,producer=slots.array_bytes,reference=reference.capacity,pose=rotation.capacity+translation.capacity),
                 stages={k:kernel_stages(v,device,3) for k,v in calls.items()})
        report['rows'].append(row)
        print(json.dumps({k:row[k] for k in ('queries','interactions','accuracy','timings','storage')}))
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--dimension',type=int,choices=[2,3],required=True);p.add_argument('--periodic',action='store_true');p.add_argument('--elements',type=int,default=4096)
    p.add_argument('--counts',type=int,nargs='+',required=True);p.add_argument('--repeats',type=int,default=9);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
