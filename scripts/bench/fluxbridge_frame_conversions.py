"""Selected-type vector/matrix frame transforms, with caller-owned outputs.

Rates count vectors/matrices (or round-trip bundles), never query-element
interactions. NumPy inputs, references and readback stay outside warmed calls.
"""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch
from fluxbridge_primal import timed,audit,provenance


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);d=args.dimension
    R=np.eye(d,dtype=args.precision);R[:2,:2]=[[.8,-.6],[.6,.8]]
    if d==3:R=R@np.asarray([[.6,0.,.8],[0.,1.,0.],[-.8,0.,.6]],dtype=args.precision)
    center=wp.zeros(d,dtype=real,device=device);rotation=wp.array(R,dtype=real,device=device)
    domain=SimpleNamespace(dim=d,min=wp.full(d,-2.,dtype=real,device=device),max=wp.full(d,2.,dtype=real,device=device),periodic=wp.zeros(d,dtype=bool,device=device))
    slots=makeHashMapSlots(1,domain,wp.ones(1,dtype=real,device=device),device=device)
    grid=slots.update_device(wp.zeros((1,d),dtype=real,device=device),wp.ones(1,dtype=real,device=device))
    geometry=Geometry(wp.array(np.vstack((np.zeros(d),np.eye(d)))[None],dtype=real,device=device),d)
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=512,
        device=device,frame=(center,rotation))
    core=Path(__import__('warpSPHCore').__file__).resolve().parents[2]
    core_files={str(p.relative_to(core)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core/'src').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report=dict(source=provenance(),core_files=core_files,device=str(device),precision=args.precision,dimension=d,rows=[],
        scope='Explicit selected-type Cartesian vector and rank-two tensor conversions. Rates count input vectors/matrices, not interactions or integration outputs; combined counts four-operation round-trip bundles.')
    budget=1e-5 if args.precision=='float32' else 1e-10
    for n in args.counts:
        rng=np.random.default_rng(708);v=rng.uniform(-1,1,(n,d)).astype(args.precision);A=rng.uniform(-1,1,(n,d,d)).astype(args.precision)
        matrices=(np.swapaxes(A,1,2)@A+np.eye(d)).astype(args.precision)
        vin=wp.array(v,dtype=real,device=device);minput=wp.array(matrices,dtype=real,device=device)
        vl=wp.empty_like(vin);vw=wp.empty_like(vin);ml=wp.empty_like(minput);mw=wp.empty_like(minput);status=wp.empty(1,dtype=int,device=device)
        def vector_local():search.vectors_to_local_device(vin,out=vl,status=status)
        def vector_world():search.vectors_to_world_device(vl,out=vw,status=status)
        def tensor_local():search.tensors_to_local_device(minput,out=ml,status=status)
        def tensor_world():search.tensors_to_world_device(ml,out=mw,status=status)
        def combined():vector_local();vector_world();tensor_local();tensor_world()
        for _ in range(3):combined()
        calls=dict(vector_to_local=vector_local,vector_to_world=vector_world,tensor_to_local=tensor_local,tensor_to_world=tensor_world,combined=combined)
        timings={name:timed(call,device,args.repeats) for name,call in calls.items()}
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:combined()
            timings['captured_combined']=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
        for value in timings.values():
            value['million_inputs_s']=n/np.median(value['device_event_ms'] or value['samples_ms'])/1000
            value['wall_million_inputs_s']=n/np.median(value['samples_ms'])/1000
        counters={name:audit(call,device) for name,call in calls.items()}
        assert all(all(c[k]==0 for k in ['allocations','allocator_calls','readbacks','synchronizations']) for c in counters.values())
        combined();assert status.numpy()[0]==0
        def error(actual,target):return float(np.max(abs(actual-target)/(1+abs(target))))
        errors=dict(vector_local=error(vl.numpy(),v.astype(float)@R.astype(float)),
            vector_roundtrip=error(vw.numpy(),v),tensor_local=error(ml.numpy(),np.einsum('ai,nab,bj->nij',R.astype(float),matrices.astype(float),R.astype(float))),
            tensor_roundtrip=error(mw.numpy(),matrices))
        row=dict(inputs=n,timings=timings,audits=counters,accuracy=dict(errors=errors,budget=budget,passed=max(errors.values())<=budget),
            caller_storage=sum(a.capacity for a in [vin,minput,vl,vw,ml,mw,status]),additional_retained_scratch=0)
        report['rows'].append(row);print(json.dumps(row),flush=True)
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--dimension',type=int,choices=[2,3],required=True);p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--repeats',type=int,default=9);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
