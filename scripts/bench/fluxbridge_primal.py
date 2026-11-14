"""Matched Warp analytic primal receipts. Raw evidence belongs outside the checkout.

Run before and after a change with the same arguments and distinct --output.
No retired evaluator, solver, native backend or numerical runtime dependency.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import types
from time import perf_counter

import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import (
    Geometry, Evaluator, Request, baseline, monomials, PolynomialField,
    FieldEvaluator, ResistanceMaterial, AffineResistanceMaterial, adjacency,
)

ROOT = Path(__file__).resolve().parents[2]


def load_control(directory):
    """Read the pinned pre-change analytic control from an external snapshot.

    Only module names/imports change so it can coexist with the new pipeline.
    The control must be the post-cleanup ordinary analytic source, not an
    archived quadrature evaluator. Control hashes are recorded in the receipt.
    """
    loaded={};hashes={}
    for short in ('evaluate','fields'):
        path=directory/(short+'.py')
        source=path.read_text()
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if 'tet_quadrature' in source or 'float32_compensated' in source:
            raise ValueError('control must be the post-cleanup ordinary analytic implementation')
        if short=='fields':source=source.replace('from .evaluate import Evaluator,Batch','from ._a0_evaluate import Evaluator,Batch')
        name='warpSPHBoundaries.fluxbridge._a0_'+short
        module=types.ModuleType(name);module.__file__=str(path)
        module.__package__='warpSPHBoundaries.fluxbridge';sys.modules[name]=module
        exec(compile(source,str(path),'exec'),module.__dict__)
        loaded[short]=module
    return loaded,hashes


def control_action(control,family,geometry,owner,q,neighbors,opts):
    if family in ('occupancy','wall'):
        requests=[Request((0,0))] if family=='occupancy' else baseline(2)
        return control['evaluate'].Evaluator(geometry,requests,**opts).prepare(q,1.,neighbors=neighbors)
    if family in ('field','degree9'):
        return control['fields'].FieldEvaluator(owner.field,**opts).prepare(q,1.,neighbors=neighbors)
    from warpSPHBoundaries.fluxbridge.material import MaterialBatch
    from warpSPHBoundaries.fluxbridge.affine import AffineMaterialBatch
    field=control['fields'].FieldEvaluator(owner.material.field,**opts)
    batch=field.prepare(q,1.,neighbors=neighbors)
    if family=='affine':
        relative=q[neighbors.query]-neighbors.shift-owner.material.field.origins[neighbors.element]
        batch.field_relative=wp.array(np.pad(relative,((0,0),(0,1))),dtype=batch.evaluator.api.vec,device=opts['device'])
        return AffineMaterialBatch(owner.material,batch)
    return MaterialBatch(owner.material,batch)


def provenance():
    paths = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT
    ).decode().split('\0')
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
              for p in sorted(set(paths)) if p and (ROOT / p).is_file()}
    runtime={p:h for p,h in hashes.items() if p.startswith('src/')}
    return dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                files=hashes, tree_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                runtime_sha256=hashlib.sha256(json.dumps(runtime,sort_keys=True).encode()).hexdigest(),
                command=[sys.executable,*sys.argv],environment={k:os.environ.get(k) for k in ('WARP_CACHE_PATH','OPENBLAS_NUM_THREADS')})


def timed(call, device, repeats):
    samples = []
    submissions=[];events=[]
    start_event=wp.Event(device,enable_timing=True) if device.is_cuda else None
    end_event=wp.Event(device,enable_timing=True) if device.is_cuda else None
    for _ in range(repeats):
        wp.synchronize_device(device)
        start = perf_counter()
        if start_event:wp.record_event(start_event)
        call()
        submitted=perf_counter()
        if end_event:wp.record_event(end_event)
        wp.synchronize_device(device)
        samples.append((perf_counter() - start) * 1e3)
        submissions.append((submitted-start)*1e3)
        if start_event:events.append(wp.get_event_elapsed_time(start_event,end_event))
    return dict(median_ms=float(np.median(samples)), samples_ms=samples,
                submission_ms=submissions,device_event_ms=events)


def audit(call,device):
    """Python API counters; native allocator/driver activity needs separate profiling."""
    counts = dict(launches=0, allocations=0, allocator_calls=0, copies=0, readbacks=0, synchronizations=0)
    targets = [(wp, 'launch', 'launches'), (wp, 'empty', 'allocations'),
               (wp, 'zeros', 'allocations'), (wp.array, 'numpy', 'readbacks'),
               (wp, 'copy', 'copies'), (wp, 'synchronize_device', 'synchronizations'),
               (device.get_allocator(), 'allocate', 'allocator_calls')]
    saved = []
    try:
        for obj, name, counter in targets:
            original = getattr(obj, name)
            saved.append((obj, name, original))
            def wrapper(*args, _fn=original, _counter=counter, **kwargs):
                counts[_counter] += 1
                return _fn(*args, **kwargs)
            setattr(obj, name, wrapper)
        call()
    finally:
        for obj, name, original in reversed(saved):
            setattr(obj, name, original)
    return counts


def kernel_stages(call,device,repeats):
    """Time launches within complete, state-correct invocations.

    Replaying atomic count/fill kernels independently corrupts their scratch
    state. Record per-kernel events around the real call instead, so copies,
    clears, status resets and every dependency execute in their original order.
    Event instrumentation has overhead; complete-action timing stays separate.
    """
    launches=[];original=wp.launch
    def inventory(*args,**kwargs):
        launches.append(args[0] if args else kwargs['kernel'])
        return original(*args,**kwargs)
    try:
        wp.launch=inventory;call()
    finally:wp.launch=original
    wp.synchronize_device(device)
    rows=[dict(kernel=k.key,timing=dict(samples_ms=[],submission_ms=[],device_event_ms=[])) for k in launches]
    for _ in range(repeats):
        events=[(wp.Event(device,enable_timing=True),wp.Event(device,enable_timing=True)) for _ in launches] if device.is_cuda else None
        index=0
        def measured(*args,**kwargs):
            nonlocal index
            i=index;index+=1
            kernel=args[0] if args else kwargs['kernel']
            if kernel.key!=launches[i].key:raise RuntimeError('launch sequence changed while profiling')
            start=perf_counter()
            if events:wp.record_event(events[i][0])
            result=original(*args,**kwargs)
            submitted=perf_counter()
            if events:wp.record_event(events[i][1])
            rows[i]['timing']['samples_ms'].append((perf_counter()-start)*1e3)
            rows[i]['timing']['submission_ms'].append((submitted-start)*1e3)
            return result
        try:
            wp.launch=measured;call()
        finally:wp.launch=original
        if index!=len(launches):raise RuntimeError('launch count changed while profiling')
        wp.synchronize_device(device)
        if events:
            for row,(start,end) in zip(rows,events):row['timing']['device_event_ms'].append(wp.get_event_elapsed_time(start,end))
    for row in rows:
        row['timing']['median_ms']=float(np.median(row['timing']['samples_ms']))
        row['scope']='Events/submission around kernels in complete calls; scratch reset/order preserved; instrumentation overhead separate from complete timings'
    return rows


def run(args):
    device = wp.get_device(args.device)
    source=provenance()
    control,control_hashes=load_control(args.control_root) if args.control_root else (None,None)
    rows = []
    for precision in args.precisions:
        for count in args.counts:
            for family in args.families:
                if family in ('degree9', 'point', 'affine', 'profiles') and count > args.high_degree_limit:
                    continue
                start = perf_counter()
                if family=='profiles':
                    rows.append(dict(family=family,precision=precision,queries=count,kernel=args.kernel,
                                     status='unsupported',reason='Complete profile bundle requires W^5, whose runtime was withdrawn'))
                    continue
                triangle=np.array([[0.,0.],[2.,0.],[0.,2.]])
                g = Geometry([triangle+[args.spacing*i,0] for i in range(args.elements)], 2)
                rng = np.random.default_rng(852)
                q = .2 + rng.uniform(-.015, .015, (count, 2))
                q[:,0]+=(np.arange(count)%args.elements)*args.spacing
                q[:int(count*args.empty_fraction)]+=[1000+args.elements*args.spacing,1000]
                opts = dict(precision=precision, kernel=args.kernel, device=device)
                if family in ('occupancy', 'wall', 'cone', 'support'):
                    if family=='occupancy':requests=[Request((0,0))]
                    elif family=='wall':requests=list(baseline(2))
                    elif family=='cone':requests=[Request((0,0),(j,),profile='cone') for j in range(2)]
                    else:requests=[Request((0,0),profile='support')]
                    owner = Evaluator(g,requests, **opts)
                elif family in ('field', 'degree9'):
                    degree = 3 if family == 'field' else 9
                    alphas = monomials(2, degree)
                    owner = FieldEvaluator(PolynomialField(g, [dict(zip(alphas, np.eye(len(alphas)))) for _ in g.elements]), **opts)
                else:
                    rng = np.random.default_rng(22)
                    f = rng.normal(size=(args.elements, 10, 2, 2))
                    D = f @ f.swapaxes(-1, -2) + np.eye(2) * .2
                    u = rng.normal(size=(args.elements, 10, 2))
                    model = AffineResistanceMaterial if family == 'affine' else ResistanceMaterial
                    owner = model(g, D, u, resistance_degree=3, velocity_degree=3).compile(**opts)
                static_ms = (perf_counter() - start) * 1e3
                start = perf_counter()
                neighbors = adjacency(g, q, 1.,exhaustive=args.exhaustive)
                search_ms = (perf_counter() - start) * 1e3
                start = perf_counter()
                action = owner.prepare(q, 1., neighbors=neighbors)
                prepare_ms = (perf_counter() - start) * 1e3
                batch = action.batch if hasattr(action, 'batch') else action
                if family in ('point', 'affine'):
                    real = batch.evaluator.api.real
                    velocity = wp.array(np.ones((count, 2)), dtype=real, device=device)
                    mass = wp.array(np.full(count, .7), dtype=real, device=device)
                    inputs = [velocity, mass]
                    if family == 'affine':
                        inputs.append(wp.array(np.zeros((count, 2, 2)), dtype=real, device=device))
                    call = lambda: action.apply_device(*inputs)
                else:
                    call = batch.launch
                cold = timed(call, device, 1)
                call()
                warm = timed(call, device, args.repeats)
                counts = audit(call,device)
                row = dict(family=family, precision=precision, queries=count, kernel=args.kernel,
                           elements=args.elements,spacing=args.spacing,empty_fraction=args.empty_fraction,exhaustive=args.exhaustive,
                           interactions=batch.count, columns=batch.columns, dag_width=batch.evaluator.width,
                           storage_bytes=action.bytes, static_ms=static_ms, search_ms=search_ms,
                           prepare_ms=prepare_ms, cold=cold, warm=warm, counters=counts,
                           readback=timed(batch.numpy, device, args.repeats))
                row['static_storage_bytes']=getattr(owner,'static_bytes',getattr(getattr(owner,'evaluator',None),'static_bytes',None))
                if hasattr(batch, 'integrate'):
                    row['moments'] = timed(batch.integrate, device, args.repeats)
                    row['translations'] = timed(batch.translate, device, args.repeats)
                    row['contractions'] = timed(batch.contract, device, args.repeats)
                if args.kernel_stages:
                    row['kernel_stages']=kernel_stages(call,device,args.repeats)
                if batch.complete_candidates:
                    x=wp.array(np.pad(q,((0,0),(0,1)))-batch.evaluator.coordinate_origin,dtype=batch.evaluator.api.vec,device=device)
                    h=wp.array(np.ones(count),dtype=batch.evaluator.api.real,device=device)
                    def update():batch.update_device(x,h)
                    def update_action():update();call()
                    update_action();wp.synchronize_device(device)
                    row['device_update']=timed(update,device,args.repeats)
                    row['device_update_and_action']=timed(update_action,device,args.repeats)
                    row['update_action_counters']=audit(update_action,device)
                # The pinned generic control predates distinct profile
                # normalization. It cannot serve as a cone/support comparator.
                if control and family not in ('cone','support'):
                    old=control_action(control,family,g,owner,q,neighbors,opts)
                    old_call=(lambda:old.apply_device(*inputs)) if family in ('point','affine') else old.launch
                    old_call();call();wp.synchronize_device(device)
                    old_batch=old.batch if hasattr(old,'batch') else old
                    row['control_storage_bytes']=old.bytes
                    if family=='affine':
                        # The frozen FieldBatch predates the shared relative
                        # buffer and does not count the control adapter's array.
                        row['control_storage_bytes']+=old_batch.field_relative.capacity
                    old_ev=old_batch.evaluator
                    static_arrays=[old_ev.facets,old_ev.starts,old_ev.scales]
                    static_arrays.extend(getattr(old_ev.plan,name) for name in
                        ('f','dep','fr','b','br','v','vr','offsets','term_kind','term_index','term_value'))
                    if hasattr(old_batch,'owner'):
                        static_arrays.extend(getattr(old_batch.owner,name) for name in
                            ('terms','factors','origins','coefficients'))
                    row['control_static_storage_bytes']=sum(a.capacity for a in static_arrays)
                    current_arrays=[batch.values];old_arrays=[old_batch.values]
                    if family in ('point','affine'):
                        for name in ('force','reaction','power'):
                            current_arrays.append(getattr(action,name));old_arrays.append(getattr(old,name))
                        if family=='affine':current_arrays.append(action.gradient_load);old_arrays.append(old.gradient_load)
                    row['control_current_scaled_difference']=max(float(np.max(abs(a.numpy()-b.numpy())/(1+abs(a.numpy())))) if a.size else 0.
                                                                 for a,b in zip(current_arrays,old_arrays))
                    a=[];b=[]
                    for repeat in range(args.repeats):
                        if repeat%2:
                            b.append(timed(old_call,device,1));a.append(timed(call,device,1))
                        else:
                            a.append(timed(call,device,1));b.append(timed(old_call,device,1))
                    row['interleaved_current']=a;row['interleaved_control']=b
                    row['control_counters']=audit(old_call,device)
                row['warm_interactions_per_second']=batch.count*1e3/warm['median_ms']
                if warm['device_event_ms']:
                    row['warm_device_interactions_per_second']=batch.count*1e3/float(np.median(warm['device_event_ms']))
                if 'interleaved_current' in row:
                    for label in ('current','control'):
                        samples=row['interleaved_'+label]
                        row['interleaved_'+label+'_interactions_per_second']=batch.count*1e3/float(np.median([s['median_ms'] for s in samples]))
                rows.append(row)
                print(json.dumps({k: row[k] for k in ('family', 'precision', 'queries', 'warm', 'storage_bytes')}), flush=True)
    cpuinfo=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    cpu_model=next((line.split(':',1)[1].strip() for line in cpuinfo.splitlines() if line.startswith('model name')),platform.processor())
    return dict(source=source,control_source_hashes=control_hashes, hardware=dict(platform=platform.platform(), processor=cpu_model,
                affinity=sorted(os.sched_getaffinity(0)), load=os.getloadavg(), warp=wp.__version__,
                device=str(device),device_name=device.name,arch=device.arch if device.is_cuda else None,cuda_available=wp.is_cuda_available()), rows=rows,
                scope='CPU wall or synchronized device wall milliseconds; GPU events separate; no solver-throughput claim; API and device-allocator counters; same-output analytic control has known FP32 accuracy failures')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--kernel', default='w2')
    p.add_argument('--precisions', nargs='+', default=['float32', 'float64'])
    p.add_argument('--counts', type=int, nargs='+', default=[1, 32, 128, 2048, 32768])
    p.add_argument('--families', nargs='+', choices=['occupancy','wall','field','degree9','point','affine','cone','support','profiles'],
                   default=['occupancy', 'wall', 'field', 'degree9', 'point', 'affine'])
    p.add_argument('--high-degree-limit', type=int, default=128)
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--control-root',type=Path)
    p.add_argument('--elements',type=int,default=1)
    p.add_argument('--spacing',type=float,default=3.)
    p.add_argument('--empty-fraction',type=float,default=0.)
    p.add_argument('--exhaustive',action='store_true')
    p.add_argument('--kernel-stages',action='store_true')
    args = p.parse_args()
    if args.elements<1 or not 0<=args.empty_fraction<=1:p.error('positive element count and empty fraction in [0,1] required')
    receipt = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
