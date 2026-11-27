"""Compare canonical raw triangle actions against an exact source snapshot.

Run this same driver in separate processes with PYTHONPATH selecting the desired
package source. Evidence must be written outside the checkout. NumPy, timing
synchronization and readback are diagnostic only, never runtime dependencies.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import warp as wp
import warpSPHBoundaries.fluxbridge as fluxbridge
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.validation.execution import ResidentExecution,AllocationPeak,CudaPool


def timing(call,device,repeats):
    samples=[];events=[]
    a=wp.Event(device,enable_timing=True) if device.is_cuda else None
    b=wp.Event(device,enable_timing=True) if device.is_cuda else None
    for _ in range(repeats):
        wp.synchronize_device(device);start=perf_counter()
        if a:wp.record_event(a)
        call()
        if b:wp.record_event(b)
        wp.synchronize_device(device);samples.append(perf_counter()-start)
        if a:events.append(wp.get_event_elapsed_time(a,b)*1e-3)
    return dict(seconds=float(np.median(samples)),samples_seconds=samples,event_seconds=events)


def resources(kernel,device,block):
    if not device.is_cuda:return None
    with wp.ScopedDevice(device):return cuda_resources(kernel,device,block)


def cuda_resources(kernel,device,block):
    driver=ct.CDLL('libcuda.so.1')
    get=driver.cuFuncGetAttribute;get.argtypes=[ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p];get.restype=ct.c_int
    hooks=kernel.module.execs[(device.context,block)].get_kernel_hooks(kernel)
    out={}
    for attr,key in [(1,'static_shared_bytes'),(3,'local_bytes_per_thread'),(4,'registers_per_thread')]:
        value=ct.c_int();status=get(ct.byref(value),attr,hooks.forward)
        if status:raise RuntimeError(('cuFuncGetAttribute',status))
        out[key]=value.value
    occupancy=driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occupancy.argtypes=[ct.POINTER(ct.c_int),ct.c_void_p,ct.c_int,ct.c_size_t];occupancy.restype=ct.c_int
    active=ct.c_int();status=occupancy(ct.byref(active),hooks.forward,block,hooks.forward_smem_bytes)
    if status:raise RuntimeError(('cuOccupancyMaxActiveBlocksPerMultiprocessor',status))
    attribute=driver.cuDeviceGetAttribute;attribute.argtypes=[ct.POINTER(ct.c_int),ct.c_int,ct.c_int];attribute.restype=ct.c_int
    threads=ct.c_int();status=attribute(ct.byref(threads),39,device.ordinal)
    if status:raise RuntimeError(('cuDeviceGetAttribute',status))
    out.update(block_dim=block,theoretical_occupancy_percent=100.*active.value*block/threads.value,
               measured_occupancy=None,measured_spill_traffic=None)
    path=Path(wp.config.kernel_cache_dir)/kernel.module.get_module_identifier(block_dim=block)/kernel.module._get_compile_output_name(device,block_dim=block)
    out.update(compiled_file=str(path),compiled_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if path.suffix=='.ptx':
        import re
        lines=[line.split('//')[0].strip() for line in path.read_text().splitlines() if ';' in line and not line.lstrip().startswith('.')]
        out.update(f32_instruction_lines=sum(bool(re.search(r'\.f32(?:\s|\.)',s)) for s in lines),
                   f64_instruction_lines=sum(bool(re.search(r'\.f64(?:\s|\.)',s)) for s in lines),
                   physical_precision_conversion_lines=[s for s in lines if re.search(r'cvt[^;]*(?:f32\.f64|f64\.f32)',s)])
    return out


def run(n,precision,kernel,operator,device,repeats,workload='interior'):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    e=(n+31)//32;side=int(np.ceil(np.sqrt(e)))
    roots=np.column_stack((np.arange(e)%side,np.arange(e)//side))*4
    vertices=(roots[:,None,:]+np.array([[[0.,0.],[1.,0.],[0.,1.]]])).astype(precision)
    i=np.arange(n);local=np.column_stack((.25+.002*(i%8),.25+.004*((i%32)//8)))
    q=(roots[i//32]+local).astype(precision)
    if workload=='exterior':
        vertices=(roots[:,None,:]+np.array([[[.6,.1],[.78,.1],[.6,.28]]])).astype(precision)
        q=roots[i//32].astype(precision)
    positions=wp.array(q,dtype=real,device=device);h=wp.ones(n,dtype=real,device=device)
    queries=wp.array(np.column_stack((q,np.zeros(n))),dtype=vec,device=device)
    domain=SimpleNamespace(dim=2,min=wp.array([-2.,-2.],dtype=real,device=device),
        max=wp.array([4*side+2.,4*side+2.],dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    wp.synchronize_device(device);start=perf_counter()
    geometry=fluxbridge.Geometry(wp.array(vertices,dtype=real,device=device),2)
    slots=makeHashMapSlots(n,domain,wp.ones(1,dtype=real,device=device),device=device)
    grid=slots.update_device(positions,h)
    search=fluxbridge.DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                                 cell_capacity=e*64,device=device)
    request_name,_,action_name=operator.partition(":")
    jets=((),(0,),(1,),(0,0),(0,1),(1,1))
    ordinary_low=(tuple(fluxbridge.Request((0,0),d) for d in jets)+
                  tuple(fluxbridge.Request(a,d) for a in ((1,0),(0,1)) for d in jets[:3])+
                  tuple(fluxbridge.Request((0,0),d,profile='cone') for d in ((0,),(1,)))+
                  (fluxbridge.Request((0,0),profile='support'),))
    quadratic_weights=((2,0),(1,1),(0,2))
    quadratic_jets=tuple(fluxbridge.Request(a,d) for a in quadratic_weights for d in jets)
    low_jets=ordinary_low+tuple(fluxbridge.Request(a,d) for a in ((1,0),(0,1)) for d in jets[3:])+quadratic_jets
    ordinary_cubic_jets=low_jets+tuple(fluxbridge.Request((3-i,i),d) for i in range(4) for d in jets)
    weighted_hessian=(fluxbridge.Request((1,1),(0,1),profile='kernel_power5'),)
    powered_jet_and_first=(tuple(fluxbridge.Request((0,0),d,profile='kernel_power5') for d in jets)+
                           tuple(fluxbridge.Request(a,profile='kernel_power5') for a in ((1,0),(0,1))))
    requests={
        'delta_morris':(
            (fluxbridge.Request((0,0)),)
            + tuple(fluxbridge.Request((0,0),(j,)) for j in range(2))
            + tuple(fluxbridge.Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2))
            + tuple(fluxbridge.Request((0,0),(j,),profile='cone') for j in range(2))
            + tuple(fluxbridge.Request((0,0),(j,j)) for j in range(2))
            + tuple(fluxbridge.Request((0,0),(j,),profile='kernel_power5') for j in range(2))
            + (fluxbridge.Request((0,0),profile='support'),fluxbridge.Request((0,0),profile='viscosity_morris'))),
        'scalar':(fluxbridge.Request((0,0)),),
        'jet':tuple(fluxbridge.Request((0,0),d) for d in [(),(0,),(1,),(0,0),(0,1),(1,1)]),
        'moment':tuple(fluxbridge.Request(a) for a in [(1,0),(0,1)]),
        'power5_first':tuple(fluxbridge.Request(a,profile='kernel_power5') for a in [(1,0),(0,1)]),
        'power5_jet_and_first':powered_jet_and_first,
        'power5_jet_first_with_ordinary':powered_jet_and_first+ordinary_cubic_jets,
        'power5_ordinary_quadratic':weighted_hessian+ordinary_low+
            tuple(fluxbridge.Request(a) for a in quadratic_weights),
        'power5_ordinary_quadratic_jet':weighted_hessian+ordinary_low+quadratic_jets,
        'power5_ordinary_low_jet':weighted_hessian+low_jets,
        'power5_ordinary_cubic_jet':weighted_hessian+ordinary_cubic_jets,
        'power5_weighted_and_ordinary':(
            fluxbridge.Request((0,2),profile='kernel_power5'),
            fluxbridge.Request((0,0)),
            fluxbridge.Request((0,3),(0,1),profile='kernel_power5'),
            fluxbridge.Request((1,0),(1,)),
            fluxbridge.Request((0,0),(1,1)),
            fluxbridge.Request((2,4),(1,),profile='kernel_power5'),
            fluxbridge.Request((0,0),(0,),profile='cone')),
        'power5_scalar':(fluxbridge.Request((0,0),profile='kernel_power5'),),
        'power5_hessian':tuple(fluxbridge.Request((0,0),ds,profile='kernel_power5')
                               for ds in ((0,0),(0,1),(1,1))),
        'power5_linear_gradient':tuple(fluxbridge.Request(a,(j,),profile='kernel_power5')
                                       for a in ((1,0),(0,1)) for j in (0,1)),
        'power5_linear_hessian':tuple(fluxbridge.Request(a,ds,profile='kernel_power5')
                                      for a in ((1,0),(0,1)) for ds in ((0,0),(0,1),(1,1))),
        'power5_quadratic_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                        for a in ((2,0),(1,1),(0,2))),
        'power5_cubic_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                    for a in ((3,0),(2,1),(1,2),(0,3))),
        'power5_quartic_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                      for a in ((4,0),(3,1),(2,2),(1,3),(0,4))),
        'power5_quintic_scalar':tuple(fluxbridge.Request((5-i,i),profile='kernel_power5') for i in range(6)),
        'power5_sextic_scalar':tuple(fluxbridge.Request((6-i,i),profile='kernel_power5') for i in range(7)),
        'power5_septic_pure_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5') for a in ((7,0),(0,7))),
        'power5_septic_scalar':tuple(fluxbridge.Request((7-i,i),profile='kernel_power5') for i in range(8)),
        'power5_octic_pure_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5') for a in ((8,0),(0,8))),
        'power5_octic_scalar':tuple(fluxbridge.Request((8-i,i),profile='kernel_power5') for i in range(9)),
        'power5_ninth_scalar':tuple(fluxbridge.Request((9-i,i),profile='kernel_power5') for i in range(10)),
        'power5_octic_unit_exponent_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                                 for a in ((7,1),(1,7))),
        'power5_ninth_unit_exponent_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                                 for a in ((8,1),(1,8))),
        'power5_ninth_pure_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5') for a in ((9,0),(0,9))),
        'power5_ninth_scalar':tuple(fluxbridge.Request((9-i,i),profile='kernel_power5') for i in range(10)),
        'power5_ninth_minimum2_cross_scalar':tuple(fluxbridge.Request(a,profile='kernel_power5')
                                                  for a in ((7,2),(2,7))),
        'power5_c2_ninth_mixed_scalar':tuple(fluxbridge.Request((i,9-i),profile='kernel_power5')
                                            for i in (8,6,5,4,3,1)),
        'power5_mixed_quintic_scalar':tuple(fluxbridge.Request((5-i,i),profile='kernel_power5') for i in range(1,5)),
        'power5_mixed_sextic_scalar':tuple(fluxbridge.Request((6-i,i),profile='kernel_power5') for i in range(1,6)),
        'power5_mixed_septic_scalar':tuple(fluxbridge.Request((7-i,i),profile='kernel_power5') for i in range(1,7)),
        'power5_mixed_octic_scalar':tuple(fluxbridge.Request((8-i,i),profile='kernel_power5') for i in range(1,8)),
        'power5_mixed_ninth_scalar':tuple(fluxbridge.Request((9-i,i),profile='kernel_power5') for i in range(1,9)),
        'power5_octic_minimum2_scalar':tuple(fluxbridge.Request((8-i,i),profile='kernel_power5') for i in range(2,7)),
        'power5_ninth_minimum2_scalar':tuple(fluxbridge.Request((9-i,i),profile='kernel_power5') for i in range(2,8)),
        'power5_ninth_minimum3_scalar':tuple(fluxbridge.Request((9-i,i),profile='kernel_power5') for i in range(3,7)),
        'power5_quadratic_gradient':tuple(fluxbridge.Request(a,(j,),profile='kernel_power5')
                                           for a in ((2,0),(1,1),(0,2)) for j in (0,1)),
        'power5_quadratic_hessian':tuple(fluxbridge.Request(a,ds,profile='kernel_power5')
                                          for a in ((2,0),(1,1),(0,2)) for ds in ((0,0),(0,1),(1,1))),
        'power5_cubic_gradient':tuple(fluxbridge.Request(a,(j,),profile='kernel_power5')
                                      for a in ((3,0),(2,1),(1,2),(0,3)) for j in (0,1)),
        'power5_cubic_hessian':tuple(fluxbridge.Request(a,ds,profile='kernel_power5')
                                     for a in ((3,0),(2,1),(1,2),(0,3)) for ds in ((0,0),(0,1),(1,1))),
        'power5_quartic_gradient':tuple(fluxbridge.Request(a,(j,),profile='kernel_power5')
                                        for a in ((4,0),(3,1),(2,2),(1,3),(0,4)) for j in (0,1)),
        'power5_quartic_hessian':tuple(fluxbridge.Request(a,ds,profile='kernel_power5')
                                       for a in ((4,0),(3,1),(2,2),(1,3),(0,4)) for ds in ((0,0),(0,1),(1,1))),
        'power5_quintic_gradient':tuple(fluxbridge.Request((5-i,i),(j,),profile='kernel_power5')
                                        for i in range(6) for j in (0,1)),
        'power5_quintic_hessian':tuple(fluxbridge.Request((5-i,i),ds,profile='kernel_power5')
                                       for i in range(6) for ds in ((0,0),(0,1),(1,1))),
        'power5_sextic_gradient':tuple(fluxbridge.Request((6-i,i),(j,),profile='kernel_power5')
                                        for i in range(7) for j in (0,1)),
        'power5_sextic_hessian':tuple(fluxbridge.Request((6-i,i),ds,profile='kernel_power5')
                                       for i in range(7) for ds in ((0,0),(0,1),(1,1))),
        'power5_ninth_gradient':tuple(fluxbridge.Request((9-i,i),(j,),profile='kernel_power5')
                                        for i in range(10) for j in (0,1)),
        'power5_ninth_hessian':tuple(fluxbridge.Request((9-i,i),ds,profile='kernel_power5')
                                       for i in range(10) for ds in ((0,0),(0,1),(1,1))),
        'power5_octic_gradient':tuple(fluxbridge.Request((8-i,i),(j,),profile='kernel_power5')
                                        for i in range(9) for j in (0,1)),
        'power5_octic_hessian':tuple(fluxbridge.Request((8-i,i),ds,profile='kernel_power5')
                                       for i in range(9) for ds in ((0,0),(0,1),(1,1))),
        'power5_septic_gradient':tuple(fluxbridge.Request((7-i,i),(j,),profile='kernel_power5')
                                        for i in range(8) for j in (0,1)),
        'power5_septic_hessian':tuple(fluxbridge.Request((7-i,i),ds,profile='kernel_power5')
                                       for i in range(8) for ds in ((0,0),(0,1),(1,1))),
        'power5_gradient':tuple(fluxbridge.Request((0,0),(j,),profile='kernel_power5') for j in range(2)),
        'first_gradient':tuple(fluxbridge.Request(a,(j,)) for a in [(1,0),(0,1)] for j in range(2)),
        'cone':tuple(fluxbridge.Request((0,0),(j,),profile='cone') for j in range(2)),
        'support':(fluxbridge.Request((0,0),profile='support'),),
        'sector':(),
    }[request_name]
    ev=fluxbridge.Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device,search=search)
    if action_name in ('field','loads'):
        adjacency=fluxbridge.DeviceAdjacency(search,n,n,build_reverse=action_name=='loads')
        adjacency.update(queries,h)
        batch=ev.bind_device(adjacency)
        status=wp.zeros(1,dtype=int,device=device)
        if action_name=='field':
            fields=wp.full((e,1),.75,dtype=real,device=device)
            final=wp.empty((n,len(requests),1),dtype=real,device=device)
            call=lambda:batch.interpolate_device(fields,out=final,status=status)
        else:
            loads=wp.ones((n,len(requests),1),dtype=real,device=device)
            volumes=wp.full(n,.5,dtype=real,device=device)
            final=wp.empty((e,1),dtype=real,device=device)
            call=lambda:batch.transpose_device(loads,volumes,final,status=status)
    else:
        if action_name not in ('','collected'):
            raise ValueError(f'unknown action {action_name}')
        batch=ev.prepare_device(queries,h,pair_capacity=n,transpose=action_name=='collected')
        if action_name=='collected' and not batch.pairs.capacity:
            raise NotImplementedError('explicit transpose preparation does not retain pair results for this operator')
        call=batch.launch;final=batch.values
    if operator=='sector':
        axes=wp.full(n,vec(1.,0.,0.),dtype=vec,device=device)
        half=wp.full(n,1.2,dtype=real,device=device)
        final=wp.empty(n,dtype=real,device=device)
        call=lambda:batch.sector_area_device(axes,half,final)
    wp.synchronize_device(device);cold_preparation=perf_counter()-start
    for _ in range(3):call()
    wp.synchronize_device(device);batch.check();live=batch.neighbors.check()
    if live!=n:raise RuntimeError(('unexpected work',n,live))
    action=timing(call,device,repeats)
    def update():
        slots.update_device(positions,h);search.rebuild_device();batch.update_device(queries,h)
    update();call();batch.check()
    preparation=timing(update,device,repeats)
    def complete():update();call()
    complete_rate=timing(complete,device,repeats)
    pool=CudaPool(device) if device.is_cuda else None
    if pool:pool.reset_high()
    pool_before=pool.snapshot() if pool else None
    with AllocationPeak() as tracker:
        with ResidentExecution(device,allocations=True,precision=precision) as guard:call()
        peak=tracker.snapshot()
    wp.synchronize_device(device)
    pool_after=pool.snapshot() if pool else None
    if peak['allocation_count']:raise RuntimeError(('warmed allocations',peak))
    batch.check()
    observed=[];launch=wp.launch
    def record(k,*args,**kw):
        result=launch(k,*args,**kw)
        observed.append((k,kw.get('block_dim') or k.module.options.get('block_dim',256)))
        return result
    wp.launch=record
    try:call()
    finally:wp.launch=launch
    wp.synchronize_device(device)
    stages=[];seen=set()
    for k,block in observed:
        key=(k.get_mangled_name(),block)
        if key not in seen:
            seen.add(key);stages.append(dict(kernel=key[0],module=k.module.name,resources=resources(k,device,block)))
    output_rows=final.shape[0]
    selected=np.unique(np.linspace(0,output_rows-1,min(32,output_rows),dtype=int));sample=final.numpy().reshape((output_rows,-1))[selected]
    if not np.isfinite(sample).all():raise RuntimeError('nonfinite output')
    owned={name:getattr(batch,name).capacity for name in ('work_storage','pairs','values')}
    if operator=='sector' or action_name:owned['values']=final.capacity
    return dict(queries=n,elements=e,interactions=live,precision=precision,kernel=kernel,operator=operator,
        direct=getattr(batch,'direct',False) or getattr(batch,'local_powered_raw',False),
        cold_preparation_seconds=cold_preparation,
        producer_search_update=preparation,action=action,complete=complete_rate,
        action_million_interactions_per_second=live/action['seconds']/1e6,
        complete_million_interactions_per_second=live/complete_rate['seconds']/1e6,
        storage=owned,analytic_workspace_bytes=owned['work_storage'],retained_pair_results_bytes=owned['pairs'],
        bytes_per_interaction={k:v/live for k,v in owned.items()},adjacency_bytes=batch.neighbors.array_bytes,
        static_bytes=ev.static_bytes,warmed_native_allocations=peak,cuda_pool_before=pool_before,cuda_pool_after=pool_after,
        launch_count=len(observed),stages=stages,
        resident_launches=list(guard.launches.values()),sample_indices=selected.tolist(),sample_values=sample.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu')
    p.add_argument('--counts',default='4096,16384');p.add_argument('--kernels',default='w2,w6')
    p.add_argument('--precisions',default='float32,float64');p.add_argument('--operators',default='scalar,jet')
    p.add_argument('--workload',choices=('interior','exterior'),default='interior',
                   help='Place queries inside their triangle or outside it with the triangle inside support.')
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();device=wp.get_device(a.device);rows=[];rejected=[]
    checkout=Path(__file__).resolve().parents[2]
    if a.output.resolve().is_relative_to(checkout):
        raise ValueError('generated measurement evidence must be outside the checkout')
    root=Path(fluxbridge.__file__).parent
    hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.py')}
    report=dict(device=str(device),hardware=device.name,warp_version=wp.__version__,source=str(root),source_sha256=hashes,
        command=__import__('sys').argv,workload=a.workload,
        scope='same typed producer and search for raw, field and load actions; diagnostics and JIT excluded from warmed times',
        stages='Direct stages fuse evaluation with query reduction or field/load contraction. Collected baseline stages are individually named.',
        hardware_counters='No achieved occupancy or spill-traffic measurement; driver resource attributes and theoretical ceilings only.',
        rows=rows,rejected=rejected)
    for n in map(int,a.counts.split(',')):
        for precision in a.precisions.split(','):
            for kernel in a.kernels.split(','):
                for operator in a.operators.split(','):
                    try:
                        row=run(n,precision,kernel,operator,device,a.repeats,a.workload)
                    except NotImplementedError as error:
                        rejected.append(dict(interactions=n,precision=precision,kernel=kernel,operator=operator,reason=str(error)))
                        print(n,precision,kernel,operator,'guarded',flush=True)
                    else:
                        rows.append(row)
                        print(n,precision,kernel,operator,round(row['action_million_interactions_per_second'],3),flush=True)
                    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    if hashes!={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.py')}:
        raise RuntimeError('source changed during measurements')


if __name__=='__main__':main()
