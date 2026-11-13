"""Matched native C++/CUDA versus Warp solid stage benchmark, 2D/3D.

Uses solid_step_bench's slab, seed, support range and default batch/mesh sizes.
Warm compilation/uploads/capacity discovery are excluded from both timings.
GPU measurements acquire the ACSPH shared lock and reject other live workers.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
import warp as wp
from solid_step_bench import slab
from warpSPHBoundaries.fluxbridge.backends.warp import SolidEvaluator as WarpSolid
from warpSPHBoundaries.native import SolidEvaluator as NativeSolid


def paused_receipt(pid):
    registry=Path(os.environ.get('WARPSPH_GPU_COORDINATION_DIR','/tmp/warpsph-gpu-coordination'))/'paused-contexts.json'
    try:
        candidates=json.loads(registry.read_text()).get('contexts',[])
        entry=next((r for r in candidates if r.get('pid')==pid),None)
        if entry is None:return None
        path=Path(entry['directory'])
    except (OSError,ValueError,KeyError,TypeError):return None
    try:
        run=json.loads((path/'daemon-run.json').read_text())
        state=json.loads((path/'daemon-status.json').read_text())
        age=time.time()-(path/'daemon-status.json').stat().st_mtime
        if run.get('pid')!=pid or run.get('id')!=state.get('id') or state.get('status')!='paused' or age>60:return None
        progress={name:dict(size=(path/name).stat().st_size,mtime_ns=(path/name).stat().st_mtime_ns)
                  for name in ('progress.jsonl','solve-timing.jsonl','accepted-control.jsonl')}
        return dict(pid=pid,id=state['id'],status=state['status'],step=state.get('step'),time=state.get('time'),progress=progress)
    except (OSError,ValueError):return None


def gpu_state():
    command=['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader']
    rows=[]
    for line in subprocess.check_output(command,text=True).splitlines():
        pid=int(line.split(',')[0]);p=Path('/proc')/str(pid)
        if not p.exists():continue
        stat=(p/'stat').read_text().split(') ',1)[1].split()
        rows.append(dict(pid=pid,state=stat[0],cpu_ticks=int(stat[11])+int(stat[12]),command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),gpu=line,paused_receipt=paused_receipt(pid)))
    return rows


def acquire_gpu(wait_seconds=0.):
    path=Path(os.environ.get('WARPSPH_GPU_COORDINATION_DIR','/tmp/warpsph-gpu-coordination'))/'gpu.lock';path.parent.mkdir(parents=True,exist_ok=True)
    if not np.isfinite(wait_seconds) or wait_seconds<0:raise ValueError('Nonnegative finite lock wait required')
    handle=path.open('a');deadline=time.monotonic()+wait_seconds
    while True:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            remaining=deadline-time.monotonic()
            if remaining<=0:handle.close();raise
            time.sleep(min(.25,remaining))
    rows=gpu_state()
    for row in rows:
        if row['pid']==os.getpid() or row['state'] in ('T','t','Z'):continue
        if row['paused_receipt'] is not None:continue
        handle.close();raise RuntimeError('GPU window unavailable: another live compute worker '+str(row))
    return handle,rows


def timing_pair(warp_call,native_call,sync,repeats,iterations,min_sample_ms=50.):
    # Choose one common iteration count so both backends get sustained samples
    # without changing the workload or counting setup/compilation.
    pilots=[]
    for call in (warp_call,native_call):
        sync();start=time.perf_counter();call();sync();pilots.append(time.perf_counter()-start)
    iterations=max(iterations,int(np.ceil(min_sample_ms/1000/max(min(pilots),1e-6))))
    faster=(warp_call,native_call)[int(np.argmin(pilots))]
    # Amortize synchronization overhead in a real batch before choosing the
    # final common count. One-call pilots overestimate tiny kernel costs.
    for _ in range(2):
        sync();start=time.perf_counter()
        for _ in range(iterations):faster()
        sync();elapsed=time.perf_counter()-start
        if elapsed>=.9*min_sample_ms/1000:break
        iterations=max(iterations+1,int(np.ceil(iterations*(min_sample_ms/1000)/max(elapsed,1e-6))))
    values={'warp':[],'native':[]}
    for sample in range(repeats):
        order=[('warp',warp_call),('native',native_call)]
        if sample%2:order.reverse()
        for name,call in order:
            sync();start=time.perf_counter()
            for _ in range(iterations):call()
            sync();values[name].append((time.perf_counter()-start)*1000/iterations)
    result={name:dict(median_ms=float(np.median(v)),min_ms=min(v),samples_ms=v,sample_duration_ms=[t*iterations for t in v]) for name,v in values.items()}
    result['iterations_per_sample']=iterations
    result['minimum_sample_ms']=min_sample_ms
    result['warp_over_native']=result['warp']['median_ms']/result['native']['median_ms']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu');parser.add_argument('--dimension',type=int,choices=[2,3],default=2)
    parser.add_argument('--precision',choices=['float32','float64'],default='float64');parser.add_argument('--kernel',choices=['w2','w4'],default='w2')
    parser.add_argument('--particles',type=int,default=4096);parser.add_argument('--cells',type=int,default=12)
    parser.add_argument('--repeats',type=int,default=7);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if min(args.particles,args.cells,args.repeats)<1:parser.error('positive counts required')
    gpu=args.device.startswith('cuda');handle=None;before=[]
    if gpu:handle,before=acquire_gpu()
    torch.set_num_threads(1)
    d=args.dimension;rng=np.random.default_rng(810)
    dtype=np.float32 if args.precision=='float32' else np.float64
    q=rng.uniform(-1.,1.,(args.particles,d));q[:,1]=rng.uniform(0.,.6,len(q));q=q.astype(dtype)
    h=rng.uniform(.2,.3,len(q)).astype(dtype);vertices=slab(d,args.cells)
    start=time.perf_counter()
    ew=WarpSolid(vertices,device=args.device,precision=args.precision,kernel=args.kernel,bundle='lean',search='device')
    ref=ew.prepare(q,h).evaluate();count=ref.pair_count;capacity=int(np.ceil(count*1.25))+len(q)
    sw=ew.simulation(len(q),capacity)
    vector={(2,'float32'):wp.vec2f,(2,'float64'):wp.vec2d,(3,'float32'):wp.vec3f,(3,'float64'):wp.vec3d}[d,args.precision]
    xw=wp.array(q,dtype=vector,device=args.device);hw=wp.array(h,dtype=ew.api.real,device=args.device)
    cw=wp.ones(len(q),dtype=ew.api.real,device=args.device);gw=wp.ones(len(q),dtype=vector,device=args.device)
    en=NativeSolid(vertices,device=args.device,precision=args.precision,kernel=args.kernel,bundle='lean')
    sn=en.simulation(len(q),capacity);xn=torch.tensor(q,device=args.device);hn=torch.tensor(h,device=args.device)
    cn=torch.ones(len(q),device=args.device,dtype=en.dtype);gn=torch.ones((len(q),d),device=args.device,dtype=en.dtype)
    def sync():
        wp.synchronize_device(args.device)
        if gpu:torch.cuda.synchronize(args.device)
    for _ in range(3):sw.update(xw,hw);sw.contract(cw,gw);sn.update(xn,hn);sn.contract(cn,gn)
    assert sw.check()==sn.check()==count
    tol=1e-5 if args.precision=='float32' else 1e-10
    np.testing.assert_allclose(sn.aggregate.cpu(),sw.aggregate.numpy(),rtol=tol,atol=tol)
    np.testing.assert_allclose(sn.contraction.cpu(),sw.contraction.numpy(),rtol=tol,atol=tol)
    np.testing.assert_array_equal(sn.adjacency.element[:count].cpu(),sw.adjacency.element.numpy()[:count])
    setup=time.perf_counter()-start
    result=dict(device=args.device,dimension=d,precision=args.precision,kernel=args.kernel,bundle='lean',particles=len(q),elements=len(vertices),pairs=count,pair_capacity=capacity,setup_and_warmup_seconds=setup,torch_version=torch.__version__,warp_version=wp.__version__,native_workspace_bytes=sn.array_bytes,warp_workspace_bytes=sw.array_bytes,native_search_bytes=en.search.array_bytes,native_search_route=('tiled_exact' if sn.adjacency.tiled else 'bvh_exact'),warp_search_array_bytes=ew.search.array_bytes,cpu_threads=torch.get_num_threads(),cpu_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),gpu_processes_before=before,notes='Alternating synchronized wall-clock samples, same complete stage and cached contractions; compilation/uploads/sizing excluded; no fluid solve; paused context memory retained if present.')
    result['adjacency']=timing_pair(lambda:sw.adjacency.update(xw,hw),lambda:sn.adjacency.update(xn,hn),sync,args.repeats,1)
    result['full_update']=timing_pair(lambda:sw.update(xw,hw),lambda:sn.update(xn,hn),sync,args.repeats,1)
    result['cached_contraction']=timing_pair(lambda:sw.contract(cw,gw),lambda:sn.contract(cn,gn),sync,args.repeats,20)
    sw.check();sn.check()
    contention=[]
    if gpu:
        after=gpu_state();result['gpu_processes_after']=after
        baseline={r['pid']:r for r in before}
        for row in after:
            if row['pid']==os.getpid():continue
            old=baseline.get(row['pid'])
            if old is not None and old.get('paused_receipt') is not None and old['paused_receipt']==row.get('paused_receipt'):continue
            if old is None or row['cpu_ticks']!=old['cpu_ticks']:contention.append(row)
    result['contention_valid']=not contention
    result['contention_changes']=contention
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if handle:handle.close()
    if contention:raise RuntimeError('GPU peer activity changed during measurement; discard saved samples')

if __name__=='__main__':main()
