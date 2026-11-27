"""Matched general-DAG and cubic-field native/Warp primal benchmark.

Same 4096-particle/12-cell 2D/3D slab, seed810 and [.2,.3] supports as the solid
suite. Frozen CSR/integral+reduction scope; setup/search/compilation are separate.
Both CPU/GPU timings require the shared quiet GPU window and paused-context guard.
"""
import argparse,json,os,time,subprocess
from pathlib import Path
import numpy as np
import torch
import warp as wp
from solid_step_bench import slab
from native_solid_bench import acquire_gpu,gpu_state,timing_pair
from warpSPHBoundaries.fluxbridge import Geometry,Request,baseline,adjacency,PolynomialField,monomials
from warpSPHBoundaries.fluxbridge.backends.warp import Evaluator as WarpEvaluator, FieldEvaluator as WarpField
from warpSPHBoundaries.native import Evaluator as NativeEvaluator,FieldEvaluator as NativeField

def lean(d):
    z=(0,)*d
    return [Request(z)]+[Request(z,(j,)) for j in range(d)]+[Request(tuple(int(k==a) for k in range(d)),(b,)) for a in range(d) for b in range(a,d)]

def check_window(before):
    after=gpu_state();old={r['pid']:r for r in before};current={r['pid']:r for r in after};changed=[]
    for pid,row in old.items():
        if pid==os.getpid():continue
        new=current.get(pid)
        if new is None:changed.append(dict(pid=pid,reason='peer disappeared'));continue
        if row.get('paused_receipt') is not None and row['paused_receipt']==new.get('paused_receipt'):continue
        if row['state'] not in ('T','t','Z') or row['state']!=new['state'] or row['cpu_ticks']!=new['cpu_ticks']:changed.append(new)
    for pid,row in current.items():
        if pid!=os.getpid() and pid not in old:changed.append(row)
    return after,changed

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu');p.add_argument('--dimension',type=int,choices=(2,3),default=2);p.add_argument('--family',choices=('analytic','field'),default='analytic');p.add_argument('--precision',choices=('float64','float32_compensated','float32'),default='float64');p.add_argument('--method',choices=('analytic','conditioned_boundary','tet_quadrature'),default='analytic');p.add_argument('--preparation',choices=('host','device'),default='host');p.add_argument('--kernel',choices=('w2','w4'),default='w2');p.add_argument('--channels',choices=('lean','baseline'),default='lean');p.add_argument('--particles',type=int,default=4096);p.add_argument('--cells',type=int,default=12);p.add_argument('--repeats',type=int,default=7);p.add_argument('--prepare-only',action='store_true');p.add_argument('--lock-wait-seconds',type=float,default=0.);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not np.isfinite(args.lock_wait_seconds) or args.lock_wait_seconds<0:p.error('Nonnegative finite lock wait required')
    if min(args.particles,args.cells,args.repeats)<1:p.error('Positive counts required')
    if args.method=='analytic' and args.precision=='float32':p.error('Raw analytic FP32 remains unqualified')
    if args.method!='analytic' and args.precision=='float32_compensated':p.error('Quadrature routes use ordinary FP32/FP64')
    if args.method=='conditioned_boundary' and args.dimension!=2:p.error('Conditioned boundary is 2D')
    if args.method=='tet_quadrature' and args.dimension!=3:p.error('Tetrahedral quadrature is 3D')
    if args.preparation=='device' and args.method!='tet_quadrature':p.error('Device preparation is tetrahedral only')
    gpu=args.device.startswith('cuda');handle=None;before=[]
    # A source CPU correctness-only preparation may run while simulations work.
    # All timings, even CPU timings, reserve a quiet coordinated window.
    if gpu or not args.prepare_only:handle,before=acquire_gpu(args.lock_wait_seconds)
    torch.set_num_threads(1);d=args.dimension;rng=np.random.default_rng(810);dtype=np.float64 if args.precision=='float64' else np.float32
    q=rng.uniform(-1.,1.,(args.particles,d));q[:,1]=rng.uniform(0.,.6,len(q));q=q.astype(dtype);h=rng.uniform(.2,.3,len(q)).astype(dtype);vertices=slab(d,args.cells);g=Geometry(vertices,d)
    started=time.perf_counter();neighbors=adjacency(g,q,h);search_seconds=time.perf_counter()-started;started=time.perf_counter();requests=lean(d) if args.channels=='lean' else baseline(d)
    common=dict(kernel=args.kernel,precision=args.precision,device=args.device,method=args.method,preparation=args.preparation,nodes=16)
    if args.family=='analytic':ew=WarpEvaluator(g,requests,**common);en=NativeEvaluator(g,requests,**common)
    else:
        values=np.random.default_rng(813).normal(size=(len(vertices),len(monomials(d,3)),d))*.1
        polynomials=[{alpha:values[i,j] for j,alpha in enumerate(monomials(d,3))} for i in range(len(vertices))]
        field=PolynomialField(g,polynomials);ew=WarpField(field,**common);en=NativeField(field,**common)
    bw=ew.prepare(q,h,neighbors=neighbors);bn=en.prepare(q,h,neighbors=neighbors)
    def sync():
        wp.synchronize_device(args.device)
        if gpu:torch.cuda.synchronize(args.device)
    for _ in range(3):bw.launch();bn.launch()
    sync();target=bw.numpy();observed=bn.numpy();tol=1e-10 if args.precision=='float64' else 1e-5
    error=float(np.max(abs(observed-target)/(1+abs(target)))) if target.size else 0.
    assert np.isfinite(observed).all() and error<tol,error
    actual_w=ew if args.family=='analytic' else ew.evaluator;actual_n=en if args.family=='analytic' else en.evaluator
    result=dict(method=args.method,preparation=args.preparation,nodes=16,lock_wait_seconds=args.lock_wait_seconds,family=args.family,dimension=d,device=args.device,precision=args.precision,kernel=args.kernel,channels=args.channels if args.family=='analytic' else 'cubic_vector',particles=len(q),elements=len(vertices),pairs=len(neighbors.query),columns=bn.columns,dag_width=actual_n.width,native_work_shape=list(bn.work.shape),native_workspace_bytes=bn.bytes,warp_workspace_bytes=bw.bytes,host_search_seconds=search_seconds,setup_compile_warmup_seconds=time.perf_counter()-started,maximum_scaled_parity_error=error,scope='Frozen same host CSR; device integral/profile/field contraction and query reduction; setup, host search and output readback excluded',prepare_only=args.prepare_only,torch=torch.__version__,warp=wp.__version__,repository_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cpu_threads=torch.get_num_threads(),cpu_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),gpu_processes_before=before)
    if not args.prepare_only:
        result['complete_batch']=timing_pair(bw.launch,bn.launch,sync,args.repeats,1)
        bw.launch();bn.launch();sync();np.testing.assert_array_equal(bn.numpy(),observed)
    if handle:
        after,changed=check_window(before);result.update(gpu_processes_after=after,contention_valid=not changed,contention_changes=changed);handle.close()
    else:changed=[]
    result['timing_qualified']=not args.prepare_only and not changed
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if changed:raise RuntimeError('GPU peer activity changed; discard timings')

if __name__=='__main__':main()
