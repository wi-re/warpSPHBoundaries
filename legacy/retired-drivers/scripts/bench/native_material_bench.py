"""Matched native/Warp supplied-velocity material consumer, frozen CSR.

Targets follow native_flux_bench:4096 queries,12-cell slab, seed810, h[.2,.3].
Material inputs use seed813; P1 skeleton/P0 resistance are the existing defaults.
This times field integration/contraction plus material force/reaction actions.
Search, plan/setup/compilation, transfers and output readback are separate.
Both CPU and CUDA timings require the shared quiet simulation/GPU window.
"""
import argparse,json,os,time,subprocess,math
from pathlib import Path
import numpy as np
import torch
import warp as wp
from solid_step_bench import slab
from native_solid_bench import acquire_gpu,timing_pair
from native_flux_bench import check_window
from warpSPHBoundaries.fluxbridge import Geometry,adjacency
from warpSPHBoundaries.fluxbridge.material import ResistanceMaterial as WarpMaterial
from warpSPHBoundaries.fluxbridge.affine import AffineResistanceMaterial as WarpAffine
from warpSPHBoundaries.native import ResistanceMaterial as NativeMaterial,AffineResistanceMaterial as NativeAffine

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu');p.add_argument('--dimension',type=int,choices=(2,3),default=2);p.add_argument('--family',choices=('material','affine'),default='material');p.add_argument('--precision',choices=('float64','float32_compensated','float32'),default='float64');p.add_argument('--method',choices=('analytic','conditioned_boundary','tet_quadrature'),default='analytic');p.add_argument('--preparation',choices=('host','device'),default='host');p.add_argument('--kernel',choices=('w2','w4'),default='w2');p.add_argument('--particles',type=int,default=4096);p.add_argument('--cells',type=int,default=12);p.add_argument('--degree',type=int,choices=(0,1,2,3),default=1);p.add_argument('--resistance-degree',type=int,choices=(0,1,2,3),default=0);p.add_argument('--repeats',type=int,default=7);p.add_argument('--prepare-only',action='store_true');p.add_argument('--lock-wait-seconds',type=float,default=0.);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not np.isfinite(args.lock_wait_seconds) or args.lock_wait_seconds<0:p.error('Nonnegative finite lock wait required')
    if min(args.particles,args.cells,args.repeats)<1:p.error('Positive counts required')
    if args.method=='analytic' and args.precision=='float32':p.error('Raw analytic FP32 remains unqualified')
    if args.method!='analytic' and args.precision=='float32_compensated':p.error('Quadrature routes use ordinary FP32/FP64')
    if args.method=='conditioned_boundary' and args.dimension!=2:p.error('Conditioned boundary is2D')
    if args.method=='tet_quadrature' and args.dimension!=3:p.error('Tetrahedral quadrature is3D')
    if args.preparation=='device' and args.method!='tet_quadrature':p.error('Device preparation is tetrahedral only')
    if args.family=='affine' and args.degree==0:p.error('Affine material requires P1-P3 skeleton/test fields')
    gpu=args.device.startswith('cuda');handle=None;before=[]
    if gpu or not args.prepare_only:handle,before=acquire_gpu(args.lock_wait_seconds)
    torch.set_num_threads(1);d=args.dimension;rng=np.random.default_rng(810);dtype=np.float64 if args.precision=='float64' else np.float32
    q=rng.uniform(-1.,1.,(args.particles,d));q[:,1]=rng.uniform(0.,.6,len(q));q=q.astype(dtype);h=rng.uniform(.2,.3,len(q)).astype(dtype);vertices=slab(d,args.cells);g=Geometry(vertices,d)
    started=time.perf_counter();neighbors=adjacency(g,q,h);search_seconds=time.perf_counter()-started;started=time.perf_counter();rng=np.random.default_rng(813)
    A=math.comb(args.degree+d,d);R=math.comb(args.resistance_degree+d,d);controls=rng.normal(size=(len(vertices),A,d))*.1;factors=rng.normal(size=(len(vertices),R,d,d))*.1;D=factors@factors.swapaxes(-1,-2)+np.eye(d)*.2
    options=dict(velocity_degree=args.degree,resistance_degree=args.resistance_degree);common=dict(kernel=args.kernel,precision=args.precision,device=args.device,method=args.method,preparation=args.preparation,nodes=16)
    fw,fn=(WarpAffine,NativeAffine) if args.family=='affine' else (WarpMaterial,NativeMaterial)
    bw=fw(g,D,controls,**options).prepare(q,h,neighbors=neighbors,**common);bn=fn(g,D,controls,**options).prepare(q,h,neighbors=neighbors,**common)
    tensor=lambda a:torch.tensor(a,device=args.device,dtype=bn.batch.values.dtype)
    u=tensor(rng.normal(size=(len(q),d))*.1);mass=tensor(rng.uniform(.5,1.5,len(q)));L=tensor(rng.normal(size=(len(q),d,d))*.1)
    native_args=(u,mass,L) if args.family=='affine' else (u,mass);warp_args=tuple(wp.from_torch(t,dtype=bw.batch.evaluator.api.real) for t in native_args)
    warp_run=lambda:bw.apply_device(*warp_args);native_run=lambda:bn.apply_device(*native_args)
    def sync():
        wp.synchronize_device(args.device)
        if gpu:torch.cuda.synchronize(args.device)
    for _ in range(3):warp_run();native_run()
    sync();expected=warp_run();observed=native_run();sync();errors=[];names=['force','gradient_load','reaction','power'] if args.family=='affine' else ['force','reaction','power'];snapshots=[]
    for name,target,actual in zip(names,expected,observed):
        want=target.numpy();got=actual.cpu().numpy().copy();assert np.isfinite(got).all();error=float(np.max(abs(got-want)/(1+abs(want)))) if got.size else 0.;errors.append(dict(output=name,scaled_error=error));snapshots.append(got)
    if args.family=='affine':
        target=bw.rhs.numpy();got=bn.rhs.cpu().numpy();errors.append(dict(output='forcing',scaled_error=float(np.max(abs(got-target)/(1+abs(target)))) if got.size else 0.))
    error=max(row['scaled_error'] for row in errors);tol=1e-8 if args.precision=='float64' else 1e-5;assert error<tol,(error,errors)
    # Launch rejection is a setup gate, outside every measured function.
    launch=wp.launch
    def reject(*a,**kw):raise AssertionError('Native material consumer launched Warp')
    try:wp.launch=reject;native_run();sync()
    finally:wp.launch=launch
    result=dict(family=args.family,dimension=d,device=args.device,kernel=args.kernel,precision=args.precision,method=args.method,preparation=args.preparation,nodes=16,velocity_degree=args.degree,resistance_degree=args.resistance_degree,particles=len(q),elements=len(vertices),pairs=len(neighbors.query),columns=bn.batch.columns,dag_width=bn.batch.evaluator.width,native_work_shape=list(bn.batch.work.shape),native_workspace_bytes=bn.bytes,warp_workspace_bytes=bw.bytes,host_search_seconds=search_seconds,setup_compile_warmup_seconds=time.perf_counter()-started,maximum_scaled_parity_error=error,parity_budget=tol,output_errors=errors,warp_launch_rejection=True,scope='Frozen same CSR; field integral/profile/contraction/reduction plus material force/reaction/dissipation/affine action; setup/search/compilation/transfers/readback excluded',prepare_only=args.prepare_only,torch=torch.__version__,warp=wp.__version__,repository_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),cpu_threads=torch.get_num_threads(),cpu_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),gpu_processes_before=before)
    if not args.prepare_only:
        result['complete_batch']=timing_pair(warp_run,native_run,sync,args.repeats,1);native_run();sync()
        for actual,target in zip(native_run(),snapshots):np.testing.assert_array_equal(actual.cpu().numpy(),target)
    if handle:
        after,changed=check_window(before);result.update(gpu_processes_after=after,contention_valid=not changed,contention_changes=changed);handle.close()
    else:changed=[]
    result['timing_qualified']=not args.prepare_only and not changed;args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if changed:raise RuntimeError('GPU peer activity changed; discard timings')
if __name__=='__main__':main()
