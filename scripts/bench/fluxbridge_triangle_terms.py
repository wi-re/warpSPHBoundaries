"""Required W^5 weights/jets through degree nine, with independent area oracles.

Correctness and explicit storage only; no throughput under shared GPU access.
"""
import argparse
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,Request,Evaluator,monomials
from warpSPHBoundaries.validation.power5 import fixtures,scalar_oracle
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from fluxbridge_primal import provenance


def compiler_report(args,requests):
    wp.init()
    from fluxbridge_precision_audit import compile_rows
    from warpSPHBoundaries.fluxbridge.triangle_func import functions
    rows=[]
    source=provenance()
    for precision in args.precisions:
        for kernel in args.kernels:
            api=functions(precision,power5_requests=requests,kernel=kernel)
            modules={stage.module.name:stage.module for stage in api.integration_stages}
            output=args.output.parent/(args.output.stem+'-compiler')/precision/kernel
            group=compile_rows(SimpleNamespace(output=output,arch=args.arch),precision,modules,{})
            for row in group:
                ptx=Path(row['ptx']);standalone=ptx.with_suffix('.standalone.ptx')
                standalone.write_bytes(ptx.read_bytes().rstrip(b'\0'))
                command=[str(Path(sys.executable).with_name('ptxas')),f'-arch=sm_{args.arch}','-v',str(standalone),'-o',str(ptx.with_suffix('.cubin'))]
                result=subprocess.run(command,capture_output=True,text=True,check=True)
                from fluxbridge_power5_cached_audit import precision_audit
                row.update(kernel=kernel,precision=precision,ptxas_command=command,static_resource_report=result.stdout+result.stderr,selected_type_audit=precision_audit(ptx.read_text(),precision))
                print(kernel,precision,result.stdout+result.stderr,flush=True)
            rows.extend(group)
    report=dict(source=source,arch=args.arch,degree=args.degree,requests=len(requests),rows=rows,
                scope='Static internal candidate code (canonical requests may reject); no numerical/traffic/occupancy/throughput acceptance')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    if any(not row['selected_type_audit']['passed'] for row in rows):raise RuntimeError('numerical precision conversion or unclassified opposite-type instruction in candidate code')


def main(args):
    requests=tuple(Request(a,ds,profile='kernel_power5') for a in monomials(2,args.degree)
                   for ds in {'all':((),(0,),(1,),(0,0),(0,1),(1,1)),
                              'scalar':((),),'gradient':((0,),(1,)),'hessian':((0,0),(0,1),(1,1))}[args.jets])
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('generated evidence must be outside the checkout')
    if args.compiler_only:return compiler_report(args,requests)
    families={}
    for request in requests:
        key=(sum(request.alpha),len(request.derivative))
        families.setdefault(key,[]).append(request)
    device=wp.get_device(args.device)
    if args.device.startswith('cuda') and not device.is_cuda:raise RuntimeError('CUDA required; no CPU substitution')
    rows=[];rejected=[];source=provenance()
    for precision in args.precisions:
        real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
        budget=1e-5 if precision=='float32' else 1e-10
        for kernel in args.kernels:
            for label,vertices,query in fixtures(precision):
                if label not in args.cases:continue
                g=Geometry(wp.array([vertices],dtype=real,device=device),2)
                grid=ParticleHashFixture([query],[1.],precision=precision,device=device)
                search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=4096,device=device)
                x=wp.array([[query[0],query[1],0.]],dtype=vec,device=device);h=wp.full(1,1.,dtype=real,device=device)
                measured=[]
                for (degree,order),family in families.items():
                    try:
                        ev=Evaluator(g,family,kernel=kernel,precision=precision,device=device,search=search)
                    except NotImplementedError as error:
                        admitted=[]
                        refused=[]
                        for request in family:
                            try:
                                Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=search)
                            except NotImplementedError:
                                refused.append(request)
                            else:
                                admitted.append(request)
                        if not refused:
                            raise
                        rejected.append(dict(kernel=kernel,precision=precision,case=label,
                            weight_degree=degree,derivative_order=order,requested_outputs=len(refused),
                            requests=[dict(alpha=r.alpha,derivative=r.derivative) for r in refused],
                            reason=str(error)))
                        if not admitted:
                            continue
                        family=admitted
                        ev=Evaluator(g,family,kernel=kernel,precision=precision,device=device,search=search)
                    batch=ev.prepare_device(x,h,pair_capacity=1)
                    batch.launch()
                    batch.check()
                    values=batch.values.numpy()[0].astype(float)
                    if ev.direct:
                        from warpSPHBoundaries.fluxbridge._triangle_direct import groups
                        launches=len(groups(tuple(family),not device.is_cuda))
                    else:
                        launches=len(ev.api.raw_stages or ev.api.integration_stages)
                    profile_bytes=(0 if ev.plan is None else sum(getattr(ev.plan,name).capacity
                        for name in ('data','meta','rows','primitives','groups')))
                    for value,request in zip(values,family):
                        coarse=scalar_oracle(vertices.astype(float),query.astype(float),128,
                                             alpha=request.alpha,derivative=request.derivative,kernel=kernel)
                        reference=scalar_oracle(vertices.astype(float),query.astype(float),256,
                                                 alpha=request.alpha,derivative=request.derivative,kernel=kernel)
                        error=abs(value-reference)/(1+abs(reference))
                        uncertainty=abs(reference-coarse)/(1+abs(reference))
                        relative=abs(value-reference)/abs(reference) if reference else None
                        relative_required=not request.derivative and (
                            label=='exterior' or (not degree and label.startswith('exterior')))
                        passed=(np.isfinite(value) and error<=budget and uncertainty<1e-12
                                and (not relative_required or relative is not None and relative<=budget))
                        measured.append(dict(kernel=kernel,precision=precision,case=label,alpha=request.alpha,
                            derivative=request.derivative,value=value,reference=reference,scaled_error=error,
                            relative_error=relative,relative_required=relative_required,
                            oracle_refinement=uncertainty,budget=budget,passed=bool(passed),
                            workspace_bytes=batch.work_storage.capacity,interaction_result_bytes=batch.pairs.capacity,
                            query_result_bytes=batch.values.capacity,integration_launches=launches,
                            profile_table_bytes=profile_bytes))
                rows.extend(measured)
                # Preserve per-case evidence if a later compilation is interrupted.
                interim=dict(source=source,device=str(device),device_name=device.name,warp=wp.__version__,
                    scope='W^5 weights/jets grouped by weight degree and derivative order',
                    complete=False,rows=rows,rejected_bundles=rejected)
                args.output.parent.mkdir(parents=True,exist_ok=True)
                args.output.write_text(json.dumps(interim,indent=2)+'\n')
                rejected_count=len(requests)-len(measured)
                passed_count=sum(r['passed'] for r in measured)
                worst=max((r['scaled_error'] for r in measured),default=0)
                print(f"{device} {kernel} {precision} {label}: {passed_count}/{len(measured)} measured pass, "
                      f"{rejected_count} requested outputs rejected, max scaled error={worst:.9g}",flush=True)
    report=dict(source=source,device=str(device),device_name=device.name,warp=wp.__version__,
        complete=True,scope='Required W^5 raw weights and kernel jets only; physical tensile is gradient/5; no native or AD',
        performance='Not measured; this driver is correctness/storage only',rows=rows,rejected_bundles=rejected)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    if not all(r['passed'] for r in rows):raise SystemExit('W^5 numerical qualification failed')
    if rejected:raise SystemExit('Some requested W^5 terms remain explicitly guarded')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compiler-only',action='store_true');p.add_argument('--arch',type=int,default=120);p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--jets',choices=['all','scalar','gradient','hessian'],default='all');p.add_argument('--degree',type=int,choices=range(10),default=9)
    p.add_argument('--precisions',nargs='+',choices=['float32','float64'],default=['float32','float64'])
    p.add_argument('--kernels',nargs='+',choices=['w2','w4','w6','cubic'],default=['w2','w4','w6','cubic'])
    p.add_argument('--cases',nargs='+',default=['clipped','exterior','rotated','full_disk','thin'])
    main(p.parse_args())
