"""CPU/CUDA correctness receipt for the first W2^5 scalar/x-gradient milestones.

Uses the canonical frontend and an independent refined polar area oracle.
CUDA must be requested explicitly; this driver does not measure throughput.
"""
import argparse
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
from math import pi
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,Evaluator,Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.validation.power5 import fixtures,scalar_oracle,cancellation_kernel
from fluxbridge_primal import provenance


def compiler_report(args):
    wp.init()
    from fluxbridge_precision_audit import compile_rows
    from warpSPHBoundaries.fluxbridge.triangle_func import functions
    output=args.output.parent/(args.output.stem+'-compiler')
    modules={}
    for differential in (False,True):
        api=functions(args.precision,power5_requests=(Request((0,0),(0,) if differential else (),profile='kernel_power5'),),kernel='w2')
        for stage in api.integration_stages:modules[stage.module.name]=stage.module
    rows=compile_rows(SimpleNamespace(output=output,arch=120),args.precision,modules,{})
    for row in rows:
        ptx=Path(row['ptx']);standalone=ptx.with_suffix('.standalone.ptx')
        standalone.write_bytes(ptx.read_bytes().rstrip(b'\0'))
        command=[str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(standalone),'-o',str(ptx.with_suffix('.cubin'))]
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        from fluxbridge_power5_cached_audit import precision_audit
        row['ptxas_command']=command;row['static_resource_report']=result.stdout+result.stderr
        row['selected_type_audit']=precision_audit(ptx.read_text(),args.precision)
    report=dict(source=provenance(),precision=args.precision,arch=120,rows=rows,
                scope='Static CUDA scalar/x-gradient code only; no occupancy, executed traffic or throughput measurement')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(precision=args.precision,modules=len(rows),numeric_precision_conversions=sum(len(r['selected_type_audit']['numeric_conversions']) for r in rows))))
    if any(not row['selected_type_audit']['passed'] for row in rows):raise RuntimeError('numerical precision conversion or unclassified opposite-type instruction in powered code')


def main(args):
    if args.compiler_only:return compiler_report(args)
    device=wp.get_device(args.device)
    if args.device.startswith('cuda') and not device.is_cuda:raise RuntimeError('CUDA was requested; no CPU substitution')
    rows=[]
    for precision,budget in [('float32',1e-5),('float64',1e-10)]:
        real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
        for derivative in ((),(0,)):
            request=Request((0,0),derivative,profile='kernel_power5')
            for label,vertices,query in fixtures(precision):
                for scale in (1.,.7):
                    v=np.asarray(vertices*scale,dtype=precision);q=np.asarray(query*scale,dtype=precision)
                    h=np.asarray(scale,dtype=precision);V=v.astype(float)/float(h);Q=q.astype(float)/float(h)
                    reference=scalar_oracle(V,Q,128,differential=bool(derivative))
                    refined=scalar_oracle(V,Q,256,differential=bool(derivative))
                    g=Geometry(wp.array([v],dtype=real,device=device),2)
                    grid=ParticleHashFixture([q],[h],precision=precision,device=device)
                    search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=4096,device=device)
                    x=wp.array([[q[0],q[1],0.]],dtype=vec,device=device);support=wp.array([h],dtype=real,device=device)
                    ev=Evaluator(g,[request],kernel='w2',precision=precision,device=device,search=search)
                    b=ev.prepare_device(x,support,pair_capacity=1);b.launch();b.check()
                    actual=float(b.values.numpy()[0,0])*float(h)**(-request.scale)
                    error=abs(actual-refined)/(1+abs(refined));uncertainty=abs(refined-reference)/(1+abs(refined))
                    relative_error=abs(actual-refined)/abs(refined) if refined else None
                    relative_required=(label.startswith('exterior') and not derivative) or label=='exterior'
                    relative_passed=not relative_required or relative_error<=budget
                    row=dict(precision=precision,derivative=list(derivative),case=label,support=float(h),accuracy_status=ev.accuracy_status,
                             normalized_value=actual,normalized_reference=refined,scaled_error=error,
                             absolute_error=abs(actual-refined),relative_error=relative_error,relative_required=relative_required,relative_passed=relative_passed,
                             oracle_refinement=uncertainty,budget=budget,passed=bool(np.isfinite(actual) and error<=budget and uncertainty<1e-12 and relative_passed),
                             workspace_bytes=b.work_storage.capacity,workspace_row_scalars=b.work.shape[1],static_bytes=ev.static_bytes,
                             static_profile_table_bytes=sum(getattr(ev.plan,name).capacity for name in ('data','meta','rows','primitives','groups')))
                    if label=='exterior' and not derivative:
                        diagnostic=wp.empty((3,2),dtype=real,device=device)
                        vertices_device=wp.array(np.pad(v-q,((0,0),(0,1))),dtype=vec,device=device)
                        wp.launch(cancellation_kernel(precision),3,inputs=[vertices_device,real(h),diagnostic],device=device)
                        edge_values=diagnostic.numpy().astype(float)*(7/pi)**5
                        row['edge_diagnostics']={name:dict(values=edge_values[:,i].tolist(),sum_abs=float(np.abs(edge_values[:,i]).sum()),
                            condition=float(np.abs(edge_values[:,i]).sum()/abs(edge_values[:,i].sum()))) for i,name in enumerate(('regular','tail'))}
                    rows.append(row)
    report=dict(source=provenance(),device=str(device),warp=wp.__version__,
                scope='P0 W2^5 integral and one unweighted x-gradient only; scalar/x-gradient correctness, not full W^5 qualification',
                performance='not measured; uncontended GPU throughput deferred',
                qualification='Narrow scalar/x-gradient numerical candidate only. Exterior witness also requires relative error <=1e-5/1e-10; full terms and performance remain unqualified.',rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    for precision in ('float32','float64'):
        for derivative in ([],[0]):
            r=[row for row in rows if row['precision']==precision and row['derivative']==derivative]
            print(f'{device} {precision} derivative={derivative}: {sum(x["passed"] for x in r)}/{len(r)} checks (scaled + exterior relative), max scaled error={max(x["scaled_error"] for x in r):.9g}; workspace={r[0]["workspace_bytes"]} B')
    if not all(row['passed'] for row in rows):raise SystemExit('Scalar/gradient correctness failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compiler-only',action='store_true');p.add_argument('--precision',choices=['float32','float64'],default='float32');p.add_argument('--device',default='cpu',choices=['cpu','cuda:0']);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
