"""W^5 missing-implementation receipt; independent oracles retained for replacement.

This is validation tooling, never a runtime dependency. Failure reports remain
nonzero without prescribing which individual term to improve next.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Request,Evaluator
from fluxbridge_primal import ROOT,provenance,timed,audit


def main(args):
    spec=importlib.util.spec_from_file_location('triangle_oracles',ROOT/'tests/fluxbridge/test_triangle_primals.py')
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    device=wp.get_device(args.device)
    requests=[Request(alpha,derivative,profile='kernel_power5')
              for alpha in [(0,0),(1,0),(2,1)]
              for derivative in [(),(0,),(1,),(0,0),(0,1),(1,1)]]
    requests.append(Request((9,0),profile='kernel_power5'))
    source=provenance();rows=[]
    for kernel in args.kernels:
        try:
            Evaluator(Geometry([[[.12,.10],[.30,.10],[.12,.28]]],2),requests,
                      kernel=kernel,device=device)
        except NotImplementedError as error:
            rows.append(dict(kernel=kernel,status='unsupported',accepted=False,reason=str(error)))
            print(f'{kernel}: missing runtime implementation ({error})',flush=True)
            continue
        for label,vertices in [('inner',np.array([[.12,.10],[.30,.10],[.12,.28]])),
                               ('outer',np.array([[.60,.10],[.78,.10],[.60,.28]]))]:
            reference=oracle.powered_profile_oracle(vertices,np.zeros(2),requests,kernel,80)
            refined=oracle.powered_profile_oracle(vertices,np.zeros(2),requests,kernel,120)
            uncertainty=float(np.max(abs(reference-refined)/(1+abs(refined))))
            for precision,budget in [('float32',1e-5),('float64',1e-10)]:
                start=perf_counter()
                evaluator=Evaluator(Geometry([vertices],2),requests,kernel=kernel,
                                    precision=precision,device=device)
                prepared=perf_counter()
                batch=evaluator.prepare([[0,0]],1)
                searched=perf_counter()
                batch.launch();wp.synchronize_device(device)
                cold=perf_counter()
                samples=timed(batch.launch,device,args.repeats)
                counts=audit(batch.launch,device)
                value=batch.numpy()[0]
                errors=abs(value-refined)/(1+abs(refined))
                passed=np.isfinite(errors)&(errors<=budget)&(uncertainty<=1e-12)
                row=dict(kernel=kernel,case=label,precision=precision,budget=budget,
                         oracle_refinement=uncertainty,accepted=bool(passed.all()),
                         values=value.tolist(),reference=refined.tolist(),
                         scaled_errors=errors.tolist(),qualified_terms=passed.tolist(),
                         static_preparation_ms=(prepared-start)*1e3,
                         search_batch_preparation_ms=(searched-prepared)*1e3,
                         cold_action_ms=(cold-searched)*1e3,warm_complete_action=samples,
                         warm_operations=counts,static_bytes=evaluator.static_bytes,
                         batch_bytes=batch.bytes)
                rows.append(row)
                print(f'{kernel} {label} {precision}: {max(errors):.6g}, qualified={row["accepted"]}',flush=True)
    report=dict(source=source,device=str(device),warp=wp.__version__,requests=[
        dict(alpha=r.alpha,derivative=r.derivative,profile=r.profile,scale=r.scale) for r in requests],
        scope='W^5 runtime withdrawn; unsupported rows are missing implementation, not coverage or accepted support',rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if not all(row['accepted'] for row in rows):
        raise SystemExit('W^5 implementation MISSING; rejected algorithms were removed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=11)
    p.add_argument('--kernels',nargs='+',choices=['w2','w4','w6','cubic'],default=['w2','w4','w6','cubic'])
    main(p.parse_args())
