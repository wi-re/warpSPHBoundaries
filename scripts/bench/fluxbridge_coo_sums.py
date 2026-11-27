"""CUDA summation-only controls on captured, unchanged COO contributions.

No analytic integration is replaced. FP32/FP64 are separate selected-type
experiments. This small actual-wall reduction measures accuracy and latency,
not saturated integration throughput or a qualified full consumer action.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import warp as wp
from fluxbridge_primal import provenance,timed,audit

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision,block=128):
    real=getattr(wp,precision)

    @wp.kernel(module='unique',enable_backward=False)
    def direct(x:wp.array(dtype=real),active:wp.array(dtype=int),out:wp.array(dtype=real)):
        i=wp.tid()
        if active[i]:wp.atomic_add(out,0,x[i])

    @wp.kernel(module='unique',enable_backward=False)
    def serial(x:wp.array(dtype=real),active:wp.array(dtype=int),out:wp.array(dtype=real)):
        total=real(0.0)
        for i in range(x.shape[0]):
            if active[i]:total=total+x[i]
        out[0]=total

    @wp.kernel(module='unique',enable_backward=False)
    def compensated(x:wp.array(dtype=real),active:wp.array(dtype=int),out:wp.array(dtype=real)):
        total=real(0.0);residual=real(0.0)
        for i in range(x.shape[0]):
            if active[i]:
                value=x[i];new=total+value
                if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
                else:residual=residual+((value-new)+total)
                total=new
        out[0]=total+residual

    @wp.kernel(module='unique',enable_backward=False)
    def block_atomic(x:wp.array(dtype=real),active:wp.array(dtype=int),out:wp.array(dtype=real)):
        i=wp.tid();value=real(0.0)
        if i<x.shape[0]:
            if active[i]:value=x[i]
        total=wp.tile_sum(wp.tile(value))
        wp.tile_atomic_add(out,total)

    @wp.kernel(module='unique',enable_backward=False)
    def block_partials(x:wp.array(dtype=real),active:wp.array(dtype=int),out:wp.array(dtype=real)):
        i=wp.tid();value=real(0.0)
        if i<x.shape[0]:
            if active[i]:value=x[i]
        total=wp.tile_sum(wp.tile(value))
        wp.tile_store(out,total,offset=i//wp.static(block))

    @wp.kernel(module='unique',enable_backward=False)
    def finish(partials:wp.array(dtype=real),out:wp.array(dtype=real)):
        total=real(0.0);residual=real(0.0)
        for i in range(partials.shape[0]):
            value=partials[i];new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[0]=total+residual
    return dict(direct=direct,serial=serial,compensated=compensated,block_atomic=block_atomic,block_partials=block_partials,finish=finish)


def run(args):
    data=np.load(args.input);oracle=np.load(args.input.with_name('oracle.npz'))
    reference=math.fsum(oracle['contributions']);n=int(data['live']);rows=data['pair_rows']
    report=dict(source=provenance(),scope=__doc__,device=args.device,entries=n,selected_entries=len(rows),oracle=reference,rows=[])
    for precision,key in [('float32','fp32'),('float64','fp64')]:
        terms=data[key][:,6];exact=math.fsum(terms)
        a=np.zeros(n,dtype=precision);a[rows]=terms;mask=np.zeros(n,dtype=np.int32);mask[rows]=1
        real=getattr(wp,precision);x=wp.array(a,dtype=real,device=args.device);active=wp.array(mask,dtype=int,device=args.device)
        out=wp.zeros(1,dtype=real,device=args.device)
        for mode,block in [('direct',256),('serial',256),('compensated',256),('block_atomic',32),('block_atomic',128),('block_atomic',256),('block_partials',128)]:
            if args.profile_precision and (precision!=args.profile_precision or mode!='block_atomic' or block!=256):continue
            api=kernels(precision,block);partials=wp.empty((n+block-1)//block if mode=='block_partials' else 0,dtype=real,device=args.device)
            def action():
                out.zero_()
                if mode in ('serial','compensated'):wp.launch(api[mode],1,inputs=[x,active,out],device=args.device)
                elif mode=='block_partials':
                    wp.launch(api[mode],((n+block-1)//block)*block,inputs=[x,active,partials],block_dim=block,device=args.device)
                    wp.launch(api['finish'],1,inputs=[partials,out],device=args.device)
                else:wp.launch(api[mode],n,inputs=[x,active,out],block_dim=block,device=args.device)
            action();wp.synchronize_device(args.device)
            if args.profile_precision:return
            samples=[]
            for _ in range(20):action();samples.append(float(out.numpy()[0]))
            with wp.ScopedCapture(device=args.device) as capture:action()
            latency=timed(lambda:wp.capture_launch(capture.graph),wp.get_device(args.device),5)
            result=dict(precision=precision,mode=mode,block=block,samples=samples,
                max_accumulation_error=max(abs(v-exact)/(1+abs(exact)) for v in samples),
                max_total_error=max(abs(v-reference)/(1+abs(reference)) for v in samples),
                repeat_variation=(max(samples)-min(samples))/(1+abs(exact)),
                extra_partial_bytes=partials.capacity,graph_latency=latency,action_audit=audit(action,wp.get_device(args.device)))
            report['rows'].append(result);args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(precision,mode,block,{k:result[k] for k in ('max_accumulation_error','max_total_error','repeat_variation','extra_partial_bytes')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',required=True)
    p.add_argument('--profile-precision',choices=['float32','float64'])
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
