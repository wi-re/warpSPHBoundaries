"""Explicit y^9 numerical/cost experiment; not a runtime evaluator or facade.

Only W2, h=1 and triangles wholly inside support are measured. Independent
quadrature and NumPy fixture/readback code live in this driver, never kernels.
No material action, search, extra moments or geometry continuation is performed.
"""
import argparse
import copy
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter
import numpy as np
import warp as wp
import fluxbridge_single_moment_kernels as scalar_kernels
from fluxbridge_single_moment_kernels import kernels
from fluxbridge_primal import provenance,timed,audit
from warpSPHBoundaries.fluxbridge.contract import Request
from warpSPHBoundaries.fluxbridge.triangle_plan import compile_plan


def fixtures(precision,case):
    v=np.array([[0.,0.],[1.,0.],[.2,.03]],dtype=precision)
    if case=='regular':v=np.array([[0.,0.],[.3,0.],[.06,.24]],dtype=precision)
    if case=='rotated':v=(v@np.array([[.8,-.6],[.6,.8]],dtype=precision)).astype(precision)
    a=.24+.02*(np.arange(32)%8);b=.24+.04*(np.arange(32)//8)
    q=np.vstack((v.mean(0,dtype=np.dtype(precision)),np.column_stack((1-a-b,a,b))@v)).astype(precision)
    # Predicate/host work is explicit validation fixture construction, not runtime.
    assert np.max(np.linalg.norm(v[None]-q[:,None],axis=2))<1
    return v,q


def oracle(v,q,scope,order,edge_index=2):
    """Independent Gauss area integral, or Euler edge integral; FP64 oracle only."""
    z,w=np.polynomial.legendre.leggauss(order);t=(z+1)/2;w=w/2
    v=v.astype(float);q=q.astype(float)
    if scope=='edge':
        p=v[edge_index]-q;r=v[(edge_index+1)%3]-q;delta=r-p;x=p+t[:,None]*delta
        radius=np.linalg.norm(x,axis=1)
        profile=sum(c*radius**n/(n+11) for n,c in [(0,7),(2,-70),(3,140),(4,-105),(5,28)])
        return float((delta[1]*p[0]-delta[0]*p[1])/np.pi*np.sum(w*x[:,1]**9*profile))
    a,b=np.meshgrid(t,t,indexing='ij');wa,wb=np.meshgrid(w,w,indexing='ij')
    bary=np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1)
    x=bary@v-q;radius=np.linalg.norm(x,axis=2)
    W=7/np.pi*(1-radius)**4*(1+4*radius)
    return float(np.sum(wa*wb*(1-a)*abs(np.linalg.det((v[1:]-v[0]).T))*W*x[:,:,1]**9))


def plan_for(api,device):
    original,_=compile_plan((Request((0,9)),),'w2',False)
    # This experiment is explicitly restricted to triangles inside support.
    # Keep only its one consumed profile, not the unused clipped-support plans.
    host=copy.copy(original)
    factor=original.outputs[-1][0][2]
    host.groups=[original.groups[original.interior_start]]
    host.interior_start=0;host.outputs=[[],[(0,2,factor)]]
    arrays=host.arrays()
    plan=api.Plan();retained=0
    for name,value in arrays.items():
        dtype=api.real if name in ('data','radii','unique_radii','factors','interior_limit') else int
        arr=wp.array(value,dtype=dtype,device=device)
        columns={'meta':3,'groups':4,'radius_modes':2,'primitives':4,'terms':2}.get(name)
        if columns is not None:arr=arr.reshape((len(value),columns))
        setattr(plan,name,arr);retained+=arr.size*wp.types.type_size_in_bytes(dtype)
    plan.compact=0;plan.slots=wp.empty((0,3),dtype=int,device=device)
    assert host.groups[host.interior_start][0]==(0,9)
    return plan,retained


def main(args):
    device=wp.get_device(args.device)
    if args.device.startswith('cuda') and not device.is_cuda:raise RuntimeError('CUDA explicitly required')
    result=dict(scope='W2 y^9 only, h=1; edge or full triangle, no search/material/reductions',
        source=provenance(),device=str(device),warp=wp.__version__,cpu=platform.processor(),
        loaded_benchmark={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__),Path(scalar_kernels.__file__)]},rows=[])
    if device.is_cuda:result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']).decode().strip()
    for precision in args.precisions:
        start=perf_counter();api=kernels(precision,args.edge_index);plan,plan_bytes=plan_for(api,device)
        setup_ms=(perf_counter()-start)*1000
        for case in args.cases:
            v,q=fixtures(precision,case)
            for scope in args.scopes:
                canonical=None
                if scope=='triangle':
                    facets=np.zeros((3,2,3),dtype=precision)
                    facets[:,0,:2]=v;facets[:,1,:2]=np.roll(v,-1,axis=0)
                    control_q=np.zeros((len(q),3),dtype=precision);control_q[:,:2]=q
                    work=wp.empty((len(q),3*plan.groups.shape[0]+1),dtype=api.real,device=device)
                    control=wp.empty(len(q),dtype=api.real,device=device)
                    wp.launch(api.canonical_control,len(q),inputs=[wp.array(facets,dtype=api.vec,device=device),wp.array(control_q,dtype=api.vec,device=device),plan,work,control],device=device)
                    canonical=control.numpy().astype(float)
                lo=np.array([oracle(v,x,scope,256,args.edge_index) for x in q]);truth=np.array([oracle(v,x,scope,512,args.edge_index) for x in q])
                refinement=float(np.max(abs(lo-truth)/np.maximum(abs(truth),1e-300)))
                assert refinement<1e-9,('oracle refinement',precision,case,scope,refinement)
                eligible=[]
                for x in q:
                    active=[]
                    for face in ([args.edge_index] if scope=='edge' else range(3)):
                        p=v[face]-x;r=v[(face+1)%3]-x
                        active.append(bool(p@p<.25 and r@r<.25 and 5*(p@r)>p@p+r@r))
                    eligible.append(sum(active))
                for count in args.counts:
                    # Independent per-interaction inputs, 33 distinct query positions.
                    # All host construction/uploads excluded from warmed timing.
                    vs=np.zeros((count,3,3),dtype=precision);vs[:,:,:2]=v
                    qs=np.zeros((count,3),dtype=precision);qs[:,:2]=q[np.arange(count)%len(q)]
                    vertices=wp.array(vs,dtype=api.vec,device=device);queries=wp.array(qs,dtype=api.vec,device=device)
                    out=wp.empty(count,dtype=api.real,device=device);pointers=(vertices.ptr,queries.ptr,out.ptr)
                    sample={};calls={}
                    for variant in args.variants:
                        kernel=getattr(api,variant+'_'+scope if scope=='edge' else variant+'_triangle')
                        def call(kernel=kernel):wp.launch(kernel,count,inputs=[vertices,queries,plan,out],device=device,block_dim=128)
                        calls[variant]=call
                        for _ in range(3):call()
                        wp.synchronize_device(device)
                        actual=out.numpy()[:len(q)].astype(float)
                        counters=audit(call,device)
                        assert all(counters[k]==0 for k in ('allocations','allocator_calls','copies','readbacks','synchronizations')),counters
                        # Change live queries in the same buffer, verify outputs, restore.
                        changed=qs.copy();changed[:,:2]=q[(np.arange(count)+1)%len(q)]
                        changed_device=wp.array(changed,dtype=api.vec,device=device)
                        wp.copy(queries,changed_device);call();got=out.numpy()[:len(q)].astype(float)
                        expected=np.roll(actual,-1)
                        # Last sampled output wraps to the next repeated fixture.
                        np.testing.assert_array_equal(got,expected)
                        wp.copy(queries,wp.array(qs,dtype=api.vec,device=device));call()
                        assert pointers==(vertices.ptr,queries.ptr,out.ptr)
                        errors=abs(actual-truth)/np.maximum(abs(truth),1e-300)
                        sample[variant]=dict(audit=counters,centroid=dict(actual=float(actual[0]),reference=float(truth[0]),relative_error=float(errors[0])),
                            max_relative_error=float(max(errors)),max_absolute_error=float(max(abs(actual-truth))),
                            fixture_actual=actual.tolist(),fixture_reference=truth.tolist(),fixture_relative_error=errors.tolist(),changed_input_checked=True)
                        if canonical is not None and variant=='existing':
                            # The isolated kernel applies the common factor per edge;
                            # canonical assembly applies it after summing the edges.
                            # Record that roundoff explicitly rather than silently
                            # treating a specialized benchmark as byte-identical.
                            difference=abs(actual-canonical)
                            sample[variant]['canonical_centroid']=float(canonical[0])
                            sample[variant]['canonical_max_absolute_difference']=float(max(difference))
                            sample[variant]['canonical_max_relative_difference']=float(max(difference/np.maximum(abs(canonical),1e-300)))
                    # Alternate measurement order to reduce a persistent ordering bias.
                    timings={variant:[] for variant in calls};events={variant:[] for variant in calls}
                    for repeat in range(args.repeats):
                        order=list(calls) if repeat%2==0 else list(calls)[::-1]
                        for variant in order:
                            measured=timed(calls[variant],device,1)
                            timings[variant]+=measured['samples_ms'];events[variant]+=measured['device_event_ms']
                    for variant in calls:
                        ms=float(np.median(timings[variant]));row=dict(precision=precision,case=case,scope=scope,variant=variant,count=count,edge_index=args.edge_index,
                            median_ms=ms,million_evaluations_per_second=count/ms/1000,samples_ms=timings[variant],event_ms=events[variant],
                            setup_compile_upload_ms=setup_ms,plan_bytes=plan_bytes,input_bytes=vs.nbytes+qs.nbytes,output_bytes=count*np.dtype(precision).itemsize,
                            dedicated_global_scratch_bytes=0,oracle_relative_refinement=refinement,eligible_edges_per_fixture=eligible,**sample[variant])
                        result['rows'].append(row)
                        print(precision,case,scope,variant,count,f'{count/ms/1000:.4f} M/s',f'centroid rel {sample[variant]["centroid"]["relative_error"]:.5g}',flush=True)
                    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',required=True);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--precisions',nargs='+',choices=['float32','float64'],default=['float32','float64'])
    p.add_argument('--cases',nargs='+',choices=['thin','rotated','regular'],default=['thin','rotated','regular'])
    p.add_argument('--scopes',nargs='+',choices=['edge','triangle'],default=['edge','triangle'])
    p.add_argument('--edge-index',type=int,choices=[0,1,2],default=2,help='diagnose a contribution to the same y^9 moment; triangle scope still sums all three')
    p.add_argument('--variants',nargs='+',choices=['existing','finite','stream','weighted','folded','reciprocal','long'],default=['existing','finite'])
    p.add_argument('--counts',nargs='+',type=int,default=[65536,262144,1048576]);p.add_argument('--repeats',type=int,default=7)
    main(p.parse_args())
