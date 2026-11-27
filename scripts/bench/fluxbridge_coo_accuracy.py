"""Independent single-coefficient diagnosis of the existing eight-wall COO case.

Host numerical work, quadrature and readbacks in this file are validation only.
Production modules never import this file. Probe storage is diagnostic only;
it records six P0 jets and one coefficient contribution per adjacency entry.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,PolynomialField,FieldEvaluator
from warpSPHBoundaries.fluxbridge import _device_differential as differential
from fluxbridge_primal import provenance


@lru_cache(None)
def angular_rule(order):
    return np.polynomial.legendre.leggauss(order)


def constant_jets(vertices,query,support,order=64):
    """Independent ray/triangle clipping, analytic radial integral, angular Gauss.

    Splits include vertices, edge-parallel rays and edge-line/unit-circle
    crossings. Every ray intersects all three oriented halfplanes; this does
    not reuse production Green primitives, endpoint tables or triangulation.
    """
    p=(np.asarray(vertices,dtype=float)-np.asarray(query,dtype=float))/support
    cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
    if cross(p[1]-p[0],p[2]-p[0])<0:p=p[::-1]
    edges=np.roll(p,-1,axis=0)-p
    offsets=-cross(edges,p)
    cuts=[0.,2*np.pi]
    cuts.extend(np.mod(np.arctan2(p[:,1],p[:,0]),2*np.pi))
    for edge,offset in zip(edges,offsets):
        phi=np.arctan2(edge[0],-edge[1])
        cuts.extend(np.mod([phi-np.pi/2,phi+np.pi/2],2*np.pi))
        c=-offset/np.linalg.norm(edge)
        if abs(c)<1:cuts.extend(np.mod([phi-np.arccos(c),phi+np.arccos(c)],2*np.pi))
    cuts=np.array(sorted(set(cuts)));t,w=angular_rule(order)
    theta=((t[:,None]+1)*(np.diff(cuts)[None,:]/2)+cuts[:-1]).ravel()
    weights=(w[:,None]*np.diff(cuts)[None,:]/2).ravel()
    ux,uy=np.cos(theta),np.sin(theta)
    lo=np.zeros_like(theta);hi=np.ones_like(theta)
    for edge,offset in zip(edges,offsets):
        slope=edge[0]*uy-edge[1]*ux
        bound=-offset/slope
        lo=np.maximum(lo,np.where(slope>0,bound,0))
        hi=np.minimum(hi,np.where(slope<0,bound,1))
    valid=(hi>lo)&(hi>0)&(lo<1)
    lo=np.where(valid,np.clip(lo,0,1),0);hi=np.where(valid,np.clip(hi,0,1),0)
    result=np.zeros(6)
    for n,c in enumerate(np.array([1,0,-10,20,-15,4])*7/np.pi):
        if c==0:continue
        result[0]+=np.dot(weights,c*(hi**(n+2)-lo**(n+2))/(n+2))
        if n:
            radial=weights*n*c*(hi**(n+1)-lo**(n+1))/(n+1)
            result[1]-=radial@ux;result[2]-=radial@uy
            radial=weights*c*(hi**n-lo**n)
            result[3]+=radial@(1+(n-2)*ux*ux)
            result[4]+=radial@((n-2)*ux*uy)
            result[5]+=radial@(1+(n-2)*uy*uy)
    return result/np.array([1,support,support,support**2,support**2,support**2])


def fixture(side,precision,device,*,rounded_inputs=False):
    """Same layout as fluxbridge_coo.py; only P0, no slow serial control."""
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    N=side*side;dx=1/side;radius=2.6*dx
    axis=(np.arange(side)+.5)*dx
    q=np.stack(np.meshgrid(axis,axis),axis=-1).reshape(N,2)
    vertices=[]
    for x0,x1,y0,y1 in [(-.125,0.,0.,1.),(1.,1.125,0.,1.),(0.,1.,-.125,0.),(0.,1.,1.,1.125)]:
        vertices.extend([[[x0,y0],[x1,y0],[x0,y1]],[[x1,y0],[x1,y1],[x0,y1]]])
    vertices=np.array(vertices)
    # Explicit oracle construction from FP32-rounded input values. This is not
    # a runtime promotion: the separately constructed evaluator remains FP64.
    if rounded_inputs:radius=float(np.float32(radius))
    q=q.astype(precision);vertices=vertices.astype(precision)
    source=wp.array(q,dtype=real,device=device);h=wp.full(N,radius,dtype=real,device=device)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
    domain=SimpleNamespace(dim=2,min=wp.full(2,-.25,dtype=real,device=device),max=wp.full(2,1.25,dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    slots=makeHashMapSlots(N,domain,wp.full(1,radius,dtype=real,device=device),device=device)
    grid=slots.update_device(source,h);geo=Geometry(wp.array(vertices,dtype=real,device=device),2)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=8*(int(1.5/radius)+4)*(int(.25/radius)+4),device=device)
    coeff=np.random.default_rng(744).normal(size=(8,1,2)).astype('float32')*np.float32(.1)
    owner=FieldEvaluator(PolynomialField(geo,wp.array(coeff.astype(precision),dtype=real,device=device),degree=0),differential=True,hessian=True,precision=precision,device=device,search=search)
    b=owner.prepare_device(x,h,pair_capacity=32*side,transpose=True)
    b.combined_api=differential.combined_kernels(precision,2,6,True,0,True,atomic=True)
    ell=float(np.float32(.13)) if rounded_inputs else .13
    loads={k:wp.full(v.shape,ell,dtype=v.dtype,device=device) for k,v in b.results.items()}
    volumes=wp.full(N,dx*dx,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    return SimpleNamespace(b=b,owner=owner,loads=loads,volumes=volumes,out=out,q=q,vertices=vertices,h=float(np.array(radius,dtype=precision)),volume=dx*dx,slots=slots,search=search,source=source,x=x,supports=h)


def action(f):return f.b.launch(loads=f.loads,volumes=f.volumes,coefficient_loads=f.out)


def probe(f,element,component,directory):
    """Inject writes into the exact qualified joint body; preserve its math."""
    source=inspect.getsource(differential.combined_kernels).replace('@lru_cache(None)\n','',1)
    source=source.replace('def combined_kernels(', 'def probe_kernels(',1)
    source=source.replace('folded=True,atomic=False):','folded=True,atomic=False,element=0,component=0):',1)
    old='pairs:wp.array2d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):'
    assert source.count(old)==1
    source=source.replace(old,old[:-2]+',probe:wp.array2d(dtype=real)):',1)
    # P0 translation is identity, so the shared helper's returned moments
    # are exactly the raw moments previously recorded before its extraction.
    anchor='                    prepare(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,origins,coefficients,loads,pairs,row,worker)'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'\n                    if e==wp.static(element):\n                        for j in range(wp.static(jets)):probe[row,j]=moments[worker,j]\n',1)
    anchor='                            if wp.static(atomic):wp.atomic_add(out,e,a,c,volumes[qi]*term)'
    source=source.replace(anchor,'''                            if e==wp.static(element) and a==0 and c==wp.static(component):probe[row,6]=volumes[qi]*term
'''+anchor,1)
    prefix='from types import SimpleNamespace\nimport warp as wp\nfrom warpSPHBoundaries.fluxbridge._device_differential import triangle_functions,translation_function,transpose_kernels,joint_interaction_function\nwp.set_module_options({"enable_backward":False,"fuse_fp":False})\n'
    path=directory/('probe_'+f.b.evaluator.precision+'.py');path.write_text(prefix+source)
    name='warpSPHBoundaries.fluxbridge._coo_accuracy_'+f.b.evaluator.precision
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    api=module.probe_kernels(f.b.evaluator.precision,2,6,True,0,True,True,element,component)
    values=wp.full((f.b.count,7),wp.nan,dtype=f.b.evaluator.api.real,device=f.b.evaluator.device)
    old_api=f.b.combined_api;original=wp.launch
    def launch(kernel,dim,*args,**kwargs):
        if kernel is api.combined:kwargs['inputs']=[*kwargs['inputs'],values]
        return original(kernel,dim,*args,**kwargs)
    try:
        f.b.combined_api=api;wp.launch=launch;action(f)
    finally:wp.launch=original;f.b.combined_api=old_api
    f.b.check()
    live=int(f.b.neighbors.live_count.numpy()[0]);e=f.b.pe.numpy()[:live];qi=f.b.pq.numpy()[:live]
    mask=e==element
    return qi[mask],values.numpy()[:live][mask],dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def run(args):
    if args.grouped_block:return run_grouped(args)
    directory=args.output.parent;directory.mkdir(parents=True,exist_ok=True)
    report=dict(source=provenance(),scope=__doc__,device=args.device,side=args.side)
    f=fixture(args.side,'float32',args.device)
    snapshots=[]
    for _ in range(10):action(f);f.b.check();snapshots.append(f.out.numpy().copy())
    snapshots=np.array(snapshots);variation=np.ptp(snapshots,axis=0)/(1+abs(snapshots.mean(axis=0)))
    element,alpha,component=np.unravel_index(variation.argmax(),variation.shape)
    if args.element is not None:element=args.element
    if args.component is not None:component=args.component
    report['selected']=dict(element=int(element),component=int(component),coefficient=0,variation=float(variation[element,0,component]),snapshots=snapshots[:,element,0,component].tolist())
    print('Selected',report['selected'],flush=True)
    qi,observed,probe_source=probe(f,int(element),int(component),directory)
    order=np.argsort(qi);qi=qi[order];observed=observed[order]
    f64=fixture(args.side,'float64',args.device,rounded_inputs=True)
    qi64,observed64,probe64_source=probe(f64,int(element),int(component),directory)
    order=np.argsort(qi64);assert np.array_equal(qi,qi64[order]);observed64=observed64[order]
    live=int(f.b.neighbors.live_count.numpy()[0]);pair_rows=np.flatnonzero(f.b.pe.numpy()[:live]==element)
    pair_order=np.argsort(f.b.pq.numpy()[:live][pair_rows]);pair_rows=pair_rows[pair_order]
    np.savez(directory/'contributions.npz',pair_rows=pair_rows,live=live,query=qi,fp32=observed,fp64=observed64,positions=f.q[qi],vertices=f.vertices[element],support=f.h,volume=f.volume,component=component)
    ell=np.array([.13,.26,0 if component==0 else .26,.26,.26,.26],dtype='float32').astype(float)
    oracle=[];coarse=[]
    for i in qi:
        oracle.append(constant_jets(f.vertices[element],f.q[i],f.h,128))
        coarse.append(constant_jets(f.vertices[element],f.q[i],f.h,64))
    oracle=np.array(oracle);coarse=np.array(coarse)
    reference=np.array([f.volume*math.fsum(j*ell) for j in oracle])
    coarse_sum=math.fsum(f.volume*math.fsum(j*ell) for j in coarse)
    exact=math.fsum(reference);sum32=math.fsum(observed[:,6]);sum64=math.fsum(observed64[:,6])
    atomic=snapshots[:,element,0,component].astype(float)
    report.update(probe_sources=[probe_source,probe64_source],contributing_entries=len(qi),support=f.h,volume=f.volume,
        oracle=dict(sum=exact,refinement=abs(exact-coarse_sum)/(1+abs(exact))),
        diagnosis=dict(fp32_contributions_fsum=sum32,fp64_contributions_fsum=sum64,
            fp32_contribution_error=(sum32-exact)/(1+abs(exact)),fp64_contribution_error=(sum64-exact)/(1+abs(exact)),
            atomic_error=((atomic-exact)/(1+abs(exact))).tolist(),atomic_accumulation_error=((atomic-sum32)/(1+abs(exact))).tolist(),
            absolute_contribution_sum=math.fsum(abs(observed[:,6])),worst_contribution=int(np.argmax(abs(observed[:,6]-reference)))),
        per_jet=dict(max_abs_error=np.max(abs(observed[:,:6].astype(float)-oracle),axis=0).tolist(),
            signed_coefficient_error=[f.volume*ell[j]*math.fsum(observed[:,j].astype(float)-oracle[:,j]) for j in range(6)]))
    np.savez(directory/'oracle.npz',jets=oracle,coarse_jets=coarse,contributions=reference)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('selected','contributing_entries','oracle','diagnosis','per_jet')},indent=2),flush=True)


def run_grouped(args):
    """Actual grouped joint action against the same independent coefficient."""
    directory=args.output.parent;directory.mkdir(parents=True,exist_ok=True)
    element=5 if args.element is None else args.element
    component=0 if args.component is None else args.component
    report=dict(source=provenance(),device=args.device,side=args.side,block=args.grouped_block,
                element=element,component=component,scope='Constant-field grouped joint action; one independently integrated coefficient',rows=[])
    for precision in ('float32','float64'):
        f=fixture(args.side,precision,args.device,rounded_inputs=precision=='float64')
        action(f);forward={k:v.numpy() for k,v in f.b.results.items()}
        f.b.combined_api=differential.grouped_kernels(precision,2,6,True,args.grouped_block)
        snapshots=[]
        for _ in range(10):action(f);f.b.check();snapshots.append(float(f.out.numpy()[element,0,component]))
        live=int(f.b.neighbors.live_count.numpy()[0]);mask=f.b.pe.numpy()[:live]==element;qi=f.b.pq.numpy()[:live][mask]
        ell=np.array([.13,.26,0 if component==0 else .26,.26,.26,.26],dtype='float32').astype(float)
        exact=math.fsum(f.volume*math.fsum(constant_jets(f.vertices[element],f.q[i],f.h,128)*ell) for i in qi)
        coarse=math.fsum(f.volume*math.fsum(constant_jets(f.vertices[element],f.q[i],f.h,64)*ell) for i in qi)
        result=dict(precision=precision,contributing_entries=len(qi),oracle=exact,oracle_refinement=abs(exact-coarse)/(1+abs(exact)),
            snapshots=snapshots,max_error=max(abs(x-exact)/(1+abs(exact)) for x in snapshots),
            repeat_variation=(max(snapshots)-min(snapshots))/(1+abs(exact)),
            forward_bit_identical=all(np.array_equal(v.numpy(),forward[k]) for k,v in f.b.results.items()))
        budget=1e-5 if precision=='float32' else 1e-10
        assert result['max_error']<=budget and result['oracle_refinement']<=budget and result['forward_bit_identical']
        report['rows'].append(result);args.output.write_text(json.dumps(report,indent=2)+'\n');print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',required=True)
    p.add_argument('--element',type=int);p.add_argument('--component',type=int,choices=[0,1])
    p.add_argument('--grouped-block',type=int,choices=[32,128,256])
    p.add_argument('--side',type=int,default=1024);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
