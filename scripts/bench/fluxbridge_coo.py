"""Few-wall COO assembly diagnostic, using the canonical typed execution path.

Four rectangular solid walls (eight triangles) surround a square lattice of
particles. Support is 2.6 particle spacings: most particles have no boundary
adjacency. Rates count actual broadphase query-triangle entries, including
entries with zero exact integral. This is not a saturated GPU throughput test.
Numerical host operations and readback below belong only to this benchmark.
"""
import argparse
from functools import lru_cache
from math import comb
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, PolynomialField, FieldEvaluator, monomials
from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels,grouped_kernels
from fluxbridge_primal import provenance, timed, audit


@lru_cache(None)
def angular_rule(order):
    """Independent validation rule in extended precision, including its roots."""
    assert order%2==0
    real=np.longdouble;pi=np.arccos(real(-1))
    x=np.cos(pi*(np.arange(1,order//2+1,dtype=real)-real(.25))/(real(order)+real(.5)))
    for _ in range(16):
        p0=np.ones_like(x);p1=x.copy()
        for n in range(2,order+1):p0,p1=p1,((2*n-1)*x*p1-(n-1)*p0)/n
        derivative=order*(x*p1-p0)/(x*x-1);step=p1/derivative;x-=step
        if np.max(abs(step))<=4*np.finfo(real).eps:break
    p0=np.ones_like(x);p1=x.copy()
    for n in range(2,order+1):p0,p1=p1,((2*n-1)*x*p1-(n-1)*p0)/n
    derivative=order*(x*p1-p0)/(x*x-1);w=2/((1-x*x)*derivative*derivative)
    return np.concatenate((-x,x[::-1])),np.concatenate((w,w[::-1]))


def polynomial_weights(vertices, query, support, origin, degree, order):
    """Independent ray clipping/angular quadrature; validation only.

    Integrate physical monomials against all six W2 kernel jets. Radial powers
    are integrated algebraically; angular intervals split at vertices, edge
    parallels and edge/circle intersections. No production primitives are used.
    """
    # Extended arithmetic belongs exclusively to this independent oracle. It
    # keeps angular refinement meaningful for small physical support lengths;
    # the separately constructed production action retains its selected type.
    oracle_type=np.longdouble;pi=np.arccos(oracle_type(-1))
    p=(np.asarray(vertices,dtype=oracle_type)-np.asarray(query,dtype=oracle_type))/oracle_type(support)
    cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
    if cross(p[1]-p[0],p[2]-p[0])<0:p=p[::-1]
    edges=np.roll(p,-1,axis=0)-p;offsets=-cross(edges,p)
    cuts=[oracle_type(0),2*pi,*np.mod(np.arctan2(p[:,1],p[:,0]),2*pi)]
    for edge,offset in zip(edges,offsets):
        phi=np.arctan2(edge[0],-edge[1]);cuts.extend(np.mod([phi-pi/2,phi+pi/2],2*pi))
        c=-offset/np.linalg.norm(edge)
        if abs(c)<1:cuts.extend(np.mod([phi-np.arccos(c),phi+np.arccos(c)],2*pi))
    cuts=np.array(sorted(set(cuts)));t,w=angular_rule(order)
    theta=((t.astype(oracle_type)[:,None]+1)*np.diff(cuts)[None,:]/2+cuts[:-1]).ravel()
    weight=(w.astype(oracle_type)[:,None]*np.diff(cuts)[None,:]/2).ravel();ux,uy=np.cos(theta),np.sin(theta)
    lo=np.zeros_like(theta);hi=np.ones_like(theta)
    for edge,offset in zip(edges,offsets):
        slope=edge[0]*uy-edge[1]*ux;bound=-offset/slope
        lo=np.maximum(lo,np.where(slope>0,bound,0));hi=np.minimum(hi,np.where(slope<0,bound,1))
    valid=(hi>lo)&(hi>0)&(lo<1)
    lo=np.where(valid,np.clip(lo,0,1),0);hi=np.where(valid,np.clip(hi,0,1),0)
    alphas=monomials(2,degree);raw=np.zeros((6,len(alphas)),dtype=oracle_type);cache={}
    def radial(a,b):
        # Positive finite beta contraction on the actual ray interval. Expanded
        # powers of r cancel at the support edge, corrupting an oracle too.
        key=(a,b)
        if key not in cache:
            width=hi-lo;value=np.zeros_like(width)
            for i in range(a+1):
                for j in range(b+1):
                    value+=oracle_type(comb(a,i)*comb(b,j))/oracle_type((i+j+1)*comb(i+j,i))*lo**(a-i)*(1-hi)**(b-j)*width**(i+j+1)
            cache[key]=value
        return cache[key]
    for a,(ax,ay) in enumerate(alphas):
        angular=weight*ux**ax*uy**ay;power=ax+ay
        raw[0,a]=angular@(radial(power+1,4)+4*radial(power+2,4))
        gradient=20*angular*radial(power+2,3)
        raw[1,a]=gradient@ux;raw[2,a]=gradient@uy
        isotropic=-20*angular*radial(power+1,3);directional=60*angular*radial(power+2,2)
        raw[3,a]=np.sum(isotropic)+directional@(ux*ux);raw[4,a]=directional@(ux*uy);raw[5,a]=np.sum(isotropic)+directional@(uy*uy)
    raw*=7/pi
    result=np.zeros_like(raw);delta=np.asarray(query,dtype=oracle_type)-origin
    for a,(ax,ay) in enumerate(alphas):
        for bx in range(ax+1):
            for by in range(ay+1):
                result[:,a]+=comb(ax,bx)*comb(ay,by)*delta[0]**(ax-bx)*delta[1]**(ay-by)*support**(bx+by)*raw[:,alphas.index((bx,by))]
    return result/np.array([1,support,support,support**2,support**2,support**2])[:,None]


def independent_forward(batch,vertices,q,support,coefficients,origins,degree):
    """Sample each wall and empty rows, using exact selected input values."""
    live=int(batch.neighbors.live_count.numpy()[0]);pe=batch.pe.numpy()[:live];pq=batch.pq.numpy()[:live]
    selected={0,len(q)//2,len(q)-1}
    for e in range(len(vertices)):
        rows=pq[pe==e]
        if len(rows):selected.update(int(rows[i]) for i in (0,len(rows)//2,len(rows)-1))
    observed={k:v.numpy() for k,v in batch.results.items()};error=0.;refinement=0.;witness=None
    for qi in sorted(selected):
        fine=np.zeros((6,2),dtype=np.longdouble);coarse=np.zeros_like(fine)
        for e in np.unique(pe[pq==qi]):
            for order,target in ((64,coarse),(128,fine)):
                target+=polynomial_weights(vertices[e],q[qi],support,origins[e],degree,order)@coefficients[e].astype(float)
        def outputs(j):
            return dict(interpolation=j[0],gradient=j[1:3].T,
                hessian=np.stack((j[3],j[4],j[4],j[5]),-1).reshape(2,2,2),
                laplacian=j[3]+j[5],divergence=j[1,0]+j[2,1],curl=j[1,1]-j[2,0])
        for key,truth in outputs(fine).items():
            scaled=abs(observed[key][qi]-truth)/(1+abs(truth));local=float(np.max(scaled))
            if local>error:
                error=local;witness=dict(query_index=qi,query=q[qi].tolist(),output=key,
                    actual=np.asarray(observed[key][qi]).tolist(),reference=np.asarray(truth,dtype=float).tolist(),
                    contributing_elements=np.unique(pe[pq==qi]).tolist())
            refinement=max(refinement,float(np.max(abs(outputs(coarse)[key]-truth)/(1+abs(truth)))))
    return dict(sampled_queries=sorted(selected),independent_scaled_error=error,oracle_refinement=refinement,worst=witness)


def run(args):
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    device=wp.get_device(args.device);real=getattr(wp,args.precision)
    vec=wp.vec3 if args.precision=='float32' else wp.vec3d
    report=dict(source=provenance(),scope=__doc__,device=str(device),device_name=device.name,
                precision=args.precision,warp=wp.__version__,rows=[])
    for side in args.sides:
        dx=1/side;radius=2.6*dx;N=side*side
        axis=(np.arange(side)+.5)*dx
        q=np.stack(np.meshgrid(axis,axis),axis=-1).reshape(N,2).astype(args.precision)
        # Finite physical wall thickness; not an extreme aspect-ratio test.
        rectangles=[(-.125,0.,0.,1.),(1.,1.125,0.,1.),(0.,1.,-.125,0.),(0.,1.,1.,1.125)]
        vertices=[]
        for x0,x1,y0,y1 in rectangles:
            vertices.extend([[[x0,y0],[x1,y0],[x0,y1]],[[x1,y0],[x1,y1],[x0,y1]]])
        source=wp.array(q,dtype=real,device=device)
        x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
        h=wp.full(N,radius,dtype=real,device=device)
        domain=SimpleNamespace(dim=2,min=wp.full(2,-.25,dtype=real,device=device),
            max=wp.full(2,1.25,dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
        slots=makeHashMapSlots(N,domain,wp.full(1,radius,dtype=real,device=device),device=device)
        grid=slots.update_device(source,h)
        geo=Geometry(wp.array(np.array(vertices,dtype=args.precision),dtype=real,device=device),2)
        # Each support-expanded wall covers about .125/radius cells across.
        search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                            cell_capacity=8*(int(1.5/radius)+4)*(int(.25/radius)+4),device=device)
        for degree in args.degrees:
            coeff=np.random.default_rng(744).normal(size=(8,len(monomials(2,degree)),2)).astype(args.precision)*.1
            cw=wp.array(coeff,dtype=real,device=device)
            owner=FieldEvaluator(PolynomialField(geo,cw,degree=degree),differential=True,hessian=True,
                                 precision=args.precision,device=device,search=search)
            b=owner.prepare_device(x,h,pair_capacity=32*side,transpose=True)
            loads={k:wp.full(v.shape,.13,dtype=v.dtype,device=device) for k,v in b.results.items()}
            vol=wp.full(N,dx*dx,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
            I=int(b.neighbors.live_count.numpy()[0]);budget=1e-5 if args.precision=='float32' else 1e-10
            row=dict(particles=N,elements=8,degree=degree,support=radius,particle_spacing=dx,
                     interactions=I,budget=budget,batch_bytes=b.bytes,
                     workspace_bytes=b.work_storage.capacity+b.moments_storage.capacity,variants={})
            def action():return b.launch(loads=loads,volumes=vol,coefficient_loads=out)
            def complete():
                owner.update_coefficients_device(cw);slots.update_device(source,h);b.update_device(x,h);action()
            control=None
            variants=([None] if args.production_only else ([True] if args.skip_serial else [False,True])+(['grouped'] if args.grouped_block else []))
            for atomic in variants:
                if atomic is None:pass  # Keep the canonical constructor's selection.
                elif atomic=='grouped':
                    b.combined_api=grouped_kernels(args.precision,2,6,True,args.grouped_block,degree)
                else:b.combined_api=combined_kernels(args.precision,2,6,True,degree,True,atomic=atomic)
                complete();b.check()
                observed=out.numpy().copy()
                if control is None:
                    control=observed.copy();forward={k:v.numpy().copy() for k,v in b.results.items()}
                coefficient_error=float(np.max(abs(observed-control)/(1+abs(control))))
                forward_error=max(float(np.max(abs(v.numpy()-forward[k])/(1+abs(forward[k])))) for k,v in b.results.items())
                lhs=sum(np.sum(v.numpy().astype(float)*loads[k].numpy()) for k,v in b.results.items())*float(vol.numpy()[0])
                rhs=float(np.sum(out.numpy().astype(float)*owner.coefficients.numpy()))
                work_error=abs(lhs-rhs)/(1+abs(lhs))
                variant=dict(reference_mode='coo' if args.skip_serial else 'serial',coefficient_error_vs_reference=coefficient_error,forward_error_vs_reference=forward_error,
                             work_error=work_error,independent_absolute_accuracy='not qualified by this comparison',
                             coefficient_loads=observed.tolist(),
                             action={} if args.accuracy_only else timed(action,device,args.repeats if atomic is not False else 1),complete={} if args.accuracy_only else timed(complete,device,args.repeats if atomic is not False else 1),
                             action_audit=audit(action,device),complete_audit=audit(complete,device))
                for scope in (() if args.accuracy_only else ('action','complete')):
                    variant[scope]['M_interactions_s']=I/(1000*variant[scope]['median_ms'])
                # Explicit repeat readback to expose floating-point atomic order.
                drift=0.
                for _ in range(3 if atomic is not False else 0):
                    action();drift=max(drift,float(np.max(abs(out.numpy()-observed)/(1+abs(observed)))))
                variant['repeat_variation']=drift
                if args.production_only:
                    variant.update(independent_forward(b,np.asarray(vertices,dtype=args.precision),q,float(np.asarray(radius,dtype=args.precision)),coeff,geo.origins.numpy()[:,:2].astype(float),degree))
                    variant['reference_mode']='production with independent sampled forward/work checks'
                    variant['independent_absolute_accuracy']='sampled forward jets; global transpose checked by work and separate frozen-basis tests'
                    variant['passed']=bool(max(variant['independent_scaled_error'],work_error)<=budget and variant['oracle_refinement']<=budget/10)
                    assert all(variant[a][k]==0 for a in ('action_audit','complete_audit') for k in ('allocations','allocator_calls','readbacks','synchronizations'))
                row['variants']['production' if atomic is None else 'grouped' if atomic=='grouped' else 'coo' if atomic else 'serial']=variant
                print(N,degree,'grouped' if atomic=='grouped' else 'coo' if atomic else 'serial',I,
                      {k:variant[k].get('M_interactions_s') for k in ('action','complete')},
                      'coefficient',coefficient_error,'work',work_error,'variation',drift,flush=True)
            report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
    if args.production_only and any(not r['variants']['production']['passed'] for r in report['rows']):raise SystemExit('Unaccepted wall accuracy cell')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--grouped-block',type=int,choices=[32,128,256])
    p.add_argument('--skip-serial',action='store_true',help='Use direct COO as matched control, omitting the known serial bottleneck')
    p.add_argument('--production-only',action='store_true',help='Measure the canonical default with independent sampled forward/work validation; no forced trial kernels')
    p.add_argument('--accuracy-only',action='store_true',help='Validate without performance sampling')
    p.add_argument('--sides',nargs='+',type=int,default=[256,512,1024])
    p.add_argument('--degrees',nargs='+',type=int,default=[0,9])
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
