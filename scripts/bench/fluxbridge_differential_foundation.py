"""Independent polar oracle and typed differential/response performance receipts.

NumPy is confined to fixtures and validation. --mode separate is an explicitly
measured six-action control, with device assembly and shared CSR, not a runtime
fallback. It can execute against the pinned pre-change source via PYTHONPATH.
"""
import argparse
import gc
import hashlib
import json
from math import comb
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,PolynomialField,FieldEvaluator,monomials,local_response,ResistanceMaterial
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_particle_hash import typed_core_grid

JETS=((),(0,),(1,),(0,0),(0,1),(1,1))


def polar_moments(degree,q=(.25,.25),order=128):
    """Ray clipping + analytic radial polynomial integration; angular oracle only.

    For this triangle/support the hypotenuse is outside the support circle.
    Splits include circle/axis crossings and the axis-exit switch. Independent
    of production Green primitives, profile schedules and field translation.
    """
    qx,qy=q
    cuts=sorted(set([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi,
        np.arccos(-qx),2*np.pi-np.arccos(-qx),np.pi+np.arcsin(qy),
        2*np.pi-np.arcsin(qy),np.pi+np.arctan2(qy,qx)]))
    t,w=np.polynomial.legendre.leggauss(order)
    theta=np.concatenate([(t+1)*(b-a)/2+a for a,b in zip(cuts,cuts[1:])])
    weights=np.concatenate([w*(b-a)/2 for a,b in zip(cuts,cuts[1:])])
    ux,uy=np.cos(theta),np.sin(theta)
    R=np.minimum(1,np.minimum(np.where(ux<0,-qx/ux,np.inf),np.where(uy<0,-qy/uy,np.inf)))
    coefficients=np.array([1,0,-10,20,-15,4])*7/np.pi
    result=np.zeros((6,len(monomials(2,degree))))
    for a,(ax,ay) in enumerate(monomials(2,degree)):
        b=ax+ay;angular=weights*ux**ax*uy**ay
        for n,c in enumerate(coefficients):
            if c==0:continue
            result[0,a]+=np.sum(angular*c*R**(b+n+2)/(b+n+2))
            if n:
                radial=angular*n*c*R**(b+n+1)/(b+n+1)
                result[1,a]-=radial@ux;result[2,a]-=radial@uy
                radial=angular*n*c*R**(b+n)/(b+n)
                result[3,a]+=radial@(1+(n-2)*ux*ux)
                result[4,a]+=radial@((n-2)*ux*uy)
                result[5,a]+=radial@(1+(n-2)*uy*uy)
    return result


def field_reference(coefficients,degree,order=128,origin=(0.,0.)):
    alphas=monomials(2,degree);moments=polar_moments(degree,order=order);weights=np.zeros_like(moments)
    for a,(ax,ay) in enumerate(alphas):
        for bx in range(ax+1):
            for by in range(ay+1):weights[:,a]+=comb(ax,bx)*comb(ay,by)*(.25-origin[0])**(ax-bx)*(.25-origin[1])**(ay-by)*moments[:,alphas.index((bx,by))]
    j=weights@coefficients
    return dict(interpolation=j[0],gradient=j[1:3].T,hessian=np.stack((j[3],j[4],j[4],j[5]),-1).reshape(2,2,2),
                laplacian=j[3]+j[5],divergence=np.array(j[1,0]+j[2,1]),curl=np.array(j[1,1]-j[2,0]))


def assembly_kernel(precision):
    real=getattr(wp,precision)
    @wp.kernel(module='unique',enable_backward=False)
    def assemble(v:wp.array2d(dtype=real),dx:wp.array2d(dtype=real),dy:wp.array2d(dtype=real),
                 xx:wp.array2d(dtype=real),xy:wp.array2d(dtype=real),yy:wp.array2d(dtype=real),
                 g:wp.array3d(dtype=real),H:wp.array4d(dtype=real),lap:wp.array2d(dtype=real),div:wp.array(dtype=real),curl:wp.array(dtype=real)):
        i=wp.tid()
        for c in range(2):
            g[i,c,0]=dx[i,c];g[i,c,1]=dy[i,c]
            H[i,c,0,0]=xx[i,c];H[i,c,0,1]=xy[i,c];H[i,c,1,0]=xy[i,c];H[i,c,1,1]=yy[i,c]
            lap[i,c]=xx[i,c]+yy[i,c]
        div[i]=dx[i,0]+dy[i,1];curl[i]=dx[i,1]-dy[i,0]
    return assemble


def milliseconds(call,device):
    wp.synchronize_device(device);start=perf_counter();out=call();wp.synchronize_device(device)
    return out,(perf_counter()-start)*1000


def measure(action,update,producer,device,repeats,interactions):
    def query_action():update();action()
    def complete():producer();query_action()
    for _ in range(3):complete()
    row=dict(action=timed(action,device,repeats),search=timed(update,device,repeats),producer=timed(producer,device,repeats),
             query_action=timed(query_action,device,repeats),complete=timed(complete,device,repeats),
             action_audit=audit(action,device),complete_audit=audit(complete,device),action_stages=kernel_stages(action,device,3))
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:complete()
        row['captured_complete']=timed(lambda:wp.capture_launch(capture.graph),device,repeats)
    for k in ('action','search','producer','query_action','complete','captured_complete'):
        if k in row:
            t=row[k];ms=median(t['device_event_ms']) if device.is_cuda else t['median_ms']
            t['million_interactions_s']=interactions/(ms*1000)
    return row


def run(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
    from warpSPHBoundaries.fluxbridge import fields
    runtime_root=Path(fields.__file__).resolve().parents[2]
    hashes={str(p.relative_to(runtime_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(runtime_root.rglob('*.py'))}
    report=dict(source=provenance(),loaded_runtime_root=str(runtime_root),loaded_python_files=hashes,
        loaded_python_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
        mode=args.mode,device=str(device),device_name=device.name,precision=args.precision,warp=wp.__version__,rows=[],
        scope='Nonperiodic fixed typed triangles, C2 vector field union jets or explicit six-action device control; local-response counts queries/s separately. Independent polar angular quadrature is validation only. GPU shared, no peak claim.')
    e=args.elements;corners=np.column_stack((np.arange(e)%64,np.arange(e)//64))*4
    vertices=(corners[:,None,:]+[[[0.,0.],[2.,0.],[0.,2.]]]).astype(args.precision)
    g,geometry_ms=milliseconds(lambda:Geometry(wp.array(vertices,dtype=real,device=device),2),device)
    for n in args.counts:
        active=np.arange(n)%8!=0;index=np.arange(n)%e;I=int(active.sum())
        q=(corners[index]+np.where(active[:,None],[.25,.25],[2.875,2.875])).astype(args.precision);h=np.ones(n,dtype=args.precision)
        (grid,width,bound,producer,slots),producer_ms=milliseconds(lambda:typed_core_grid(q,h,device,args.precision),device)
        search,search_ms=milliseconds(lambda:DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,cell_capacity=e*36,device=device),device)
        x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);hw=wp.array(h,dtype=real,device=device)
        for degree in args.degrees:
            alphas=monomials(2,degree);coeff=np.zeros((len(alphas),2),dtype=args.precision)
            coeff[0]=[1.,2.];coeff[alphas.index((degree,0))]+=[.3,-.2]
            field,field_ms=milliseconds(lambda:PolynomialField(g,wp.array(np.broadcast_to(coeff,(e,)+coeff.shape).copy(),dtype=real,device=device),degree=degree),device)
            opts=dict(precision=args.precision,device=device,search=search)
            owners,compile_ms=milliseconds(lambda:([FieldEvaluator(field,differential=True,hessian=True,**opts)] if args.mode=='union' else [FieldEvaluator(field,derivative=ds,**opts) for ds in JETS]),device)
            def prepare():
                first=owners[0].prepare_device(x,hw,pair_capacity=n)
                return [first]+[fields.FieldBatch(o,first.neighbors) for o in owners[1:]]
            batches,batch_ms=milliseconds(prepare,device);b=batches[0]
            if args.mode=='union':
                outputs=b.results;action=b.launch;extra=[]
            else:
                extra=[wp.empty(shape,dtype=real,device=device) for shape in [(n,2,2),(n,2,2,2),(n,2),(n,),(n,)]]
                outputs=dict(zip(('gradient','hessian','laplacian','divergence','curl'),extra));outputs['interpolation']=b.values
                assembly=assembly_kernel(args.precision)
                def action():
                    for batch in batches:batch.launch()
                    wp.launch(assembly,n,inputs=[*[batch.values for batch in batches],*extra],device=device)
            def update():b.update_device(x,hw)
            timings=measure(action,update,producer,device,args.repeats,I)
            b.check();assert b.neighbors.check()==I
            offsets=g.origins.numpy()[:,:2]-corners
            unique,which=np.unique(offsets,axis=0,return_inverse=True)
            refs=[field_reference(coeff,degree,origin=origin) for origin in unique]
            coarse=[field_reference(coeff,degree,64,origin=origin) for origin in unique]
            expected={k:np.asarray([ref[k] for ref in refs])[which[index]] for k in refs[0]}
            errors={k:float(np.max(abs(out.numpy()-active.reshape((n,)+(1,)*(expected[k].ndim-1))*expected[k])/(1+abs(expected[k])))) for k,out in outputs.items()}
            refinement=max(float(np.max(abs(ref[k]-low[k])/(1+abs(ref[k])))) for ref,low in zip(refs,coarse) for k in ref)
            budget=1e-5 if real==wp.float32 else 1e-10
            # Count shared CSR once; other batches borrow it. Do not hide outputs
            # or unused buffers retained by the explicit old six-action control.
            csr=b.neighbors.array_bytes
            storage=sum(batch.bytes for batch in batches)-(len(batches)-1)*csr+sum(a.capacity for a in extra)
            row=dict(operator=f'vector-P{degree}-jets',queries=n,elements=e,interactions=I,
                accuracy=dict(errors=errors,oracle_refinement=refinement,budget=budget,passed=max(errors.values())<=budget and refinement<budget/10),
                preparation_ms=dict(geometry=geometry_ms,producer=producer_ms,search=search_ms,field=field_ms,compile=compile_ms,batch=batch_ms),
                storage=dict(batch=storage,primitive_work=sum(getattr(batch,'work_storage',batch.work).capacity for batch in batches),moments=sum(getattr(batch,'moments_storage',batch.moments).capacity for batch in batches),
                    weights=sum(batch.field_weights.capacity for batch in batches),pair_outputs=sum(batch.pairs.capacity for batch in batches),
                    geometry=g.array_bytes,search=search.array_bytes,producer=slots.array_bytes,static=sum(o.static_bytes for o in owners)),**timings)
            report['rows'].append(row);save(args,report,row)
            del outputs,action,update,b,batches,owners,field;gc.collect()
        if args.response:
            # Actual P0 material integral -> strided D,b views -> local response.
            D=np.array([[[2.,.25],[.25,1.]]],dtype=args.precision);s=np.array([[.1,-.2]],dtype=args.precision)
            material=ResistanceMaterial(g,wp.array(np.broadcast_to(D,(e,)+D.shape).copy(),dtype=real,device=device),wp.array(np.broadcast_to(s,(e,)+s.shape).copy(),dtype=real,device=device),resistance_degree=0,velocity_degree=0)
            owner=material.compile(precision=args.precision,device=device,search=search);b=owner.prepare_device(x,hw,pair_capacity=n)
            stride=b.batch.values.strides[0];item=wp.types.type_size_in_bytes(real)
            Dw=wp.array(ptr=b.batch.values.ptr,shape=(n,2,2),strides=(stride,2*item,item),dtype=real,device=device,copy=False)
            bw=wp.array(ptr=b.batch.values.ptr+4*item,shape=(n,2),strides=(stride,item),dtype=real,device=device,copy=False)
            u=wp.array(np.broadcast_to(np.array([.3,-.2],dtype=args.precision),(n,2)).copy(),dtype=real,device=device)
            dt=wp.array([.1],dtype=real,device=device);out=(wp.empty((n,2),dtype=real,device=device),wp.empty((n,2,2),dtype=real,device=device));status=wp.empty(1,dtype=int,device=device)
            def response():return local_response(Dw,u,bw,dt,precision=args.precision,device=device,out=out,status=status)
            def action():b.batch.launch();response()
            row=measure(action,lambda:b.update_device(x,hw),producer,device,args.repeats,I)
            integral=polar_moments(0)[0,0];A=np.eye(2)+float(dt.numpy()[0])*integral*D[0]
            B=np.linalg.inv(A);y=B@(np.array([.3,-.2],dtype=args.precision)+float(dt.numpy()[0])*integral*(D[0]@s[0]))
            targets=(np.where(active[:,None],y,u.numpy()),np.where(active[:,None,None],B,np.eye(2)))
            errors={k:float(np.max(abs(a.numpy()-target)/(1+abs(target)))) for k,a,target in zip(('velocity','mobility'),out,targets)}
            budget=1e-5 if real==wp.float32 else 1e-10
            single=timed(response,device,args.repeats);ms=median(single['device_event_ms']) if device.is_cuda else single['median_ms'];single['million_queries_s']=n/(ms*1000)
            row.update(operator='point-P0-integrals-response',queries=n,elements=e,interactions=I,response=single,response_audit=audit(response,device),
                accuracy=dict(errors=errors,budget=budget,passed=max(errors.values())<=budget),storage=dict(batch=b.bytes,response=sum(a.capacity for a in (*out,status,dt))))
            assert status.numpy()[0]==0;report['rows'].append(row);save(args,report,row)
            # Also measure the actual full point action, including force,
            # reactions, power and device dissipation, followed by local response.
            mass=wp.full(n,.7,dtype=real,device=device)
            def physical_action():b.apply_device(u,mass);response()
            full=measure(physical_action,lambda:b.update_device(x,hw),producer,device,args.repeats,I)
            plain=timed(lambda:b.apply_device(u,mass),device,args.repeats)
            plain_ms=median(plain['device_event_ms']) if device.is_cuda else plain['median_ms']
            plain['million_interactions_s']=I/(plain_ms*1000)
            full['plain_material_action']=plain
            b.check();assert status.numpy()[0]==0
            velocity=np.array([.3,-.2],dtype=args.precision).astype(float);skeleton=s[0].astype(float)
            rate=integral*D[0].astype(float)@(velocity-skeleton);M=float(np.array(.7,dtype=args.precision))
            force=-M*rate;power=M*np.dot(velocity-skeleton,rate)
            count=np.bincount(index[active],minlength=e)
            F=b.force.numpy();R=b.reaction.numpy();P=b.power.numpy();E=float(b.dissipation.numpy()[0])
            expected_force=active[:,None]*force;expected_reaction=count[:,None,None]*(-force)[None,None,:]
            expected_power=active*power;expected_total=I*power
            errors={k:float(np.max(abs(a.numpy()-target)/(1+abs(target)))) for k,a,target in zip(('velocity','mobility'),out,targets)}
            errors.update(force=float(np.max(abs(F-expected_force)/(1+abs(expected_force)))),
                reaction=float(np.max(abs(R-expected_reaction)/(1+abs(expected_reaction)))),
                power=float(np.max(abs(P-expected_power)/(1+abs(expected_power)))),
                dissipation=abs(E-expected_total)/(1+abs(expected_total)),
                force_balance=float(np.max(abs(F.astype(float).sum(0)+R.astype(float).sum((0,1)))))/(1+I*float(np.sum(abs(force)))),
                work=abs(np.sum(F.astype(float)*velocity)+np.sum(R.astype(float)*skeleton)+E)/(1+abs(expected_total)))
            full.update(operator='point-P0-full-action-response',queries=n,elements=e,interactions=I,
                accuracy=dict(errors={k:float(v) for k,v in errors.items()},budget=budget,passed=bool(max(errors.values())<=budget)),storage=row['storage'].copy())
            report['rows'].append(full);save(args,report,full)
            del b,owner,material,action,response;gc.collect()
        del search,slots,grid;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


def save(args,report,row):
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:row[k] for k in ('operator','queries','interactions','accuracy','action','complete','storage')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--mode',choices=['union','separate'],default='union');p.add_argument('--response',action='store_true')
    p.add_argument('--elements',type=int,default=4096);p.add_argument('--counts',nargs='+',type=int,required=True)
    p.add_argument('--degrees',nargs='*',type=int,default=[1,3,9]);p.add_argument('--repeats',type=int,default=7);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
