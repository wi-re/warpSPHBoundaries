"""Typed material construction/update/search/action, with independent controls.

All NumPy below is fixture generation or independent validation, never runtime.
Reports every output and failure; action throughput excludes explicit readback.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
from math import fsum
from time import perf_counter
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,ResistanceMaterial,AffineResistanceMaterial
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_particle_hash import typed_core_grid


def lattice(p):return [(i,j,p-i-j) for i in range(p,-1,-1) for j in range(p-i,-1,-1)]


def reference(D,controls,p,q,u,L,order):
    from math import factorial
    def basis(bary,degree,kind):
        out=[]
        for b in lattice(degree):
            x=np.ones(len(bary))*(factorial(degree) if kind=='bernstein' else 1)
            for j,n in enumerate(b):
                for k in range(n):x*=((bary[:,j] if kind=='bernstein' else degree*bary[:,j]-k)/(k+1))
            out.append(x)
        return np.stack(out,axis=-1)
    nodes,w=np.polynomial.legendre.leggauss(order);a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    wa,wb=np.meshgrid(w/2,w/2,indexing='ij');bary=np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1).reshape(-1,3)
    x=bary@np.array([[0.,0.],[2.,0.],[0.,2.]]);r=x-q;radius=np.linalg.norm(r,axis=-1)
    weights=(4*wa*wb*(1-a)).ravel()*7/np.pi*np.maximum(1-radius,0)**4*(1+4*radius)
    rd=0 if len(D)==1 else 3;Dp=np.einsum('nb,bij->nij',basis(bary,rd,'bernstein'),D)
    N=basis(bary,p,'lagrange');us=N@controls;relative=u+r@L.T-us;f=np.einsum('nij,nj->ni',Dp,relative)
    return dict(force=-.7*np.einsum('n,ni->i',weights,f),reaction=.7*np.einsum('n,na,ni->ai',weights,N,f),
                power=np.array(.7*np.einsum('n,ni,ni->',weights,relative,f)),gradient_load=-.7*np.einsum('n,ni,nj->ij',weights,f,r))


def material_bytes(material):
    """Unique retained arrays, including plans and controls; geometry separate."""
    objects=set();arrays={}
    def visit(obj):
        if id(obj) in objects:return
        objects.add(id(obj))
        if isinstance(obj,wp.array):arrays[obj.ptr]=max(arrays.get(obj.ptr,0),obj.capacity)
        elif isinstance(obj,(tuple,list)):
            for x in obj:visit(x)
        elif hasattr(obj,'__dict__') and obj.__class__.__module__ in ('warpSPHBoundaries.fluxbridge._device_fields','warpSPHBoundaries.fluxbridge.field_plan'):
            for k,v in vars(obj).items():
                if k not in ('geometry','geo','origins','api','device'):visit(v)
    for name in ('field','test','resistance','skeleton','_update_fields'):visit(getattr(material,name))
    return sum(arrays.values())


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
    from warpSPHCore.radiusSearch.compactHash import _warp_slots
    core_root=Path(_warp_slots.__file__).resolve().parents[4]
    core_files={str(p.relative_to(core_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((core_root/'src').rglob('*.py'))}
    report=dict(source=provenance(),core_source_files=core_files,core_runtime_sha256=hashlib.sha256(json.dumps(core_files,sort_keys=True).encode()).hexdigest(),
        device=str(device),device_name=device.name,precision=args.precision,warp=wp.__version__,rows=[],
        scope='Nonperiodic fixed typed triangles; point/affine force, element reactions, per-query power and gradient load. Device dissipation and physical-input guards are reported explicitly when implemented. Local response/reconstruction transpose/full F4 remain open. No native or AD.')
    e=args.elements;corners=np.column_stack((np.arange(e)%64,np.arange(e)//64))*4.
    vertices=(corners[:,None,:]+np.array([[[0.,0.],[2.,0.],[0.,2.]]])).astype(args.precision)
    g=Geometry(wp.array(vertices,dtype=real,device=device),2)
    for n in args.counts:
        index=np.arange(n)%e;active=np.arange(n)%8!=0
        q=(corners[index]+np.where(active[:,None],[.25,.25],[2.875,2.875])).astype(args.precision);h=np.ones(n,dtype=args.precision)
        grid,width,bound,producer,slots=typed_core_grid(q,h,device,args.precision)
        search=DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,cell_capacity=e*36,device=device)
        qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);hw=wp.array(h,dtype=real,device=device)
        velocity=np.array([.3,-.2],dtype=args.precision);gradient=np.array([[.1,.2],[-.1,.3]],dtype=args.precision)
        uw=wp.array(np.broadcast_to(velocity,(n,2)).copy(),dtype=real,device=device);mw=wp.full(n,.7,dtype=real,device=device)
        lw=wp.array(np.broadcast_to(gradient,(n,2,2)).copy(),dtype=real,device=device)
        for p,affine in [(0,False),(1,False),(1,True),(3,False),(3,True)]:
            if args.degrees and p not in args.degrees:continue
            rd=3 if p==3 else 0;rng=np.random.default_rng(22)
            A=rng.normal(size=(len(lattice(rd)),2,2))*.2;D=(A@A.swapaxes(-1,-2)+np.eye(2)*.5).astype(args.precision)
            us=(rng.normal(size=(len(lattice(p)),2))*.2).astype(args.precision)
            Dw=wp.array(np.broadcast_to(D,(e,)+D.shape).copy(),dtype=real,device=device)
            sw=wp.array(np.broadcast_to(us,(e,)+us.shape).copy(),dtype=real,device=device)
            model=AffineResistanceMaterial if affine else ResistanceMaterial
            def construct():return model(g,Dw,sw,resistance_degree=rd,velocity_degree=p)
            m=construct();o=m.compile(precision=args.precision,device=device,search=search)
            b=o.prepare_device(qw,hw,pair_capacity=n)
            device_dissipation=hasattr(b,'dissipation')
            def action():return b.apply_device(uw,mw,lw) if affine else b.apply_device(uw,mw)
            def query_action():b.update_device(qw,hw);action()
            def complete():producer();query_action()
            def control_update():o.update_device(Dw,sw)
            def control_action():control_update();complete()
            for _ in range(3):control_action()
            slots.check();b.check();interactions=b.batch.neighbors.check()
            assert interactions==int(active.sum())
            expected=reference(D,us,p,np.array([.25,.25]),velocity,gradient if affine else np.zeros((2,2)),512)
            low=reference(D,us,p,np.array([.25,.25]),velocity,gradient if affine else np.zeros((2,2)),360)
            budget=1e-5 if real==wp.float32 else 1e-10
            count=np.bincount(index[active],minlength=e)
            def errors():
                out={}
                for name in ('force','reaction','power')+(('gradient_load',) if affine else ()):
                    actual=getattr(b,name).numpy()
                    target=(count.reshape((e,)+(1,)*expected[name].ndim)*expected[name] if name=='reaction' else active.reshape((n,)+(1,)*expected[name].ndim)*expected[name])
                    out[name]=float(np.max(abs(actual-target)/(1+abs(target))))
                if device_dissipation:
                    target=int(active.sum())*expected['power']
                    out['dissipation']=float(abs(b.dissipation.numpy()[0]-target)/(1+abs(target)))
                    out['dissipation_vs_fsum']=float(abs(b.dissipation.numpy()[0]-fsum(float(x) for x in b.power.numpy()))/(1+abs(target)))
                return out
            error=errors();refinement=max(float(np.max(abs(expected[k]-low[k])/(1+abs(expected[k])))) for k in expected)
            def prep(call):
                wp.synchronize_device(device);start=perf_counter();result=call();wp.synchronize_device(device);return (perf_counter()-start)*1e3
            row=dict(operator=('affine' if affine else 'point')+f'-P{p}',degree=p,resistance_degree=rd,queries=n,elements=e,interactions=interactions,
                capabilities=dict(device_dissipation=device_dissipation,physical_input_guards=hasattr(b,'input_guards')),
                accuracy=dict(errors=error,budget=budget,oracle_refinement=refinement,passed=max(error.values())<=budget and refinement<budget/10),
                constructor_ms=prep(construct),compile_ms=prep(lambda:m.compile(precision=args.precision,device=device,search=search)),
                batch_preparation_ms=prep(lambda:o.prepare_device(qw,hw,pair_capacity=n)),
                storage=dict(material=material_bytes(m),compiled_material=material_bytes(o.material),compiled_coefficients=o.evaluator.coefficients.capacity,
                             batch=b.bytes,geometry=g.array_bytes,search=search.array_bytes,producer=slots.array_bytes),
                action=timed(action,device,args.repeats),query_action=timed(query_action,device,args.repeats),complete=timed(complete,device,args.repeats),
                material_update=timed(control_update,device,args.repeats),material_update_complete=timed(control_action,device,args.repeats),
                action_audit=audit(action,device),material_update_audit=audit(control_update,device),complete_audit=audit(complete,device),
                action_stages=kernel_stages(action,device,3),material_stages=kernel_stages(control_update,device,3))
            if device_dissipation:
                row['storage']['dissipation_reduction']=b.energy_reduction.array_bytes
                row['storage']['action_status']=b.action_status.capacity
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:control_action()
                row['captured_material_update_complete']=timed(lambda:wp.capture_launch(capture.graph),device,args.repeats)
            for key in ('action','query_action','complete','material_update','material_update_complete','captured_material_update_complete'):
                if key in row:
                    t=row[key];ms=median(t['device_event_ms']) if device.is_cuda else t['median_ms']
                    t['million_interactions_s']=interactions/(ms*1000)
                    if key=='material_update':t['million_elements_s']=e/(ms*1000)
            control_action();b.check();row['post_measurement_errors']=errors()
            row['accuracy']['passed'] &= max(row['post_measurement_errors'].values())<=budget
            report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ('operator','queries','interactions','accuracy','action','complete','material_update')}),flush=True)
            del b,o,m;gc.collect()
        del grid,slots,search;gc.collect()
    if any(not row['accuracy']['passed'] for row in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',required=True,choices=['float32','float64'])
    p.add_argument('--elements',type=int,default=4096);p.add_argument('--counts',type=int,nargs='+',required=True)
    p.add_argument('--degrees',type=int,nargs='+');p.add_argument('--repeats',type=int,default=7);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
