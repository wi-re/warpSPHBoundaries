"""F3 physical preparation cost; independent barycentric validation only here.

Updates count elements, never query-element interactions. No integration kernel
is timed. Distinct shape-regular elements grow at fixed spacing and size.
"""
import argparse,gc,json,hashlib
from math import factorial
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial,monomials
from fluxbridge_primal import timed,audit,kernel_stages,provenance
from fluxbridge_memory import retained_bytes
from fluxbridge_differential_foundation import milliseconds


def lattice(p):return [(i,j,p-i-j) for i in range(p,-1,-1) for j in range(p-i,-1,-1)]


def basis(bary,p,kind):
    out=[]
    for b in lattice(p):
        value=np.full(len(bary),factorial(p) if kind=='bernstein' else 1.,dtype=float)
        for j,n in enumerate(b):
            for k in range(n):value*=((bary[:,j] if kind=='bernstein' else p*bary[:,j]-k)/(k+1))
        out.append(value)
    return np.stack(out,-1)


def check(model,vertices,D,u,p,affine):
    ids=np.unique([0,len(vertices)//2,len(vertices)-1]);v=vertices[ids].astype(float)
    bary=np.vstack((np.random.default_rng(40).dirichlet([1,1,1],80),np.array(lattice(3))/3))
    points=np.einsum('nj,ejd->end',bary,v);N=basis(bary,p,'lagrange')
    matrix=np.einsum('nb,ebij->enij',basis(bary,3,'bernstein'),D[ids]);us=np.einsum('nb,ebj->enj',N,u[ids])
    Du=np.einsum('enij,enj->eni',matrix,us)
    pieces=[matrix,Du,N[None,:,:,None,None]*matrix[:,:,None],N[None,:,:,None]*Du[:,:,None],np.einsum('eni,eni->en',us,Du)[...,None]]
    origins=model.field.origins.numpy()[ids,:2].astype(float);z=points-origins[:,None]
    if affine:
        ZD=matrix[...,None]*z[:,:,None,None,:]
        pieces += [ZD,ZD[...,None]*z[:,:,None,None,None,:],Du[...,None]*z[:,:,None,:],N[None,:,:,None,None,None]*ZD[:,:,None]]
    expected=np.concatenate([x.reshape(len(ids),len(bary),-1) for x in pieces],axis=-1)
    powers=np.stack([z[...,0]**a*z[...,1]**b for a,b in monomials(2,model.field.degree)],-1)
    actual=np.einsum('ena,eac->enc',powers,model.field.coefficients.numpy()[ids])
    return float(np.max(abs(actual-expected)/(1+abs(expected))))


def main(args):
    device=wp.get_device(args.device);real=getattr(wp,args.precision);budget=1e-5 if real==wp.float32 else 1e-10
    source=provenance()
    imported=Path(__import__('warpSPHBoundaries').__file__).resolve().parents[2]
    files={str(p.relative_to(imported)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((imported/'src').rglob('*.py')) if '__pycache__' not in p.parts}
    source.update(imported_runtime_root=str(imported),imported_python_files=files,imported_python_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    report=dict(source=source,device=str(device),device_name=device.name,precision=args.precision,rows=[],scope='F3 material construction and same-layout control update only; no query-element integration. M elements/s is not M interactions/s. Distinct shape-regular elements; P0-P3 Lagrange velocities and P3 Bernstein PSD resistance.')
    for e in args.counts:
        corners=np.column_stack((np.arange(e)%128,np.arange(e)//128))*4.
        vertices=(corners[:,None]+np.array([[[0.,0.],[2.,0.],[0.,2.]]])).astype(args.precision)
        vw=wp.array(vertices,dtype=real,device=device);geo=Geometry(vw,2)
        for p,affine in [(0,False)]+[(p,a) for p in range(1,4) for a in (False,True)]:
            rng=np.random.default_rng(22);A=rng.normal(size=(e,10,2,2))*.2
            D=(A@A.swapaxes(-1,-2)+np.eye(2)*.5).astype(args.precision)
            controls=(rng.normal(size=(e,len(lattice(p)),2))*.2).astype(args.precision)
            dw=wp.array(D,dtype=real,device=device);sw=wp.array(controls,dtype=real,device=device)
            cls=AffineResistanceMaterial if affine else ResistanceMaterial
            make=lambda:cls(geo,dw,sw,resistance_degree=3,velocity_degree=p)
            model,constructor_ms=milliseconds(make,device)
            def update():model.update_device(dw,sw)
            for _ in range(3):update()
            before=check(model,vertices,D,controls,p,affine)
            timing=timed(update,device,args.repeats);counters=audit(update,device)
            assert all(counters[k]==0 for k in ['allocations','allocator_calls','readbacks','synchronizations'])
            stages=kernel_stages(update,device,3) if args.stages else []
            update();error=check(model,vertices,D,controls,p,affine)
            row=dict(operator=('affine' if affine else 'point')+f'-P{p}',elements=e,constructor_ms=constructor_ms,
                accuracy=dict(error=max(before,error),budget=budget,passed=max(before,error)<=budget),
                update=timing,audit=counters,stages=stages,
                retained_bytes=retained_bytes(model,geo,vw,dw,sw,device=device))
            row['update']['wall_million_elements_s']=e/timing['median_ms']/1000
            if timing['device_event_ms']:row['update']['device_million_elements_s']=e/np.median(timing['device_event_ms'])/1000
            report['rows'].append(row);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(row['operator'],e,row['accuracy'],round(row['update']['wall_million_elements_s'],3),flush=True)
            del model,make;gc.collect()
        del geo;gc.collect()
    if any(not r['accuracy']['passed'] for r in report['rows']):raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--counts',nargs='+',type=int,required=True);p.add_argument('--repeats',type=int,default=9);p.add_argument('--stages',action='store_true');p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
