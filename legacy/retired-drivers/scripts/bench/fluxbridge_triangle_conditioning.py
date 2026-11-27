"""Independent typed triangle conditioning checks, never runtime fallbacks.

Compare expanded and control-only actions on the existing small/thin/rotated
fixtures. Failures remain failures; no expected-failure acceptance or changed
conditioning limit. Geometry and query construction below are test fixtures.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,ResistanceMaterial,AffineResistanceMaterial,Evaluator,Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from fluxbridge_primal import ROOT,provenance
sys.path.insert(0,str(ROOT/'tests/fluxbridge'))
from test_triangle_primals import material_oracle


def moment_reference(vertices,query,alphas,order,degree=None):
    """Independent W2 area moments; explicit host oracle, never runtime code."""
    nodes,weights=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    wa,wb=np.meshgrid(weights/2,weights/2,indexing='ij')
    bary=np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1).reshape(-1,3)
    v=vertices.astype(float);z=bary@v-query.astype(float)
    radius=np.linalg.norm(z,axis=1);t=np.maximum(1-radius,0)
    weight=(wa*wb*(1-a)*abs(np.linalg.det((v[1:]-v[0]).T))).ravel()
    weight=weight*(7/np.pi*t**4*(1+4*radius))
    if degree is not None:
        from math import factorial
        from warpSPHBoundaries.fluxbridge._device_fields import lattice
        return np.array([np.sum(weight*np.prod(bary**alpha,axis=1))*factorial(degree)/np.prod([factorial(i) for i in alpha]) for alpha in lattice(degree)])
    return np.array([np.sum(weight*z[:,0]**i*z[:,1]**j) for i,j in alphas])


def analytic_fp64_moments(vertices,query,alphas,device,degree=None):
    """Explicit diagnostic: widen the selected input, run the FP64 evaluator.

    Input conversion, readback and later rounding are confined to this oracle
    experiment. This is never an execution option or a runtime fallback.
    Preserve the original query rather than recomputing its centroid in FP64.
    """
    v=vertices.astype('float64');q= query.astype('float64')
    geometry=Geometry(wp.array(v[None],dtype=wp.float64,device=device),2)
    grid=ParticleHashFixture([q],[1.],precision='float64',device=device)
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
        support_bound=grid.bound,cell_capacity=128,device=device)
    from warpSPHBoundaries.fluxbridge.evaluate import Evaluator as InternalEvaluator
    constructor=Evaluator if degree is None else InternalEvaluator._material_reference
    evaluator=constructor(geometry,[Request(alpha) for alpha in alphas],kernel='w2',compact=True,
        precision='float64',device=device,search=search)
    batch=evaluator.prepare_device(wp.array([[q[0],q[1],0.]],dtype=wp.vec3d,device=device),
        wp.ones(1,dtype=wp.float64,device=device),pair_capacity=1)
    if degree is None:batch.launch()
    else:
        from warpSPHBoundaries.fluxbridge._triangle_reference import kernels
        api=kernels('float64',degree,'w2',wp.get_device(device).is_cuda)
        batch.refresh_status()
        arguments=[batch.q,batch.h,geometry.elements,batch.pq,batch.pe,batch.shifts]
        tail=[batch.pairs,batch.neighbors.live_count,batch.status,0]
        wp.launch(api.integrate,api.integrate_width,inputs=arguments+[evaluator.plan]+tail,device=device,block_dim=getattr(api,'producer_block_dim',128))
        wp.launch(api.arcs,api.arc_width,inputs=arguments+tail,device=device,block_dim=getattr(api,'producer_block_dim',128))
        wp.launch(api.interval,1,inputs=arguments+[evaluator.plan]+tail,device=device)
    batch.check()
    return batch.pairs.numpy()[0]


def diagnose_moments(batch,apply,vertices,query,precision,reference,affine,direct):
    """Explicit readback/injection experiment, excluded from qualification.

    Run the original integration kernel, record its moments, then replace its
    output with independently integrated moments rounded to the selected type.
    The unchanged complete field/material action consumes that input. This
    isolates integration from downstream rounding; it is NOT a fallback or a
    supported execution mode. The enclosing conditioning row keeps its original
    observed errors and failure status.
    """
    from unittest.mock import patch
    ib=batch.batch;ev=ib.evaluator
    alphas=tuple(request.alpha for request in ev.host_plan.requests)
    degree=ev.host_plan.moment_degree if getattr(ev.host_plan,'coordinate_basis',None)=='bernstein' else None
    truth=moment_reference(vertices,query,alphas,512,degree)
    low=moment_reference(vertices,query,alphas,360,degree)
    oracle=wp.array(truth.astype(precision)[None],dtype=getattr(wp,precision),device=ev.device)
    integration=ev.api.batch_resident if not direct else None
    consumer=ib.owner.api.action if direct else None
    original_launch=wp.launch;captured=[]
    def diagnostic_launch(kernel,*args,**kwargs):
        # Capture the complete raw moments immediately before the direct
        # consumer, including any separate analytic integration stages.
        if consumer is not None and kernel is consumer:
            captured.append(ib.moments.numpy()[0].astype(float))
            wp.copy(ib.moments,oracle)
        result=original_launch(kernel,*args,**kwargs)
        if integration is not None and kernel is integration:
            captured.append(ib.moments.numpy()[0].astype(float))
            wp.copy(ib.moments,oracle)
        return result
    with patch.object(wp,'launch',diagnostic_launch):apply()
    batch.check()
    if len(captured)!=1:raise RuntimeError('diagnostic requires the single-interaction conditioning fixture')
    observed=[batch.force.numpy()[0],batch.gradient_load.numpy()[0] if affine else reference[1],
              batch.reaction.numpy()[0],batch.power.numpy()[0]]
    errors={key:float(np.max(abs(a-z)/(1+abs(z)))) for key,a,z in
            zip(('force','gradient_load','reaction','power'),observed,reference)}
    labels=alphas
    if degree is not None:
        from warpSPHBoundaries.fluxbridge._device_fields import lattice
        labels=lattice(degree)
    result=dict(scope='Explicit oracle injection only; not runtime support or qualification',
        coordinate_basis='Bernstein' if degree is not None else 'Cartesian',
        oracle_absolute_refinement=float(np.max(abs(truth-low))),
        rounded_oracle_downstream_errors=errors,
        moments=[dict(alpha=alpha,reference=float(z),actual=float(x),
                      relative_error=float((x-z)/z) if z else None)
                 for alpha,x,z in zip(labels,captured[0],truth)])
    if precision=='float32':
        analytic=analytic_fp64_moments(vertices,query,alphas,ev.device,degree)
        # Only the injected input changes; the entire material action stays FP32.
        wp.copy(oracle,wp.array(analytic.astype('float32')[None],dtype=wp.float32,device=ev.device))
        captured.clear()
        with patch.object(wp,'launch',diagnostic_launch):apply()
        batch.check()
        if len(captured)!=1:raise RuntimeError('analytic diagnostic requires one interaction')
        observed=[batch.force.numpy()[0],batch.gradient_load.numpy()[0] if affine else reference[1],
                  batch.reaction.numpy()[0],batch.power.numpy()[0]]
        result['rounded_analytic_fp64_downstream_errors']={key:float(np.max(abs(a-z)/(1+abs(z))))
            for key,a,z in zip(('force','gradient_load','reaction','power'),observed,reference)}
        result['analytic_fp64_reference_absolute_error']=float(np.max(abs(analytic-truth)))
    return result


def main(args):
    rng=np.random.default_rng(22);a=rng.normal(size=(1,10,2,2))
    D=a@a.swapaxes(-1,-2)+np.eye(2)*.2
    controls=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    shapes=[('small',np.array([[0.,0.],[.03,0.],[0.,.03]])),
            ('thin',np.array([[0.,0.],[1.,0.],[.2,.03]])),
            ('rotated',np.array([[0.,0.],[2.,0.],[0.,2.]])@np.array([[.8,-.6],[.6,.8]])),
            ('thin_rotated',np.array([[0.,0.],[1.,0.],[.2,.03]])@np.array([[.8,-.6],[.6,.8]]))]
    shapes=[(label,vertices) for label,vertices in shapes if label in args.cases]
    rows=[];source=provenance();loaded={}
    # A frozen trial selected through PYTHONPATH differs from the checkout.
    # Record both identities rather than attributing its results to production.
    for package in ('warpSPHBoundaries','warpSPHCore'):
        root=Path(__import__(package).__file__).resolve().parents[2]
        files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted((root/'src').rglob('*.py')) if '__pycache__' not in p.parts}
        loaded[package]=dict(root=str(root),files=files,
            runtime_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    for precision,budget in [('float32',1e-5),('float64',1e-10)]:
        real=getattr(wp,precision);vec=wp.vec3 if real==wp.float32 else wp.vec3d
        dc=D.astype(precision);us=controls.astype(precision);velocity=u.astype(precision)
        dw=wp.array(dc,dtype=real,device=args.device);sw=wp.array(us,dtype=real,device=args.device)
        uw=wp.array(velocity,dtype=real,device=args.device);mw=wp.full(1,.7,dtype=real,device=args.device)
        for family in args.families:
            affine=family=='affine';gradient=(L if affine else L*0).astype(precision)
            lw=wp.array(gradient,dtype=real,device=args.device)
            for label,vertices in shapes:
                selected=vertices.astype(precision);query=selected.mean(0,dtype=np.dtype(precision))
                g=Geometry(wp.array(selected[None],dtype=real,device=args.device),2)
                grid=ParticleHashFixture([query],[1.],precision=precision,device=args.device)
                search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=128,device=args.device)
                q=wp.array([[query[0],query[1],0]],dtype=vec,device=args.device);h=wp.ones(1,dtype=real,device=args.device)
                mass=float(np.asarray(.7,dtype=precision))
                ref=material_oracle(selected,dc[0],us[0],query,velocity[0],gradient[0],mass,'w2',1024)
                low=material_oracle(selected,dc[0],us[0],query,velocity[0],gradient[0],mass,'w2',720)
                uncertainty=max(float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(low,ref))
                for name in args.variants:
                    cls=AffineResistanceMaterial if affine else ResistanceMaterial
                    model=cls(g,dw,sw,resistance_degree=3,velocity_degree=3,precompute=name=='expanded')
                    b=model.compile(precision=precision,device=args.device,search=search).prepare_device(q,h,pair_capacity=1)
                    b.apply_device(uw,mw,lw) if affine else b.apply_device(uw,mw)
                    b.check()
                    values=[b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else ref[1],b.reaction.numpy()[0],b.power.numpy()[0]]
                    errors={key:float(np.max(abs(a-z)/(1+abs(z)))) for key,a,z in zip(('force','gradient_load','reaction','power'),values,ref)}
                    row=dict(precision=precision,family=family,case=label,variant=name,errors=errors,budget=budget,
                        oracle_refinement=uncertainty,passed=max(errors.values())<=budget and uncertainty<=1e-11)
                    if args.diagnose and label in ('thin','thin_rotated'):
                        apply=(lambda:b.apply_device(uw,mw,lw)) if affine else (lambda:b.apply_device(uw,mw))
                        row['moment_diagnosis']=diagnose_moments(b,apply,selected,query,precision,ref,affine,name=='direct')
                    rows.append(row);print(row,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(source=source,loaded_sources=loaded,device=args.device,rows=rows),indent=2)+'\n')
    if any(not r['passed'] for r in rows):raise SystemExit('Conditioning cells FAILED; no tolerance or expected-failure exception')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--families',nargs='+',choices=['point','affine'],default=['point','affine'])
    p.add_argument('--variants',nargs='+',choices=['expanded','direct'],default=['expanded','direct'])
    p.add_argument('--cases',nargs='+',choices=['small','thin','rotated','thin_rotated'],default=['small','thin','rotated'],help='thin_rotated rotates the existing 33:1 triangle; the historical rotated fixture is well shaped')
    p.add_argument('--diagnose',action='store_true',help='explicitly read moments and inject rounded oracle moments for thin-case diagnosis; never changes qualification')
    main(p.parse_args())
