"""Independent operator errors for the explicit triangle throughput baseline.

Frozen 70-digit moments and test-only area rules are validation dependencies,
never production integration. The full conditioning gate remains separate.
"""
import argparse
import hashlib
import importlib.util
import json
from math import comb
from pathlib import Path
import numpy as np
from warpSPHBoundaries.fluxbridge import (
    Geometry, Request, Evaluator, baseline, monomials, PolynomialField,
    FieldEvaluator, ResistanceMaterial, AffineResistanceMaterial, adjacency,
)
from fluxbridge_primal import ROOT, provenance, load_control, control_action


def scaled_error(actual, reference):
    return float(np.max(abs(np.asarray(actual)-reference)/(1+abs(reference))))


def main(args):
    spec=importlib.util.spec_from_file_location('triangle_oracles',ROOT/'tests/fluxbridge/test_triangle_primals.py')
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    fixture=ROOT/'tests/fixtures/fluxbridge-v1.json'
    cases=[c for c in json.loads(fixture.read_text())['cases'] if c['dimension']==2 and c['kernel']==args.kernel]
    control,hashes=load_control(args.control_root) if args.control_root else (None,None)
    rows=[]
    for precision,budget in [('float32',1e-5),('float64',1e-10)]:
        opts=dict(precision=precision,kernel=args.kernel,device=args.device)
        def record(family,scheme,error,scope,refinement=0.):
            rows.append(dict(family=family,scheme=scheme,precision=precision,maximum_scaled_error=error,
                             budget=budget,passed=bool(error<=budget and refinement<=1e-11),
                             scope=scope,oracle_refinement=refinement))
        for family,requests in [('occupancy',[Request((0,0))]),('wall',list(baseline(2)))]:
            for scheme,cls in [('current',Evaluator)]+([('generic',control['evaluate'].Evaluator)] if control else []):
                errors=[]
                for case in cases:
                    if len(case['requests'])!=17:continue
                    refs={(tuple(r['alpha']),tuple(r.get('derivative',[]))):v for r,v in zip(case['requests'],case['values'])}
                    expected=np.array([refs[(r.alpha,r.derivative)] for r in requests],float)
                    g=Geometry([case['vertices']],2)
                    actual=cls(g,requests,**opts).evaluate([case['query']],case['h'],exhaustive=True)[0]
                    errors.append(scaled_error(actual,expected))
                record(family,scheme,max(errors),'5 frozen 70-digit query positions, 17-channel base bundle or density subset')
        case=next(c for c in cases if len(c['requests'])==330)
        q=np.asarray(case['query'],float);g=Geometry([case['vertices']],2)
        moments={tuple(r['alpha']):float(v) for r,v in zip(case['requests'],case['values']) if not r.get('derivative')}
        for family,degree in [('field',3),('degree9',9)]:
            alphas=monomials(2,degree)
            field=PolynomialField(g,[dict(zip(alphas,np.eye(len(alphas))))])
            ref=np.array([sum(comb(a[0],b0)*comb(a[1],b1)*q[0]**(a[0]-b0)*q[1]**(a[1]-b1)*moments[(b0,b1)]
                              for b0 in range(a[0]+1) for b1 in range(a[1]+1)) for a in alphas])
            for scheme,cls in [('current',FieldEvaluator)]+([('generic',control['fields'].FieldEvaluator)] if control else []):
                actual=cls(field,**opts).evaluate([q],1)[0]
                record(family,scheme,scaled_error(actual,ref),'70-digit centered moments translated independently in validation; 10 or 55 physical monomial channels at (0.2,0.2)')
        geo=Geometry([[[-5,0],[5,0],[0,-5]]],2)
        for family,requests,column in [('cone',[Request((0,0),(j,),profile='cone') for j in range(2)],0),('support',[Request((0,0),profile='support')],1)]:
            owner=Evaluator(geo,requests,**opts);errors=[];uncertainty=0.
            for d in [0.,.01,.05,.124,.125,.2,.5,.8,.99]:
                r70=oracle.flat_profile_reference(d,70);r90=oracle.flat_profile_reference(d,90)
                uncertainty=max(uncertainty,scaled_error(r70,r90))
                expected=np.array([0.,r90[0]]) if family=='cone' else r90[1:]
                errors.append(scaled_error(owner.evaluate([[0,d]],1)[0],expected))
            record(family,'current',max(errors),'9 flat-cut heights; independent 70/90-digit elementary cone-gradient/support-area references',uncertainty)
        rng=np.random.default_rng(22);f=rng.normal(size=(1,10,2,2))
        D=f@f.swapaxes(-1,-2)+np.eye(2)*.2;controls=rng.normal(size=(1,10,2))
        u=rng.normal(size=(1,2));gradient=rng.normal(size=(1,2,2))
        for family,model in [('point',ResistanceMaterial),('affine',AffineResistanceMaterial)]:
            L=gradient if family=='affine' else np.zeros_like(gradient)
            material=model(g,D,controls,resistance_degree=3,velocity_degree=3)
            ref=oracle.material_oracle(material,q,u[0],L[0],.7,args.kernel,512)
            coarse=oracle.material_oracle(material,q,u[0],L[0],.7,args.kernel,360)
            uncertainty=max(scaled_error(a,b) for a,b in zip(coarse,ref))
            owner=material.compile(**opts);neighbors=adjacency(g,[q],1)
            actions=[('current',owner.prepare([q],1,neighbors=neighbors))]
            if control:actions.append(('generic',control_action(control,family,g,owner,np.array([q]),neighbors,opts)))
            for scheme,action in actions:
                result=action.apply(u,[.7],L) if family=='affine' else action.apply(u,[.7])
                observed=[result.fluid_force[0],result.gradient_load[0] if family=='affine' else ref[1],result.reaction[0],result.dissipation]
                error=max(scaled_error(a,b) for a,b in zip(observed,ref))
                record(family,scheme,error,'PSD P3 resistance / P3 skeleton; force, gradient load (affine), reactions, dissipation; independent Duffy 360/512 rule',uncertainty)
    report=dict(source=provenance(),device=args.device,kernel=args.kernel,fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                control_source_hashes=hashes,rows=rows,
                scope='Finite operator fixtures only. Thin/rotated FP32 conditioning and full four-kernel jet gates are separate. Generic FP32 failures remain failures.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    if any(not r['passed'] for r in rows):raise SystemExit('Operator baseline includes failed accuracy cells; see receipt')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--kernel',default='w2')
    p.add_argument('--control-root',type=Path);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
