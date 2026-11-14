"""Independent application-conditioning gate; failure is NOT accepted support.

The numerical area oracle is validation-only. In particular it is never an
execution fallback for the Warp implementation. This script currently records
unresolved FP32 thin/rotated P3 material errors and exits nonzero on those cells.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from fluxbridge_primal import ROOT,provenance


def main(args):
    spec=importlib.util.spec_from_file_location('triangle_oracles',ROOT/'tests/fluxbridge/test_triangle_primals.py')
    oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
    rng=np.random.default_rng(22)
    f=rng.normal(size=(1,10,2,2));D=f@f.swapaxes(-1,-2)+np.eye(2)*.2
    controls=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    rows=[]
    shapes=[('small',np.array([[0.,0.],[.03,0.],[0.,.03]])),
            ('thin',np.array([[0.,0.],[1.,0.],[.2,.03]])),
            ('rotated',np.array([[0.,0.],[2.,0.],[0.,2.]])@np.array([[.8,-.6],[.6,.8]]))]
    for family in args.families:
      for label,v in shapes:
        geometry=Geometry([v],2)
        affine=family=='affine'
        model_type=AffineResistanceMaterial if affine else ResistanceMaterial
        model=model_type(geometry,D,controls,resistance_degree=3,velocity_degree=3)
        gradient=L if affine else np.zeros_like(L)
        query=v.mean(axis=0)
        reference=oracle.material_oracle(model,query,u[0],gradient[0],.7,'w2',1024)
        coarse=oracle.material_oracle(model,query,u[0],gradient[0],.7,'w2',720)
        uncertainty=max(float(np.max(abs(a-b)/(1+abs(a)))) for a,b in zip(reference,coarse))
        diagnostic=model.prepare([query],1,precision='float64',device=args.device)
        diagnostic.batch.launch()
        weights64=diagnostic.batch.field_weights.numpy()[0]
        coefficients64=diagnostic.batch.owner.coefficients.numpy()[0]
        projection64=weights64@coefficients64
        for precision,budget in [('float32',1e-5),('float64',1e-10)]:
            action=model.prepare([query],1,precision=precision,device=args.device)
            result=action.apply(u,[.7],gradient) if affine else action.apply(u,[.7])
            outputs=[result.fluid_force[0],result.gradient_load[0] if affine else reference[1],result.reaction[0],result.dissipation]
            error=max(float(np.max(abs(a-b)/(1+abs(b)))) for a,b in zip(outputs,reference))
            coefficients=action.batch.owner.coefficients.numpy()[0].astype(np.float64)
            weights=action.batch.field_weights.numpy()[0].astype(np.float64)
            coefficient_error=float(np.max(abs(weights64@(coefficients-coefficients64))/(1+abs(projection64))))
            weight_error=float(np.max(abs((weights-weights64)@coefficients)/(1+abs(projection64))))
            rows.append(dict(family=family,case=label,precision=precision,budget=budget,error=error,
                             oracle_refinement=uncertainty,accepted=bool(error<=budget and uncertainty<=1e-11),
                             geometry_condition=float(geometry.condition[0]),dissipation=result.dissipation,
                             offline_coefficient_rounding_contribution=coefficient_error,
                             offline_weight_contribution=weight_error))
    report=dict(source=provenance(),device=args.device,kernel='w2',seed=22,rows=rows,
                diagnostic_scope='Offline FP64 decomposition of packed projection error; never runtime arithmetic or an independent accuracy oracle')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    if any(not row['accepted'] for row in rows):raise SystemExit('A1 conditioning qualification FAILED; retain these cells for scheme comparisons while completing analytic term coverage')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--families',nargs='+',choices=['point','affine'],default=['affine'])
    main(p.parse_args())
