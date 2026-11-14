"""Machine-readable independent frozen-fixture errors for triangle primals."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Request,Evaluator
from fluxbridge_primal import ROOT,provenance


def main(args):
    fixture=ROOT/'tests/fixtures/fluxbridge-v1.json'
    cases=json.loads(fixture.read_text())['cases'];rows=[]
    for precision,budget in [('float32',1e-5),('float64',1e-10)]:
        for kernel in ['w2','w4','w6','cubic']:
            for compact in [False,True]:
                worst=0.;absolute=0.;channels=0;worst_request=None
                for index,case in enumerate(cases):
                    if case['dimension']!=2 or case['kernel']!=kernel:continue
                    req=tuple(Request(**r) for r in case['requests'])
                    ev=Evaluator(Geometry([case['vertices']],2),req,kernel=kernel,compact=compact,precision=precision,device=args.device)
                    value=ev.evaluate([case['query']],case['h'],exhaustive=True)[0]
                    ref=np.array(case['values'],float);error=abs(value-ref)/(1+abs(ref))
                    assert np.isfinite(error).all()
                    column=int(np.argmax(error));current=float(error[column]);channels+=len(req)
                    absolute=max(absolute,float(max(abs(value-ref))))
                    if current>worst:worst=current;worst_request=dict(case=index,column=column,request=case['requests'][column])
                rows.append(dict(precision=precision,kernel=kernel,compact=compact,channels=channels,
                                 maximum_scaled_error=worst,maximum_absolute_error=absolute,budget=budget,worst=worst_request))
    result=dict(source=provenance(),fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                device=args.device,warp=wp.__version__,rows=rows,
                scope='Independent 70-digit frozen triangle moments and kernel derivatives; physical material/profile gates are separate tests')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
    if any(row['maximum_scaled_error']>row['budget'] for row in rows):raise RuntimeError('Triangle accuracy gate failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    main(p.parse_args())
