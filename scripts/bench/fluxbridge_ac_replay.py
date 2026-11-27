"""Replay one captured fixed-C2, unshifted ACSPH real step, without its trajectory.

Input is the complete .cap.pt from fluxbridge_delta_simulation.py. Pass the
same nx/dt/precision and wall configuration as its original run. This driver
checks the tank, dtype, and state size; it does not promote, remap, or repair
captured inputs. Device transfer/readback here is explicit validation only.
An overridden cap is a diagnostic, never qualification of the default cap.
--cavitation explicitly selects the physical model for a matched-state control;
the result records that choice. Other case settings retain this driver's scope.
"""
import argparse
import copy
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--device',default='cpu')
parser.add_argument('--precision',choices=('float32','float64'),default='float32')
parser.add_argument('--nx',type=int,default=24)
parser.add_argument('--dt',type=float,default=.0005)
parser.add_argument('--max-pseudo',type=int,default=400)
parser.add_argument('--cavitation',choices=('off','wall','contact','vicinity','fluid'),default='wall',
                    help='Explicit physical-model selection; default matches the wall-only captures')
args=parser.parse_args()
if args.output.exists() or args.output.with_suffix('.pt').exists():
    raise FileExistsError('Use a new output path; replay evidence is never overwritten')
os.environ.update(warpSPHCore_PRECISION=args.precision,WARPSPH_FRONTEND_OPERATORS='warp',
                  WARPSPHCORE_OPERATORS='warp',WARPSPHCORE_BACKEND='warp')
import torch
from warpSPHCore import buildVerletList,SupportScheme
from warpSPH.configurations.compute import neighborSearchOptions
from warpSPH.modules.artificialCompressible.surfaceFlags import SurfaceFlags
from warpSPH.modules.artificialCompressible.wallClosure import contactMasks

dual=importlib.import_module('warpSPH.modules.artificialCompressible.dualTime')
step=importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible')
original_solve=step.solveDualTime
original_iterate=dual.iterate
rows=[]


def observe(problem,x,v,p):
    out=original_iterate(problem,x,v,p)
    iteration=len(rows)+1
    # Explicit scalar diagnostics, not warmed performance evidence.
    rows.append(dict(iteration=iteration,epsilon=float(out[3]),pmin=float(out[2].min()),
                     pmax=float(out[2].max()),vmax=float(out[1].norm(dim=1).max())))
    return out


def replay(template,*unused,**kwargs):
    saved=torch.load(args.input,map_location='cpu',weights_only=True)
    if saved['initial_x'].dtype!=getattr(torch,args.precision):
        raise TypeError('Snapshot precision must match the selected process; no conversion')
    def move(value):
        if isinstance(value,torch.Tensor):return value.to(args.device)
        if isinstance(value,tuple):return tuple(move(v) for v in value)
        return value
    saved={key:move(value) for key,value in saved.items()}
    if saved['initial_x'].shape!=template.state.positions.shape:
        raise ValueError('Snapshot state size does not match --nx')
    if any(not torch.equal(a,b) for a,b in zip(saved['domain'],template.schemeConfig.fluxbridgeDomain)):
        raise ValueError('Snapshot tank does not match the fixed-C2 comparison case')
    state=copy.copy(template.state)
    for name,key in (('positions','initial_x'),('velocities','initial_v'),('pressures','initial_p'),
                     ('supports','h'),('densities','rho'),('masses','m'),('kinds','kinds')):
        setattr(state,name,saved[key])
    adjacency=buildVerletList(state,template.config.domain,verletScale=template.config.verletScale,
        supportMode=SupportScheme.SuperSymmetric,priorNeighborhood=None,
        verbose=False,**neighborSearchOptions(template.config))
    surface=SurfaceFlags(saved['raw'],saved['surface'],None,saved['lambdas'],None,saved['taper'])
    problem=replace(template,state=state,adjacency=adjacency,dtau=saved['dtau'],
        k1=saved['k1'],k2=saved['k2'],nu=saved['nu'],bdf=saved['bdf'],history=saved['history'],
        bodyForce=saved['body'],wallBodyForce=saved['body'],surface=surface,
        previousPositionStep=saved['previous_position_step'],
        contact=contactMasks(state,template.config,template.schemeConfig,adjacency,surface),bounce=None)
    result=original_solve(problem,state.positions,state.velocities,state.pressures)
    passed=result.epsilonV<problem.schemeConfig.acParams.epsilonV
    sources={}
    for name in ('warpSPH','warpSPHCore','warpSPHBoundaries','warpSPHIntegrators'):
        root=Path(importlib.import_module(name).__file__).resolve().parent
        sources[name]={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.py')}
    report=dict(kind='captured-real-step-replay',input=str(args.input),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),precision=args.precision,
        device=args.device,cavitation=args.cavitation,max_pseudo=args.max_pseudo,diagnostic_cap_override=args.max_pseudo!=400,
        target=problem.schemeConfig.acParams.epsilonV,converged=passed,
        iterations=result.iterations,epsilon=result.epsilonV,rows=rows,sources=sources)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    with args.output.with_suffix('.pt').open('xb') as f:
        torch.save(dict(x=result.positions.cpu(),v=result.velocities.cpu(),p=result.pressures.cpu()),f)
    print(json.dumps({k:report[k] for k in ('converged','iterations','epsilon','diagnostic_cap_override')}),flush=True)
    raise SystemExit(0 if passed else 2)


dual.iterate=observe
step.solveDualTime=replay
sys.argv=[str(Path(__file__).with_name('fluxbridge_delta_simulation.py')),
    '--scheme','artificialCompressible','--ac-cavitation',args.cavitation,
    '--device',args.device,'--precision',args.precision,'--steps','1','--nx',str(args.nx),
    '--dt',str(args.dt),'--ac-max-pseudo',str(args.max_pseudo),'--output',str(args.output)]
if args.cavitation=='wall':sys.argv.append('--compare-unqualified-wall-policy')
runpy.run_path(sys.argv[0],run_name='__main__')
