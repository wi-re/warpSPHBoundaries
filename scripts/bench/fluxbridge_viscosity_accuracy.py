"""Independent C2 alpha accuracy/units receipt, outside production execution."""
import argparse,json
from pathlib import Path
import numpy as np
import warp as wp
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,DeviceSearch,Request,monomials
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.validation.power5 import fixtures,_oracle_samples

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',choices=('viscosity_alpha','viscosity_morris'),default='viscosity_alpha')
a=p.parse_args();wp.init();rows=[]
alphas=monomials(2,2) if a.profile=='viscosity_morris' else tuple(x for x in monomials(2,4) if sum(x)>=2)
requests=tuple(Request(x,profile=a.profile) for x in alphas)
for precision,budget in [('float32',1e-5),('float64',1e-10)]:
 real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
 for name,v,q in fixtures(precision):
  for scale in (1.,.7):
   vv=np.asarray(v*scale,dtype=precision);qq=np.asarray(q*scale,dtype=precision);hh=np.asarray(scale,dtype=precision)
   V=vv.astype(float)/float(hh);Q=qq.astype(float)/float(hh)
   references=[]
   for order in (128,192):
    nodes,weights=_oracle_samples(tuple(map(tuple,V)),tuple(Q),order,'w2',a.profile)
    references.append(np.array([np.sum(weights[0]*nodes[0]**i*nodes[1]**j) for i,j in alphas],float))
   reference=references[1];uncertainty=abs(reference-references[0])/(1+abs(reference))
   for device in ('cpu','cuda:0'):
    g=Geometry(wp.array([vv],dtype=real,device=device),2)
    grid=ParticleHashFixture([qq],[hh],precision=precision,device=device)
    search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=4096,device=device)
    ev=Evaluator(g,requests,kernel='w2',precision=precision,device=device,search=search)
    x=wp.array([[qq[0],qq[1],0.]],dtype=vec,device=device);h=wp.array([hh],dtype=real,device=device)
    batch=ev.prepare_device(x,h,pair_capacity=1);batch.launch();batch.check()
    observed=batch.numpy()[0]*np.array([float(hh)**-r.scale for r in requests])
    error=abs(observed-reference)/(1+abs(reference))
    relative=np.divide(abs(observed-reference),abs(reference),out=np.zeros_like(reference),where=abs(reference)>1e-14)
    rows.append(dict(precision=precision,device=device,case=name,h=float(hh),max_scaled_error=float(max(error)),
       max_relative_error_nonzero=float(max(relative)),max_oracle_refinement=float(max(uncertainty)),
       values=observed.tolist(),references=reference.tolist(),scaled_errors=error.tolist(),
       passed=bool(np.isfinite(observed).all() and max(error)<=budget and max(uncertainty)<1e-11)))
report=dict(source=provenance(),kernel='w2',profile=a.profile,alphas=alphas,scope='Finite required viscosity moment union, independent polar refinement and support scaling; relative errors retained separately from the published scaled budget',rows=rows)
a.output.write_text(json.dumps(report,indent=2)+'\n')
for precision in ('float32','float64'):
 for device in ('cpu','cuda:0'):
  subset=[r for r in rows if r['precision']==precision and r['device']==device]
  print(precision,device,len(subset),max(r['max_scaled_error'] for r in subset),all(r['passed'] for r in subset),flush=True)
if not all(r['passed'] for r in rows):raise RuntimeError('Viscosity accuracy/units check failed')
