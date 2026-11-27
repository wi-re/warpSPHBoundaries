"""Static selected-type/resource audit; executed traffic requires profiler access."""
import argparse,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import warp as wp
from fluxbridge_precision_audit import compile_rows
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge.triangle_func import functions
from warpSPHBoundaries.fluxbridge import Request,monomials
from warpSPHBoundaries.fluxbridge.triangle_plan import compile_plan
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--precision',choices=('float32','float64'),required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();wp.init()
raw_modules={}
raw_labels={}
z=(0,0)
ordinary=(Request(z),)+tuple(Request(z,(j,)) for j in range(2))+tuple(Request(x,(j,)) for x in ((1,0),(0,1)) for j in range(2))
families=(('viscosity_alpha',((2,0),(1,1),(0,2))),('viscosity_alpha',tuple(x for x in monomials(2,4) if sum(x)>=2)),('viscosity_morris',((0,0),)),('viscosity_morris',monomials(2,2)))
for profile,alphas,prefix in ((p,x,prefix) for p,x in families for prefix in ((),ordinary)):
 requests=prefix+tuple(Request(x,profile=profile) for x in alphas)
 plan,arrays=compile_plan(requests,'w2',False,True)
 routes=tuple((arrays['terms'][i][0],col,arrays['terms'][i][1],i,0) for col in range(len(requests)) for i in range(arrays['offsets'][col],arrays['offsets'][col+1]))
 raw=functions(a.precision,boundary_edges=True,local_outputs=len(requests),local_routes=routes,local_requests=requests)
 raw_modules[raw.batch_resident.module.name]=raw.batch_resident.module
 raw_labels[raw.batch_resident.module.name]=dict(profile=profile,profile_components=len(alphas),ordinary_components=len(prefix))
modules=dict(raw_modules)
for morris in (False,True):
 consumer=_kernels(a.precision,True,7,7,morris,False)
 for k in (consumer.alpha_viscosity,consumer.morris_viscosity,consumer.noslip_viscosity,consumer.noslip_complement_viscosity,consumer.calibrate_rectangle):modules[k.module.name]=k.module
rows=compile_rows(SimpleNamespace(output=a.output,arch=120),a.precision,modules,{})
for row in rows:
 path=Path(row['ptx']);ptx=path.with_suffix('.standalone.ptx')
 ptx.write_bytes(path.read_bytes().rstrip(b'\0'))
 command=[str(Path(sys.executable).with_name('ptxas')),'-arch=sm_120','-v',str(ptx),'-o',str(path.with_suffix('.cubin'))]
 result=subprocess.run(command,capture_output=True,text=True,check=True)
 row.update(ptxas_command=command,static_resources=result.stdout+result.stderr)
report=dict(source=provenance(),precision=a.precision,producer_labels=raw_labels,rows=rows,
 scope='Shared analytic edge producer plus selected-type physical contractions and setup calibration. Static compiler resources only; no measured occupancy or executed local traffic.')
(a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
if any(row['unexpected_float_instructions'] for row in rows):raise RuntimeError('Opposite-type instructions in selected viscosity path')
print(json.dumps(dict(precision=a.precision,modules=len(rows),opposite_type_instructions=0)))
