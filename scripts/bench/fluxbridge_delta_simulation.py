"""Run a fixed-wall C2 dam break through the existing warpSPH solvers.

Canonical: --representation fluxbridge. Historical oracle: --representation
analytic, with PYTHONPATH pointing at a frozen complete boundary package.
Readback is explicit diagnostics only; no saved result participates in stepping.
"""
import argparse,json,os,time,hashlib,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--representation',default='fluxbridge');p.add_argument('--device',default='cpu');p.add_argument('--precision',default='float32');p.add_argument('--steps',type=int,default=2);p.add_argument('--nx',type=int,default=24);p.add_argument('--cpu-threads',type=int,default=1);p.add_argument('--frame-every',type=int,default=0);p.add_argument('--output',type=Path,required=True);p.add_argument('--scheme',default='deltaSPH',choices=('deltaSPH','sun2017DeltaSPH','iisph','dfsph','dfsphPredictor','dfsphShift','artificialCompressible'));p.add_argument('--wall-viscosity',default=None,choices=('mirror','alphaMirror','noslipMoment'));p.add_argument('--viscous-law',default='alpha',choices=('alpha','morris'));p.add_argument('--wall-bc',default='freeSlip',choices=('freeSlip','noSlip'));p.add_argument('--complement-moments',action='store_true');p.add_argument('--nu',type=float);p.add_argument('--ac-max-pseudo',type=int,default=400);p.add_argument('--dt',type=float,default=.0005);p.add_argument('--ac-contacts',action='store_true',help='Explicit per-step contact geometry diagnostics');p.add_argument('--ac-shift',action='store_true');p.add_argument('--hydrostatic',action='store_true',help='Full-width, hydrostatically initialized column')
p.add_argument('--ac-pressure-selector',default='nonConservative',choices=('nonConservative','conservative','Antuono','i','j','symmetric'))
p.add_argument('--initial-pressure', choices=('zero','hydrostatic','dam-release'), default=None,
 help='Pressure initialization only; does not change column width. Hydrostatic is an exact continuum rest state only for a full-width column.')
p.add_argument('--compare-unqualified-selector',action='store_true',help='Diagnostic only: bypass just the standalone-selector guard and record failed solves without calling them support')
p.add_argument('--compare-unqualified-wall-policy',action='store_true',help='Diagnostic only: bypass just the failed wall-only policy guard')
p.add_argument('--ac-edge-relax',default='off',choices=('off','zero','lambda'))
p.add_argument('--ac-cavitation',default='off',choices=('off','wall','contact','vicinity','fluid'))
p.add_argument('--ac-isolated-zero',action='store_true')
p.add_argument('--ac-bounce',choices=('position','stage','both'))
p.add_argument('--ac-bounce-ramp',type=float,default=0.)
p.add_argument('--ac-no-penetration',action='store_true')
p.add_argument('--ac-stop-on-cap',action='store_true',help='Explicit diagnostic: save the first unconverged step and stop, instead of advancing from it')
p.add_argument('--ac-cfl-tau',type=float,default=None,help='Explicit pseudo-time acoustic CFL; leaves the stopping tolerance/cap unchanged')
p.add_argument('--ac-disable-wall-pressure-implicit',action='store_true',help='Diagnostic negative control: disable only the pressure-source diagonal treatment')
p.add_argument('--ac-residual-checks',type=int,nargs='+',default=[],help='Explicit raw-equation readback at the listed completed AC steps')
a=p.parse_args()
is_delta=a.scheme in ('deltaSPH','sun2017DeltaSPH')
is_ac=a.scheme=='artificialCompressible'
if is_ac and a.initial_pressure is None:
 a.initial_pressure='hydrostatic' if a.hydrostatic else 'dam-release'
if a.wall_viscosity is None:a.wall_viscosity='mirror' if is_delta else 'alphaMirror'
os.environ['warpSPHCore_PRECISION']=a.precision
os.environ['WARPSPH_FRONTEND_OPERATORS']='warp'
os.environ['WARPSPHCORE_OPERATORS']='warp'
os.environ['WARPSPHCORE_BACKEND']='warp'
import torch,warp as wp
torch.set_num_threads(a.cpu_threads)
from warpSPH.cases import importAll
from warpSPH.runner import getCase,run
from warpSPH.runner.caseSpec import CaseSpec
importAll();case=getCase('dambreak')
projection_solves=[]
ac_solves=[]
ac_residual_checks=[]
if is_ac:
 import importlib
 ac_step_module=importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible')
 if a.compare_unqualified_selector or a.compare_unqualified_wall_policy:
  # Explicit validation-only negative control. All numerical kernels and other
  # guards remain unchanged; the selected pair weight is restored before use.
  import warpSPH.modules.artificialCompressible.fluxbridgeStep as guards
  original_validate=guards.validate
  def comparison_validate(sc):
   from warpSPH.enumTypes import PressureForceScheme
   term=sc.pressureForceTerm;projection=sc.acParams.cavitationProjection
   try:
    if a.compare_unqualified_selector:sc.pressureForceTerm=PressureForceScheme.nonConservative
    if a.compare_unqualified_wall_policy and projection=='wall':sc.acParams.cavitationProjection='off' 
    original_validate(sc)
   finally:
    sc.pressureForceTerm=term;sc.acParams.cavitationProjection=projection
  guards.validate=comparison_validate
 original_ac_solve=ac_step_module.solveDualTime
 def measured_ac_solve(*args,**kwargs):
  result=original_ac_solve(*args,**kwargs)
  ac_solves.append(dict(iterations=result.iterations,epsilon_v=result.epsilonV))
  if len(ac_solves) in a.ac_residual_checks:
   from warpSPH.modules.artificialCompressible.workingState import workingState
   from warpSPH.modules.artificialCompressible.pressureSmoothing import computePressureSmoothing
   from warpSPH.modules.artificialCompressible.residual import spatialResidual
   problem=args[0]
   view=workingState(problem.state,result.positions,result.velocities,result.pressures)
   view.surfaceIndicators=problem.surface.dilated
   view.acWallRawEdge=problem.surface.rawEdge;view.acWallLambdas=problem.surface.lambdas
   D=computePressureSmoothing(view,problem.config,problem.schemeConfig,problem.adjacency)
   raw_p,raw_v=spatialResidual(view,problem.config,problem.schemeConfig,problem.adjacency,
    problem.k1,problem.k2,D,problem.bodyForce,problem.nu,taper=problem.surface.taper,pressure_step=0.)
   alpha,_,gamma=problem.bdf;_,_,vprev,vprev2=problem.history
   momentum=raw_v-(alpha*(result.velocities-vprev)-gamma*(vprev-vprev2))
   continuity=raw_p/(problem.k1*view.densities)
   inclusion=continuity
   zero_pressure_rows=0
   if problem.schemeConfig.acParams.cavitationProjection=='wall':
    # Explicit diagnostic of the set-valued H(0) graph. The raw H(0)=0
    # representative above is also retained; it need not vanish at contact.
    wall=problem.schemeConfig._fluxbridgeWall
    G=wp.to_torch(wall.batch.values)[:,:2]
    gravity=problem.schemeConfig.gravityConfig
    jump=wall.wm*(result.velocities*G).sum(1)
    if not gravity.active or gravity.magnitude==0 or not any(gravity.direction):jump=2*jump
    low=torch.minimum(continuity,continuity+jump)
    high=torch.maximum(continuity,continuity+jump)
    interval=torch.where(low>0,low,torch.where(high<0,high,torch.zeros_like(low)))
    at_zero=result.pressures==0
    inclusion=torch.where(at_zero,interval,continuity)
    zero_pressure_rows=int(at_zero.sum())
   elif problem.contact.cavity is not None:
    # Fixed point of p=max(p+dtau*rate,0): rate<=0 is allowed at
    # a projected zero row. This is a different model from wall-only H(0).
    at_zero=problem.contact.cavity&(result.pressures==0)
    inclusion=torch.where(at_zero,continuity.clamp_min(0),continuity)
    zero_pressure_rows=int(at_zero.sum())
   ac_residual_checks.append(dict(step=len(ac_solves),continuity_max_s_inverse=float(continuity.abs().max()),
    continuity_inclusion_max_s_inverse=float(inclusion.abs().max()),
    continuity_inclusion_rms_s_inverse=float(inclusion.square().mean().sqrt()),zero_pressure_rows=zero_pressure_rows,
    continuity_rms_s_inverse=float(continuity.square().mean().sqrt()),
    momentum_max_m_s2=float(momentum.norm(dim=1).max()),momentum_rms_m_s2=float(momentum.square().sum(1).mean().sqrt()),
    pressure_min=float(result.pressures.min()),pressure_max=float(result.pressures.max())))
  if a.ac_stop_on_cap and result.iterations>=a.ac_max_pseudo and result.epsilonV>=args[0].schemeConfig.acParams.epsilonV:
   problem=args[0]
   row=dict(step=len(ac_solves),iterations=result.iterations,epsilon_v=result.epsilonV,solves=ac_solves,cfl_tau=problem.schemeConfig.acParams.cflTau,wall_pressure_model='self',residual_checks=ac_residual_checks)
   a.output.with_suffix('.cap.json').write_text(json.dumps(row,indent=2)+'\n')
   torch.save(dict(x=result.positions.detach().cpu(),v=result.velocities.detach().cpu(),p=result.pressures.detach().cpu(),
    initial_x=problem.state.positions.detach().cpu(),initial_v=problem.state.velocities.detach().cpu(),initial_p=problem.state.pressures.detach().cpu(),
    h=problem.state.supports.detach().cpu(),surface=problem.surface.dilated.detach().cpu(),raw=problem.surface.rawEdge.detach().cpu(),
    # Complete real-step input: a later failure can be replayed without
    # rerunning its trajectory or reconstructing BDF increments by subtraction.
    bdf=problem.bdf,history=tuple(t.detach().cpu().clone() for t in problem.history),
    previous_position_step=None if problem.previousPositionStep is None else problem.previousPositionStep.detach().cpu().clone(),
    k1=problem.k1.detach().cpu(),k2=problem.k2.detach().cpu(),nu=problem.nu.detach().cpu(),body=problem.bodyForce.detach().cpu(),
    rho=problem.state.densities.detach().cpu(),m=problem.state.masses.detach().cpu(),kinds=problem.state.kinds.detach().cpu(),
    dtau=problem.dtau,lambdas=problem.surface.lambdas.detach().cpu(),
    taper=None if problem.surface.taper is None else problem.surface.taper.detach().cpu(),
    domain=tuple(t.detach().cpu() for t in problem.schemeConfig.fluxbridgeDomain)),a.output.with_suffix('.cap.pt'))
   raise RuntimeError('Stopped at first unconverged ACSPH step; diagnostic saved to '+str(a.output.with_suffix('.cap.json')))
  if len(ac_solves)%250==0:print(json.dumps(dict(completed_ac_steps=len(ac_solves),iterations=result.iterations,epsilon_v=result.epsilonV)),flush=True)
  return result
 ac_step_module.solveDualTime=measured_ac_solve
if a.scheme.startswith('dfsph'):
 # Record scalars already produced by the solver's convergence checkpoint.
 # No additional device reads, altered stopping policy or tensor retention.
 import importlib
 projection_module=importlib.import_module('warpSPH.modules.dfsph')
 original_solve=projection_module.solveDFSPHProjection
 def measured_solve(*args,**kwargs):
  result=original_solve(*args,**kwargs)
  projection_solves.append(dict(mode=kwargs['mode'],iterations=result.iterations,error=result.error,termination=result.termination))
  return result
 for name in ('warpSPH.schemes.incompressible.dfsph','warpSPH.modules.dfsph.composition'):
  importlib.import_module(name).solveDFSPHProjection=measured_solve
from dataclasses import replace
base_configure=case.configureScheme
def configure(ctx):
 base_configure(ctx)
 ctx.schemeConfig.wallViscosityClosure=a.wall_viscosity
 if is_ac:
  ctx.schemeConfig.shiftProperties.active=a.ac_shift
  ctx.schemeConfig.acParams.maxPseudoIterations=a.ac_max_pseudo
  ctx.schemeConfig.acParams.wallPressureImplicit=not a.ac_disable_wall_pressure_implicit
  if a.ac_cfl_tau is not None:ctx.schemeConfig.acParams.cflTau=a.ac_cfl_tau
  from warpSPH.enumTypes import PressureForceScheme
  ctx.schemeConfig.pressureForceTerm=PressureForceScheme[a.ac_pressure_selector]
  ctx.schemeConfig.acParams.cavitationProjection=a.ac_cavitation
  ctx.schemeConfig.acParams.wallPressureEdgeRelax=a.ac_edge_relax
  ctx.schemeConfig.acParams.isolatedZeroPressure=a.ac_isolated_zero
  ctx.schemeConfig.acParams.wallBounceBack=a.ac_bounce is not None
  ctx.schemeConfig.acParams.wallBounceTarget=a.ac_bounce or 'position'
  ctx.schemeConfig.acParams.wallBounceRamp=a.ac_bounce_ramp
  ctx.schemeConfig.noPenetrationShift=a.ac_no_penetration
  if a.nu is not None:
   ctx.schemeConfig.acParams.nu=a.nu;ctx.schemeConfig.acParams.referenceSoundSpeedForViscosity=None
 from warpSPH.enumTypes import ViscosityTerm
 law=ViscosityTerm.morris1997 if a.viscous_law=='morris' else ViscosityTerm.monaghanGingold
 if is_ac:ctx.schemeConfig.viscousTerm=law
 else:ctx.schemeConfig.diffusionParams.viscousTerm=law
 if a.wall_viscosity=='noslipMoment':ctx.schemeConfig.complementMoments=a.complement_moments
 if not is_delta and not is_ac:
  ctx.schemeConfig.iisph.boundaryRepresentation='analytic'
  ctx.schemeConfig.iisph.boundaryPressure='contactShepard'
  # Existing prepared_fluidMatrix free-surface preset, not outcome tuning.
  ctx.schemeConfig.iisph.relaxationFactor=.25
  for policy in (ctx.schemeConfig.dfsph.density,ctx.schemeConfig.dfsph.divergence):policy.relaxationFactor=.25
case=replace(case,configureScheme=configure)
if a.hydrostatic or a.initial_pressure is not None:
 base_initial=case.initialConditions
 def initial_column(ctx,system):
  base_initial(ctx,system)
  st=system.state
  if a.initial_pressure=='zero':
   st.pressures=torch.zeros_like(st.pressures)
  elif a.initial_pressure=='dam-release':
   from fluxbridge_ac_initial_pressure import dam_release_pressure
   lo=ctx.scratch['interiorDomain'].min
   st.pressures=dam_release_pressure(st.positions,lo,ctx.param('fluidWidth')*ctx.param('W'),
    ctx.param('fillRatio')*ctx.spec.L,ctx.schemeConfig.fluid.restDensity,
    ctx.schemeConfig.gravityConfig.magnitude)
  else:
   # The free surface is the prescribed fill plane, half a cell above the
   # top particle on a centred lattice; a particle centre is not the surface.
   surface=ctx.scratch['interiorDomain'].min[1]+ctx.param('fillRatio')*ctx.spec.L
   st.pressures=ctx.schemeConfig.fluid.restDensity*ctx.schemeConfig.gravityConfig.magnitude*(surface-st.positions[:,1]).clamp_min(0)
 case=replace(case,initialConditions=initial_column)
contact_checks=dict(samples=0,max_scaled_error=0.,support_mismatches=0)
if a.ac_contacts:
 if not is_ac:raise ValueError('--ac-contacts requires artificialCompressible')
 contact_diagnostics=case.diagnostics
 def checked_contacts(ctx,system):
  row=contact_diagnostics(ctx,system)
  from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
  wall=resolveFluxBridgeWall(system.state,ctx.config,ctx.schemeConfig,acsph_contacts=True)
  got=wall.contact_geometry(system.state)
  # Explicit diagnostic reference/readback, never part of numerical stepping.
  x=system.state.positions.detach().cpu().double()
  lo,hi=[v.detach().cpu().double() for v in ctx.schemeConfig.fluxbridgeDomain]
  lo=lo-ctx.schemeConfig.fluxbridgeOffset;hi=hi+ctx.schemeConfig.fluxbridgeOffset
  projected=torch.minimum(hi,torch.maximum(lo,x));radius=(x-projected).norm(dim=1)
  inside=((x>=lo)&(x<=hi)).all(1)
  planes=torch.stack((x[:,1]-lo[1],hi[0]-x[:,0],hi[1]-x[:,1],x[:,0]-lo[0]),1)
  distance=torch.where(inside,planes.min(1).values,-radius)
  error=float(((got['distance'].cpu().double()-distance).abs()/(1+distance.abs())).max())
  feature=got['feature'].cpu().long()
  # Validate the chosen closest face, including the medial-axis ambiguity.
  plane_error=(planes.gather(1,feature[:,None])[:,0]-distance).abs()
  error=max(error,float(torch.where(inside,plane_error/(1+distance.abs()),torch.zeros_like(distance)).max()))
  axis=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.],[1.,0.,0.]],dtype=torch.float64)
  normal=torch.cat(((projected-x)/radius.clamp_min(1e-100)[:,None],torch.zeros((len(x),1))),1)
  normal=torch.where(inside[:,None],axis[feature],normal)
  error=max(error,float(((got['normal'].cpu().double()-normal).abs()/(1+normal.abs())).max()))
  mismatch=int((got['solid_support'].cpu()!=(distance<system.state.supports.cpu().double())).sum())
  assert error<(1e-5 if a.precision=='float32' else 1e-10) and mismatch==0
  contact_checks['samples']+=len(x);contact_checks['max_scaled_error']=max(contact_checks['max_scaled_error'],error)
  contact_checks['support_mismatches']+=mismatch
  return row
 case=replace(case,diagnostics=checked_contacts)
frames=[]
if a.frame_every:
 from dataclasses import replace
 original=case.diagnostics
 observations=[0]
 def diagnostics(ctx,system):
  row=original(ctx,system)
  i=observations[0];observations[0]+=1
  if i%a.frame_every==0 or i==a.steps:
   state=system.state
   frames.append(dict(step=i,x=state.positions.detach().cpu().clone(),v=state.velocities.detach().cpu().clone(),rho=state.densities.detach().cpu().clone(),m=state.masses.detach().cpu().clone()))
  return row
 case=replace(case,diagnostics=diagnostics)
spec=CaseSpec(caseName=case.name,scheme=a.scheme,params={**case.params,'wallRepresentation':a.representation,'wallBC':a.wall_bc,'shifting':is_delta or a.ac_shift,**({'fluidWidth':1.} if a.hydrostatic else {}),'calibratedLattice':not is_delta and not is_ac,**({'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5'} if is_ac else {}),**({'inviscid':False,'nu':a.nu} if a.nu is not None else {})})
spec=spec.merged(**case.defaults).merged(nx=a.nx,nSteps=a.steps,dt=a.dt,adaptiveDt=False,precision=a.precision,device=a.device,integrationScheme='rungeKutta4' if is_delta else 'forwardEuler' if is_ac else 'semiImplicitEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
t=time.perf_counter();result=run(case,spec);elapsed=time.perf_counter()-t
st=result.state.state;mask=st.kinds==0
# Explicit diagnostic readback, outside production stepping.
x=st.positions[mask].detach().cpu();v=st.velocities[mask].detach().cpu();rho=st.densities[mask].detach().cpu();m=st.masses[mask].detach().cpu()
metrics=dict(n=len(x),vmax=float(v.norm(dim=1).max()),kinetic_energy=float((.5*m*v.square().sum(1)).sum()),rho_min=float(rho.min()),rho_max=float(rho.max()),front=float(x[:,0].max()),height=float(x[:,1].max()),nPenetrating_max=float(result.series('nPenetrating').max()),maxPenetration=float(result.series('maxPenetrationDx').max()))
roots=[str(Path(__import__(name).__file__).resolve().parents[2]) for name in ('warpSPH','warpSPHBoundaries','warpSPHCore','warpSPHIntegrators')]
provenance={}
for root in roots:
 files={str(q.relative_to(root)):hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(Path(root,'src').rglob('*.py'))}
 provenance[root]=dict(files=files)
 if Path(root,'.git').exists():provenance[root].update(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),status=subprocess.check_output(['git','status','--short'],cwd=root,text=True))
boundary_memory=None
wall=getattr(result.ctx.schemeConfig,'_fluxbridgeWall',None)
if wall is not None:
 wall.batch.check()  # explicit status readback outside stepping
 from fluxbridge_memory import retained_bytes
 arrays=tuple(getattr(wall,name,None) for name in ('edges','q','near_wp','distance','normal','feature','solid_support','axes','halves','area','use_cone','raw_surface','coverage_failure','outputs'))
 boundary_memory=dict(retained_bytes=retained_bytes(wall.batch,wall.slots,*arrays,device=wall.device),
  integral_components=wall.batch.values.shape[1],analytic_workspace_bytes=wall.batch.work_storage.capacity,
  pair_results_bytes=wall.batch.pairs.capacity,query_integrals_bytes=wall.batch.values.capacity,
  physical_outputs_bytes=sum(v.capacity for v in wall.outputs.values())+sum(getattr(getattr(wall,name,None),'capacity',0) for name in ('near_wp','distance','normal','feature','solid_support','axes','halves','area','use_cone','raw_surface','coverage_failure')))
step_times=sorted(float(row['stepTime_ms']) for row in result.trajectory[6:])
timing=dict(median_step_ms=step_times[len(step_times)//2],mean_step_ms=sum(step_times)/len(step_times)) if step_times else {}
report=dict(unqualified_wall_policy_comparison=a.compare_unqualified_wall_policy,ac_edge_relax=a.ac_edge_relax,ac_pressure_selector=a.ac_pressure_selector,unqualified_selector_comparison=a.compare_unqualified_selector,
 ac_cavitation=a.ac_cavitation,ac_isolated_zero=a.ac_isolated_zero,ac_bounce=a.ac_bounce,
 ac_bounce_ramp=a.ac_bounce_ramp,ac_no_penetration=a.ac_no_penetration,scheme=a.scheme,ac_shift=a.ac_shift,hydrostatic=a.hydrostatic,initial_pressure=a.initial_pressure or ('hydrostatic' if a.hydrostatic else 'zero'),contact_checks=contact_checks if a.ac_contacts else None,ac_solves=ac_solves,ac_residual_checks=ac_residual_checks,ac_wall_pressure_implicit=not a.ac_disable_wall_pressure_implicit,ac_max_pseudo=a.ac_max_pseudo if is_ac else None,ac_epsilon_v=result.ctx.schemeConfig.acParams.epsilonV if is_ac else None,ac_cfl_tau=result.ctx.schemeConfig.acParams.cflTau if is_ac else None,ac_wall_pressure_model='self',ac_stop_on_cap=a.ac_stop_on_cap,freeze_diffusion=bool(getattr(result.ctx.schemeConfig,'freezeDiffusionAcrossStages',False)),sun2017_eq7_shift=bool(getattr(result.ctx.schemeConfig.shiftProperties,'sun2017Eq7Shift',False)),projection_solves=projection_solves,wall_viscosity=a.wall_viscosity,viscous_law=a.viscous_law,wall_bc=a.wall_bc,complement_moments=a.complement_moments,nu=a.nu,dt=a.dt,boundary_memory=boundary_memory,timing=timing,representation=a.representation,precision=a.precision,device=a.device,nx=a.nx,requested_steps=a.steps,cpu_threads=a.cpu_threads,steps=result.nSteps,diverged=result.diverged,stop_reason=result.stopReason,elapsed_seconds=elapsed,run_wall_seconds=result.wallTime,metrics=metrics,trajectory=result.trajectory,provenance=provenance,boundary_loaded=__import__('warpSPHBoundaries').__file__,core_loaded=__import__('warpSPHCore').__file__)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,default=str)+'\n')
torch.save(dict(x=x,v=v,rho=rho,m=m,p=st.pressures[mask].detach().cpu()),a.output.with_suffix('.pt'))
if frames:torch.save(frames,a.output.with_suffix('.frames.pt'))
print(json.dumps({k:report[k] for k in ('steps','diverged','elapsed_seconds','metrics')},indent=2),flush=True)
if report['diverged'] or result.nSteps!=a.steps:raise RuntimeError('Simulation did not finish')
