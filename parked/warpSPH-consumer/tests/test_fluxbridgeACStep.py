"""Canonical ACSPH step integration, stage lifetimes and selected precision."""
from dataclasses import replace
import pytest
import torch
import warp as wp


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_full_unshifted_ac_step_and_resident_iteration(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPH.modules.artificialCompressible.dualTime import iterate,makeDualTimeProblem,bdfHistory
    from warpSPH.modules.artificialCompressible import acParameters,detectSurface,contactMasks,makeWallBounce,bodyForces
    from warpSPH.modules.artificialCompressible.pressureSmoothing import computePressureSmoothing
    importAll();case=getCase('dambreak')
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    spec=CaseSpec(caseName=case.name,scheme='artificialCompressible',params={**case.params,
        'wallRepresentation':'fluxbridge','shifting':False,
        'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5'})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=3,dt=.0005,adaptiveDt=False,precision=precision,device=device,
        integrationScheme='forwardEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
    torch.set_num_threads(1);result=run(case,spec)
    assert result.nSteps==3 and not result.diverged
    system=result.state;st=system.state;cfg=result.ctx.config;sc=result.ctx.schemeConfig
    assert system.positionLow is None
    assert torch.equal(st.densities,torch.ones_like(st.densities)*sc.fluid.restDensity)
    assert result.series('nPenetrating').max()==0
    assert torch.isfinite(st.pressures).all() and torch.isfinite(st.velocities).all()
    wall=sc._fluxbridgeWall
    assert wall.acsph_step and wall.evaluator.values.shape==(128,12)
    assert 'power5_gradient' not in wall.evaluator.terms
    # Contacts must be declared when the wall is prepared.
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
    from warpSPH.modules.artificialCompressible.workingState import workingState
    assert not hasattr(wall,'contact_views') and not wall.has_contact
    with pytest.raises(ValueError,match='not requested'):
        resolveFluxBridgeWall(st,cfg,sc,acsph_contacts=True)
    assert wall is sc._fluxbridgeWall
    wall.update(st)
    adj=system.adjacency
    dtau,beta,k1,k2,nu=acParameters(st,cfg,sc,.0005)
    surface=detectSurface(st,cfg,sc,adj)
    body,wallbody=bodyForces(system,.0005,cfg,sc,adj)
    problem=makeDualTimeProblem(st,cfg,sc,adj,dtau=dtau,k1=k1,k2=k2,nu=nu,
        bdf=system.bdfCoefficients(.0005)[:3],history=bdfHistory(system,st),bodyForce=body,
        wallBodyForce=wallbody,surface=surface,contact=contactMasks(st,cfg,sc,adj,surface),
        bounce=makeWallBounce(st,adj,cfg,sc.acParams))
    x,v,p,eps=iterate(problem,st.positions,st.velocities,st.pressures)
    assert eps.dtype==st.positions.dtype and eps.device==st.positions.device
    # Same complete numerical iteration: no material readback/casts or sampled
    # ghost closure; host convergence checkpoints are outside this action.
    x,v,p,eps=iterate(problem,st.positions,st.velocities,st.pressures)
    assert torch.isfinite(x).all() and torch.isfinite(v).all() and torch.isfinite(p).all()
    stage=workingState(st,x,v,p)
    wall.update(stage)
    from copy import copy
    diagnostics = copy(sc)
    diagnostics._fluxbridgeWall = None
    contact_wall = resolveFluxBridgeWall(stage,cfg,diagnostics,acsph_contacts=True)
    contacts = contact_wall.contact_geometry(stage)
    contact_wall.check()
    edges=wp.to_torch(sc.fluxbridgeBodies[0].geometry.elements).cpu().double()
    lo,hi=edges.amin((0,1)),edges.amax((0,1))
    q=x.cpu().double()
    expected=torch.stack((q[:,1]-lo[1],hi[0]-q[:,0],hi[1]-q[:,1],q[:,0]-lo[0]),1).min(1).values
    budget=1e-5 if precision=='float32' else 1e-10
    assert ((contacts['distance'].cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    assert torch.equal(contacts['solid_support'].cpu(),expected<stage.supports.cpu().double())
    # Pressure smoothing is a live scalar field distinct from the pressure-rate
    # output, so RK residual writes cannot corrupt frozen diffusion.
    wall.update(st)
    D=computePressureSmoothing(st,cfg,sc,adj).clone()
    assert wall.outputs['pressure_smoothing'].ptr!=wall.outputs['pressure_rate'].ptr
    from warpSPH.modules.artificialCompressible.residual import spatialResidual
    spatialResidual(st,cfg,sc,adj,k1,k2,wall.output_views['pressure_smoothing'],body,nu)
    assert torch.equal(D,wall.output_views['pressure_smoothing'])
    wall.check()


@pytest.mark.parametrize('option,value',[('k3',1.),('useTildeVAdvection',True),('shiftInsidePseudoLoop',True)])
def test_canonical_step_preserves_unimplemented_model_guards(option,value):
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.schemes.incompressible.artificialCompressible import artificialCompressible_step
    sc=ArtificialCompressibleSPHConfig();sc.fluxbridgeBodies=object()
    setattr(sc.acParams,option,value)
    with pytest.raises(NotImplementedError):artificialCompressible_step(None,.001,None,sc)



def ac_fixture(device,field):
    """64-particle unit-square AC state with fixed FluxBridge tank walls."""
    from types import SimpleNamespace as NS
    from warpSPHCore import KernelFunctions,SupportScheme,buildVerletList
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    dtype=get_torch_precision();f=lambda v:torch.tensor(v,dtype=dtype,device=device)
    index=torch.arange(64,dtype=dtype,device=device)
    x=torch.stack(((index%8+.5)/8,(index//8+.5)/8),1)
    p=2.-2*x[:,1]
    if field=='quadratic':p=p+.13*x[:,0]**2+.07*x[:,0]*x[:,1]
    st=NS(positions=x,supports=torch.full((64,),.5,dtype=dtype,device=device),pressures=p,
        velocities=torch.zeros_like(x),densities=torch.full_like(p,2.),masses=torch.full_like(p,2/64),kinds=torch.zeros(64,dtype=torch.int32,device=device))
    cfg=NS(kernel=KernelFunctions.Wendland2,dim=2,dx=.125,domain=NS(dim=2,min=f([-.5,-.5]),max=f([1.5,1.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.;sc.gravityConfig.active=True;sc.gravityConfig.direction=[0.,-1.];sc.gravityConfig.magnitude=1.
    from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer
    sc.fluxbridgeBodies=(rectangleContainer(f([0.,0.]),f([1.,1.])),)
    return st,cfg,sc,buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)


def test_disabled_surface_detection_retains_no_surface_requests_or_buffers():
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
    st,cfg,sc,adj=ac_fixture('cpu','hydrostatic')
    sc._fluxbridgeACStep=True;sc.surfaceDetectionConfig.active=False
    wall=resolveFluxBridgeWall(st,cfg,sc)
    assert wall.evaluator.values.shape==(64,9)
    assert set(wall.outputs)=={'pressure_rate','ac_momentum','pressure_smoothing'}
    assert not hasattr(wall,'axes') and not hasattr(wall,'near_wp')


def test_unqualified_surface_detector_does_not_silently_select_barecasco():
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme
    from warpSPH.modules.artificialCompressible.fluxbridgeStep import validate
    sc=ArtificialCompressibleSPHConfig();sc.surfaceDetectionConfig.active=True
    sc.surfaceDetectionConfig.scheme=SurfaceDetectionScheme.ColorField
    with pytest.raises(NotImplementedError,match='Barecasco'):validate(sc)
