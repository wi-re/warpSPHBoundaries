"""Actual surface-aware pair selectors, independent wall and fluid references."""
import math
import pytest
import torch
from test_fluxbridgeACSPH import fixture
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.modules.artificialCompressible.residual import spatialResidual


def pair_weight(term,pi,pj,rhoi,rhoj,mask):
    if term==PressureForceScheme.conservative:return pj-pi
    if term==PressureForceScheme.nonConservative:return pj+pi
    if term==PressureForceScheme.Antuono:return pj+pi if pi>=0 or mask==1 else pj-pi
    if term==PressureForceScheme.i:return pi
    if term==PressureForceScheme.j:return pj
    if term==PressureForceScheme.symmetric:return (pj/rhoj**2+pi/rhoi**2)*rhoj
    raise AssertionError(term)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('ramp',[0.,.5,1.])
def test_contact_face_bounce_and_no_penetration_corner_laws(device,ramp):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wallClosure import makeWallBounce,bounceVelocities
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,*_=fixture(device,precision)
    st.positions.copy_(st.positions.new_tensor([[.01,.012],[.01,.012],[1.,.018],[.02,1.],[1.99,1.99],[-.01,.01],[1.,1.]]))
    st.velocities.copy_(st.velocities.new_tensor([[-.3,.4],[.3,-.4],[.2,-.6],[-.4,.1],[.3,.4],[-.2,-.3],[.2,.1]]))
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    sc.acParams.wallBounceBack=True;sc.acParams.wallBounceRamp=ramp;sc.acParams.wallBounceDistance=.25
    bounce=makeWallBounce(st,None,cfg,sc.acParams,sc)
    def reference(is_bounce):
        x=st.positions.cpu().double();v=st.velocities.cpu().double();out=v.clone() if is_bounce else torch.zeros_like(v)
        for i in range(len(x)):
            for d,n in ((x[i,1],[0.,1.]),(2-x[i,0],[-1.,0.]),(2-x[i,1],[0.,-1.]),(x[i,0],[1.,0.])):
                normal=torch.tensor(n,dtype=torch.float64);vn=float(v[i]@normal);factor=0.
                if is_bounce:
                    if abs(float(d))<.25*cfg.dx:
                        factor=2.
                        if ramp:
                            t=min(1.,max(0.,(abs(float(d))-(1-ramp)*.25*cfg.dx)/(ramp*.25*cfg.dx)))
                            factor*=1-t**3*(10-15*t+6*t*t)
                elif d<.25*cfg.dx and d<float(st.supports[i]):
                    factor=3-4*min(1.,max(.25,.5+float(d)/cfg.dx))
                if vn<0:out[i]-=factor*vn*normal
        return out
    for phase in range(2):
        expected_bounce,expected_impulse=reference(True),reference(False)
        bounceVelocities(bounce,st.positions,st.velocities);wall.impulse(st,cfg.dx)
        actual_bounce=bounceVelocities(bounce,st.positions,st.velocities)
        actual_impulse=wall.impulse(st,cfg.dx)
        for actual,expected in ((actual_bounce,expected_bounce),(actual_impulse,expected_impulse)):
            assert ((actual.cpu().double()-expected).abs()/(1+expected.abs())).max()<(1e-5 if precision=='float32' else 1e-10)
        st.positions.add_(st.positions.new_tensor([.001,-.002]));st.velocities.neg_()
    assert not hasattr(wall,'contact_views')  # face law retains no contact pack


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('mode',['off','contact','vicinity','fluid'])
def test_contact_projection_and_isolation_account_for_solid_support(device,mode):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from types import SimpleNamespace as NS
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.wallClosure import contactMasks,projectPressure
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,*_=fixture(device,precision)
    sc.acParams.cavitationProjection=mode;sc.acParams.isolatedZeroPressure=True
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    surface=NS(dilated=torch.tensor([1,0,0,0,0,1,0],device=device,dtype=torch.bool))
    masks=contactMasks(st,cfg,sc,adj,surface)
    wall=sc._fluxbridgeWall
    masks=contactMasks(st,cfg,sc,adj,surface);actual=projectPressure(masks,st.pressures)
    x=st.positions.cpu().double();h=st.supports.cpu().double()
    covered=torch.stack((x[:,0],x[:,1],2-x[:,0],2-x[:,1]),1).min(1).values<h
    neighbors=(torch.cdist(x,x)>0)&(torch.cdist(x,x)<h[:,None])
    isolated=~neighbors.any(1)&~covered
    cavity=None if mode=='off' else covered if mode=='contact' else surface.dilated.cpu()|isolated if mode=='vicinity' else torch.ones(len(x),dtype=torch.bool)
    expected=st.pressures.cpu().clone()
    if cavity is not None:expected[cavity]=expected[cavity].clamp_min(0)
    expected[isolated]=0
    assert torch.equal(masks.isolated.cpu(),isolated)
    if cavity is not None:assert torch.equal(masks.cavity.cpu(),cavity)
    assert torch.equal(actual.cpu(),expected)
    assert wall.evaluator.values.shape==(7,2)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('bc',['freeSlip','noSlip'])
def test_pressure_selectors_and_contact_policies_complete_pseudo_time_steps(device,bc):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import importlib
    from dataclasses import replace
    from unittest.mock import patch
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    importAll();case=getCase('dambreak');base=case.configureScheme
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    module=importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible');solve=module.solveDualTime
    # Selector coverage is separate from policy coverage. Every row executes
    # complete converged pseudo-time solves; no fixed iteration shortcut.
    rows=[(t,'off',False,None,0.,False,'off') for t in PressureForceScheme if t not in (PressureForceScheme.i,PressureForceScheme.conservative)]
    if bc=='freeSlip':
        rows += [(PressureForceScheme.nonConservative,m,True,None,0.,False,'off') for m in ('contact','vicinity','fluid')]
        rows += [(PressureForceScheme.nonConservative,'off',False,t,r,False,'off') for t in ('position','stage','both') for r in (0.,.5)]
        rows += [(PressureForceScheme.nonConservative,'off',False,None,0.,True,'off')]
        rows += [(PressureForceScheme.nonConservative,'off',False,None,0.,False,m) for m in ('zero','lambda')]
    for term,mode,isolated,target,ramp,nopen,edge in rows:
        solves=[]
        def measured(*args,**kwargs):
            result=solve(*args,**kwargs);solves.append((result.iterations,result.epsilonV));return result
        def configure(ctx):
            base(ctx);sc=ctx.schemeConfig
            sc.pressureForceTerm=term;sc.fluxbridgeWallBC=bc;sc.noPenetrationShift=nopen
            sc.acParams.maxPseudoIterations=400;sc.acParams.cavitationProjection=mode;sc.acParams.isolatedZeroPressure=isolated
            sc.acParams.wallPressureEdgeRelax=edge
            sc.acParams.wallBounceBack=target is not None;sc.acParams.wallBounceTarget=target or 'position';sc.acParams.wallBounceRamp=ramp
        current=replace(case,configureScheme=configure)
        spec=CaseSpec(caseName=case.name,scheme='artificialCompressible',params={**case.params,
            'wallRepresentation':'fluxbridge','shifting':False,
            'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5','wallBC':bc})
        spec=spec.merged(**case.defaults).merged(nx=24,nSteps=3,dt=.0005,adaptiveDt=False,precision=precision,device=device,
            integrationScheme='forwardEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
        torch.set_num_threads(1)
        with patch.object(module,'solveDualTime',measured):result=run(current,spec)
        assert result.nSteps==3 and not result.diverged,(term,mode,target,ramp,nopen)
        assert len(solves)==3 and max(e for _,e in solves)<=-6,(term,mode,target,ramp,nopen,solves)
        assert all(i<400 for i,_ in solves)
        st=result.state.state
        assert torch.isfinite(st.pressures).all() and torch.isfinite(st.velocities).all()
        print({'device':device,'precision':precision,'selector':term.name,'bc':bc,'projection':mode,
               'bounce':target,'ramp':ramp,'noPenetration':nopen,'edge_relax':edge,'solves':solves})



@pytest.mark.parametrize('term',[PressureForceScheme.i,PressureForceScheme.conservative])
def test_failed_standalone_selectors_reject_before_device_preparation(term):
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible.fluxbridgeStep import validate
    sc=ArtificialCompressibleSPHConfig();sc.pressureForceTerm=term
    with pytest.raises(NotImplementedError,match='standalone pressure model'):validate(sc)


def test_wall_only_impact_iteration_rejects_both_local_source_controls():
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPH.modules.artificialCompressible.fluxbridgeStep import validate
    sc=ArtificialCompressibleSPHConfig();sc.acParams.cavitationProjection='wall'
    for implicit in (False,True):
        sc.acParams.wallPressureImplicit=implicit
        with pytest.raises(NotImplementedError,match='qualified wall-only impact iteration'):validate(sc)
        assert sc.acParams.cavitationProjection=='wall'


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_unilateral_zero_gravity_work_identity_and_zero_pressure_active_set(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.artificialCompressible.residual import pressureEvolution
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,div,k1,k2,D,_=fixture(device,precision)
    sc.acParams.cavitationProjection='wall';sc.gravityConfig.active=False
    st.pressures.copy_(st.pressures.new_tensor([-.2,0.,.3,-.4,.5,0.,.8]))
    one=torch.ones_like(D);zero=torch.zeros_like(D);zeroV=torch.zeros_like(st.velocities)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    force=wall.momentum(st,zero,zeroV,zeroV,zeroV).clone()
    rate=pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero).clone()
    work=(st.velocities*force).sum(1)+st.pressures*rate/st.densities.square()
    budget=1e-5 if precision=='float32' else 1e-10
    assert float(work.abs().max())<budget
    assert bool((rate[st.pressures<=0]==0).all())
    pointer=wall.outputs['pressure_rate'].ptr
    st.pressures.neg_()
    pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero)
    rate=pressureEvolution(st,cfg,sc,None,one,zero,zero,divergence=zero)
    assert bool((rate[st.pressures<=0]==0).all())
    assert wall.outputs['pressure_rate'].ptr==pointer


def test_wall_pressure_implicit_configuration_roundtrip_and_static_guard():
    from warpSPH.configurations.artificialCompressible import ArtificialCompressibilityParams,_acParamsToDict,_dictToAcParams
    for enabled in (False,True):
        p=ArtificialCompressibilityParams(wallPressureImplicit=enabled)
        assert _dictToAcParams(_acParamsToDict(p)).wallPressureImplicit is enabled
    assert _dictToAcParams({}).wallPressureImplicit is True
    p=ArtificialCompressibilityParams();p.wallPressureImplicit=torch.tensor(True)
    with pytest.raises(TypeError,match='Python bool'):p.validate()


def test_wall_pressure_implicit_loader_does_not_coerce_device_values():
    from warpSPH.configurations.artificialCompressible import _dictToAcParams
    p=_dictToAcParams({'wallPressureImplicit':torch.tensor(True)})
    with pytest.raises(TypeError,match='Python bool'):p.validate()
