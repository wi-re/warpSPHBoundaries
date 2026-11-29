"""Independent physical-closure checks for the first canonical delta+ wall consumer."""
from types import SimpleNamespace
import math
import pytest
import torch
import warp as wp
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import _kernels, resolveFluxBridgeWall
from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer


def _view(array):
    # Explicit independent-oracle view; no runtime dependency on this adapter.
    return torch.from_dlpack(wp.to_dlpack(array))


def _terms(wall):
    return {name: _view(wall.evaluator[name]).double() for name in wall.evaluator.terms}

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('closure',['mirror','alphaMirror'])
@pytest.mark.parametrize('inviscid',[True,False])
def test_physical_closures_and_resident_updates(device,precision,closure,inviscid):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    dtype=getattr(torch,precision);real=getattr(wp,precision)
    from warpSPHCore import KernelFunctions
    from warpSPH.configurations.moduleConfigurations.gravity import GravityType
    f=lambda x:torch.tensor(x,dtype=dtype,device=device)
    state=SimpleNamespace(positions=f([[-.8,-.7],[-.9,0.],[-.4,-.85],[0.,0.]]),supports=f([.4]*4),
        masses=f([.01]*4),densities=f([1.,.97,1.02,1.]),velocities=f([[-.3,-.5],[.1,-.2],[.2,-.7],[.3,.4]]))
    config=SimpleNamespace(domain=SimpleNamespace(min=f([-1.5,-1.5]),max=f([1.5,1.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)),dx=.1,kernel=KernelFunctions.Wendland2)
    scheme=SimpleNamespace(fluxbridgeBodies=(rectangleContainer(f([-1.,-1.]),f([1.,1.])),),fluid=SimpleNamespace(restDensity=1.,fixedSoundSpeed=10.),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3),gravityConfig=SimpleNamespace(active=True,type=GravityType.Directional,direction=[0.,-1.],magnitude=9.81),
        diffusionParams=SimpleNamespace(inviscid=inviscid,inviscidAlpha=.01,viscidNu=.017),analyticWallMass=.93,wallViscosityClosure=closure)
    p=f([.3,-.02,.04,0.]);switch=f([1.,-1.,1.,1.])
    state.kinds=torch.zeros(4,dtype=torch.int32,device=device)
    scheme.iisph=SimpleNamespace(boundaryPressure='contactShepard')
    wall=resolveFluxBridgeWall(state,config,scheme)
    scheme._fluxbridgeWall=None
    wall=resolveFluxBridgeWall(state,config,scheme)
    # Independent ordinary tensor equations run outside the guarded production action.
    T=_terms(wall);h=state.supports.double();rho=state.densities.double();v=state.velocities.double();mu=scheme.analyticWallMass
    G=mu*T['gradient'];A=-9.81*mu*T['first_moment_gradient'][:,2:4];pp=p.double().clamp_min(0)
    q=(A*G).sum(1)/(G*G).sum(1).clamp_min((1e-5*mu/h).square());A=A-torch.where(q<0,(q+pp).clamp_max(0),0)[:,None]*G
    expectedPressure=-((pp+switch.double()*p.double())[:,None]*G+A)/rho[:,None]
    expectedContinuity=2*rho*(v*G).sum(1)
    n=_view(wall.normal)[:,:2].double();vn=(v*n).sum(1).clamp_max(0)
    factor=.01*10*h/2.8213846683502197/8 if inviscid else torch.full_like(h,.017)
    if closure=='mirror':
        expectedViscosity=(-2*factor*mu*(T['hessian'][:,0]+T['hessian'][:,2])/rho*vn)[:,None]*n
    if closure=='alphaMirror':
        factor=.01*10*h/2.8213846683502197 if inviscid else torch.full_like(h,8*.017)
        alpha=T['alpha_viscosity']
        ax=alpha[:,0]*n[:,0]+alpha[:,1]*n[:,1]
        ay=alpha[:,1]*n[:,0]+alpha[:,2]*n[:,1]
        expectedViscosity=(2*mu*factor*vn/rho)[:,None]*torch.stack((ax,ay),dim=1)
        assert (v*expectedViscosity).sum(1).max()<=1e-9
    q0=(state.masses.double()).sqrt()/1.897367/h;w0=7/(math.pi*h*h)*(1-q0).pow(4)*(1+4*q0)
    expectedShift=(.25/rho)[:,None]*(G+mu*.25/w0.pow(4)[:,None]*T['power5_gradient']/5)
    def action():
        w=resolveFluxBridgeWall(state,config,scheme)
        w.density(1.)
        w.gradient(mu)
        w.continuity(state.densities,state.velocities)
        w.pressure(p,switch,state.densities)
        w.viscosity(state,True)
        w.shift(state,.25)
        w.impulse(state,.1)
    action()
    action()
    for name,expected in [('density',mu*T['occupancy']),('gradient',G),('continuity',expectedContinuity),('pressure',expectedPressure),('viscosity',expectedViscosity),('shift',expectedShift)]:
        got=wall.output_views[name].double()
        assert ((got-expected).abs()/(1+expected.abs())).max() < (1e-5 if precision=='float32' else 1e-10),name
    d=_view(wall.distance).double()
    contact=state.positions.double()-d[:,None]*n
    gravity=f([[0.,-9.81]]*4)
    offset=((state.positions.double()-contact)*gravity.double()).sum(1)
    expectedGravity=9.81*mu*T['first_moment_gradient'][:,2:4]-offset[:,None]*G
    def projection():
        point,failure=wall.contacts(state)
        wall.pressure_gravity(state,point,gravity,mu)
    projection()
    projection()
    for name,expected in [('contacts',contact),('pressure_gravity',expectedGravity)]:
        assert ((wall.output_views[name].double()-expected).abs()/(1+expected.abs())).max()<(1e-5 if precision=='float32' else 1e-10),name
    # The complete pressure wrapper must reuse its physical result even for
    # the disabled-gravity branch, without allocating an unused zero tensor.
    from warpSPH.modules.iisph.boundaryPressureAcceleration import computeIISPHBoundaryPressureAcceleration
    def disabled_gravity():
        return computeIISPHBoundaryPressureAcceleration(state,config,None,state.masses,G,
            wall,wall.output_views['contacts'],gravity,contactGravity=False,massFactor=mu)
    disabled_gravity()
    zero=disabled_gravity()
    assert zero.data_ptr()==wall.output_views['pressure_gravity'].data_ptr()
    assert torch.count_nonzero(zero)==0
    pointers={k:v.ptr for k,v in wall.outputs.items()}
    previous=_view(wall.evaluator.values).clone();state.positions.add_(f([.02,-.01]));state.velocities.neg_()
    # An in-place particle write is followed by an explicit wall update.
    wall.update(state)
    action()
    assert not torch.equal(previous,_view(wall.evaluator.values))
    assert pointers=={k:v.ptr for k,v in wall.outputs.items()}
    wall.check()

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_complete_delta_plus_steps_use_canonical_wall(device):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPHCore.type_config import get_torch_precision
    torch.set_num_threads(1)
    importAll();case=getCase('dambreak')
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    spec=CaseSpec(caseName=case.name,scheme=case.scheme,params={**case.params,'wallRepresentation':'fluxbridge','shifting':True})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=2,dt=.0005,adaptiveDt=False,precision=precision,device=device,
        integrationScheme='rungeKutta4',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
    result=run(case,spec)
    assert result.nSteps==2 and not result.diverged
    assert result.ctx.schemeConfig.boundaryProvider is None
    assert result.ctx.schemeConfig.shiftProperties.active
    wall=result.ctx.schemeConfig._fluxbridgeWall
    assert isinstance(wall,FluxBridgeWall)
    wall.check()
    assert result.state.state.positions.shape==(128,2)
    assert result.series('nPenetrating').max()==0
    # Frozen complete 8e03502 analytic-wall run, same 128-particle C2/RK4 case.
    speed=result.state.state.velocities.norm(dim=1).max().item()
    assert abs(speed-.010055510327219963)<2e-6


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_wall_covariance_pseudoinverse(device,precision):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    k=_kernels(precision);dtype=getattr(torch,precision)
    # Interior, ordinary anisotropy and rank loss at a free surface.
    fluid=torch.tensor([[[1.,.2],[.2,.8]],[[1.,0.],[0.,0.]],[[0.,0.],[0.,0.]],[[.3,-.1],[-.1,.9]]],dtype=dtype,device=device)
    values=k.Terms();values.first_moment_gradient=wp.zeros((4,4),dtype=k.real,device=device)
    lam=wp.empty(4,dtype=k.real,device=device);L=wp.empty((4,2,2),dtype=k.real,device=device)
    from contextlib import nullcontext
    scope=wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())) if device.startswith('cuda') else nullcontext()
    with scope:
        def action(): wp.launch(k.pinv,4,[wp.from_torch(fluid),values,k.real(.93),lam,L],device=device)
        action()
        action()
    oracle=torch.linalg.pinv(fluid.double(),hermitian=True)
    assert (_view(L).double()-oracle).abs().max()<(1e-5 if precision=='float32' else 1e-10)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_complete_iisph_steps_use_canonical_viscosity(device):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    from dataclasses import replace
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPHCore.type_config import get_torch_precision
    torch.set_num_threads(1)
    importAll();case=getCase('dambreak');original=case.configureScheme
    def configure(ctx):
        original(ctx)
        sc=ctx.schemeConfig
        # The incompressible consumer defaults to its actual tensor law.
        sc.iisph.boundaryPressure='contactShepard'
        sc.iisph.relaxationFactor=.25
    case=replace(case,configureScheme=configure)
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    spec=CaseSpec(caseName=case.name,scheme='iisph',params={**case.params,'wallRepresentation':'fluxbridge',
        'shifting':False,'inviscid':False,'nu':.01})
    spec=spec.merged(**case.defaults).merged(nx=48,nSteps=2,dt=.001,adaptiveDt=False,precision=precision,device=device,
        integrationScheme='semiImplicitEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
    result=run(case,spec);wall=result.ctx.schemeConfig._fluxbridgeWall
    assert result.nSteps==2 and not result.diverged and isinstance(wall,FluxBridgeWall)
    assert result.ctx.schemeConfig.boundaryProvider is None
    assert wall.alpha_viscosity and wall.contact_pressure
    lo, hi = result.ctx.scratch['initialWallCalibration']['effectiveBounds']
    corners = torch.stack((lo, torch.stack((hi[0], lo[1])), hi, torch.stack((lo[0], hi[1]))))
    expected_edges = torch.stack((corners, corners.roll(-1, dims=0)), dim=1)
    torch.testing.assert_close(wp.to_torch(wall.bodies.groups[0].geometry.elements), expected_edges, rtol=0, atol=0)
    assert wall.evaluator.terms==('occupancy','gradient','first_moment_gradient','alpha_viscosity')
    assert result.series('nPenetrating').max()==0
    assert torch.isfinite(result.state.state.velocities).all()
    wall.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('scheme',['dfsph','dfsphPredictor','dfsphShift'])
def test_dfsph_compositions_use_canonical_contacts(device,scheme,monkeypatch):
    """Both pre-drift and post-drift pressure geometry use real wall contacts."""
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    import importlib
    from dataclasses import replace
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.enumTypes import ViscosityTerm
    torch.set_num_threads(1)
    importAll();case=getCase('dambreak');base_configure=case.configureScheme
    def configure(ctx):
        base_configure(ctx)
        sc=ctx.schemeConfig
        sc.iisph.boundaryRepresentation='analytic'
        sc.iisph.boundaryPressure='contactShepard'
        sc.wallViscosityClosure='noslipMoment'
        sc.diffusionParams.viscousTerm=ViscosityTerm.morris1997
        sc.complementMoments=True
        for policy in (sc.dfsph.density,sc.dfsph.divergence):policy.relaxationFactor=.25
    case=replace(case,configureScheme=configure)
    module=importlib.import_module('warpSPH.schemes.incompressible.dfsph' if scheme=='dfsph' else 'warpSPH.modules.dfsph.composition')
    original=module.computeIISPHContactPoints
    contacts=[]
    def checked_contacts(state,provider,**kwargs):
        points,failure=original(state,provider,**kwargs)
        assert provider is None
        assert points is not None
        assert points.data_ptr()==kwargs['scheme']._fluxbridgeWall.output_views['contacts'].data_ptr()
        contacts.append(points.data_ptr())
        return points,failure
    monkeypatch.setattr(module,'computeIISPHContactPoints',checked_contacts)
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    spec=CaseSpec(caseName=case.name,scheme=scheme,params={**case.params,'wallRepresentation':'fluxbridge',
        'wallBC':'noSlip','shifting':False,'inviscid':False,'nu':.01})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=2,dt=.001,adaptiveDt=False,precision=precision,device=device,
        integrationScheme='semiImplicitEuler',cudaGraph=False,execution='eager',plot=False,store=False,
        progress=False,video=False,show=False,quiet=True)
    result=run(case,spec)
    assert result.nSteps==2 and not result.diverged
    assert len(contacts)==(4 if scheme=='dfsphShift' else 2)
    assert result.ctx.schemeConfig.boundaryProvider is None
    assert result.series('nPenetrating').max()==0
    wall=result.ctx.schemeConfig._fluxbridgeWall
    wall.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('scheme',['deltaSPH','sun2017DeltaSPH'])
def test_sun2017_freezes_complete_diffusion_with_live_wall_stages(device,scheme,monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    import importlib
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPHCore.type_config import get_torch_precision
    stages=importlib.import_module('warpSPH.modules.deltaSPH.stages')
    rhs=importlib.import_module('warpSPH.schemes.weaklyCompressible.deltaSPH')
    calls=[];rates=[]
    original=stages.computeVelocityDiffusion
    def diffusion(*args,**kwargs):
        wall=kwargs['wall']
        assert wall is not None
        calls.append(args[0].positions.clone())
        return original(*args,**kwargs)
    monkeypatch.setattr(stages,'computeVelocityDiffusion',diffusion)
    original_rates=rhs.diffusionRates
    def observed_rates(*args,**kwargs):
        result=original_rates(*args,**kwargs)
        rates.append(tuple(x.clone() for x in result[:2]))
        return result
    monkeypatch.setattr(rhs,'diffusionRates',observed_rates)
    torch.set_num_threads(1);importAll();case=getCase('dambreak')
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    spec=CaseSpec(caseName=case.name,scheme=scheme,params={**case.params,'wallRepresentation':'fluxbridge',
        'shifting':True})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=2,dt=.0005,adaptiveDt=False,precision=precision,
        device=device,integrationScheme='rungeKutta4',cudaGraph=False,execution='eager',plot=False,
        store=False,progress=False,video=False,show=False,quiet=True)
    result=run(case,spec);sc=result.ctx.schemeConfig
    sun=scheme=='sun2017DeltaSPH'
    assert sc.freezeDiffusionAcrossStages is sun
    assert sc.shiftProperties.sun2017Eq7Shift is sun
    assert len(rates)==8
    assert len(calls)==(2 if sun else 8)
    if sun:
        for offset in (0,4):
            for stage in (1,2,3):
                for component in (0,1):assert torch.equal(rates[offset][component],rates[offset+stage][component])
        assert not torch.equal(calls[0],calls[1])
        assert not torch.equal(rates[0][1],rates[4][1])
    assert result.nSteps==2 and not result.diverged
    assert sc.boundaryProvider is None
    sc._fluxbridgeWall.check()
    assert result.series('nPenetrating').max()==0



@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_fixed_disc_delta_contact_and_geometry_replacement(device, precision):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from warpSPHCore import KernelFunctions
    from warpSPH.configurations.moduleConfigurations.gravity import GravityType
    from warpSPHBoundaries import Body
    from warpSPHBoundaries.fluxbridge import Geometry
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import updateFluxBridgeWall

    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)

    def disc(x):
        return (Body(Geometry.discs(wp.from_torch(data([[x, 0.]])), wp.from_torch(data([.25])))),)

    state = SimpleNamespace(positions=data([[.28, 0.], [.78, 0.]]), supports=data([.0625, .0625]))
    config = SimpleNamespace(kernel=KernelFunctions.Wendland2, domain=SimpleNamespace(
        min=data([-1., -1.]), max=data([1., 1.]), periodic=torch.zeros(2, device=device, dtype=torch.bool)))
    scheme = SimpleNamespace(fluxbridgeBodies=disc(0.),
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.), wallViscosityClosure="mirror",
        gravityConfig=SimpleNamespace(active=False, type=GravityType.Directional, direction=[0., -1.], magnitude=0.),
        diffusionParams=SimpleNamespace(inviscid=True, inviscidAlpha=.01),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    first = resolveFluxBridgeWall(state, config, scheme)
    first.check()
    assert first.density(1.)[0] > 0 and first.density(1.)[1] == 0
    original_positions = state.positions
    state.positions = original_positions.flip(0).contiguous()
    with pytest.raises(RuntimeError, match="not updated for this particle state"):
        resolveFluxBridgeWall(state, config, scheme)
    assert updateFluxBridgeWall(state, config, scheme) is first
    refreshed_density = first.density(1.)
    first.check()
    assert refreshed_density[0] == 0 and refreshed_density[1] > 0
    state.positions = original_positions
    scheme.fluxbridgeBodies = disc(.5)
    with pytest.raises(ValueError, match="fixed at setup"):
        updateFluxBridgeWall(state, config, scheme)
    assert scheme._fluxbridgeWall is first
