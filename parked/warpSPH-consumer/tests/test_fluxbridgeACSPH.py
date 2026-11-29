"""Independent fixed-wall Eqs. (23)/(25) checks; full ACSPH still requires smoothing."""
from types import SimpleNamespace as NS
import math
import pytest
import torch
import warp as wp
from warpSPH.modules.artificialCompressible.residual import pressureEvolution,spatialResidual
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer


def wall_bounds(sc):
    # Explicit oracle readback of the declared container's corners.
    edges=wp.to_torch(sc.fluxbridgeBodies[0].geometry.elements).detach().cpu().double()
    return edges.amin((0,1)).tolist(),edges.amax((0,1)).tolist()


def fixture(device,precision):
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    from warpSPHCore import KernelFunctions
    dtype=getattr(torch,precision)
    f=lambda v:torch.tensor(v,dtype=dtype,device=device)
    x=f([[1.,.08],[.08,1.],[.08,.09],[1.,1.],[.10,1.91],[1.89,1.91],[1.,.12]])
    n=x.shape[0]
    st=NS(positions=x,supports=f([.4]*n),densities=f([2.3]*n),masses=f([.023]*n),
        velocities=f([[.3,-.6],[-.4,.1],[.3,-.2],[.7,-.2],[.2,.5],[-.3,.4],[-.3,.6]]),
        pressures=f([-.2,.1,.3,-.4,.5,-.2,.8]),kinds=torch.zeros(n,dtype=torch.int32,device=device))
    cfg=NS(domain=NS(dim=2,min=f([-.5,-.5]),max=f([2.5,2.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)),
        kernel=KernelFunctions.Wendland2,dx=.1,dim=2)
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.3
    sc.fluxbridgeBodies=(rectangleContainer(f([0.,0.]),f([2.,2.])),)
    sc.analyticWallMass=.93
    div=f([.12,-.3,.4,-.5,.06,-.02,.13]);k1=f([2.,3.,4.,5.,6.,7.,8.]);k2=f([.1,.2,.3,.4,.5,.6,.7])
    diffusion=f([-.1,.4,-.2,.8,-.3,.2,-.4]);taper=f([0.,.1,.25,.5,.7,.9,1.])
    return st,cfg,sc,div,k1,k2,diffusion,taper


def edge_gradient(x,h,lo=(0.,0.),hi=(2.,2.)):
    from wall_traces import rectangle_gradient
    return rectangle_gradient(x, h, lo, hi)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('tapered',[False,True])
@pytest.mark.parametrize('length_scale',[1.,.7,2.])
def test_pressure_rate_has_independent_wall_oracle_and_no_workspace(device,precision,tapered,length_scale):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    st,cfg,sc,div,k1,k2,diffusion,taper=fixture(device,precision)
    st.positions.mul_(length_scale);st.supports.mul_(length_scale)
    cfg.domain.min.mul_(length_scale);cfg.domain.max.mul_(length_scale);cfg.dx*=length_scale
    sc.fluxbridgeBodies=(rectangleContainer(st.positions.new_tensor([0.,0.]),st.positions.new_tensor([2.,2.])*length_scale),)
    def action():return pressureEvolution(st,cfg,sc,None,k1,k2,diffusion,divergence=div,taper=taper if tapered else None)
    action();wall=sc._fluxbridgeWall
    assert wall.evaluator.values.shape==(7,2)
    assert set(wall.outputs)=={'pressure_rate'}
    assert not hasattr(wall,'distance') and not hasattr(wall,'axes')
    pointer=wall.outputs['pressure_rate'].ptr
    def check():
        # Explicit diagnostic readback for an independent oracle, outside action.
        lo,hi=wall_bounds(sc)
        G=torch.tensor([edge_gradient(x,float(h),lo,hi) for x,h in zip(st.positions.detach().cpu().tolist(),st.supports.detach().cpu())],dtype=torch.float64)
        v=st.velocities.detach().cpu().double();rho=st.densities.detach().cpu().double()
        expected=k1.detach().cpu().double()*(2*rho*sc.analyticWallMass*(v*G).sum(1)-rho*div.detach().cpu().double())
        expected+=k2.detach().cpu().double()*diffusion.detach().cpu().double()*(taper.detach().cpu().double() if tapered else 1.)
        got=action()
        error=((got.detach().cpu().double()-expected).abs()/(1+expected.abs())).max()
        assert error<(1e-5 if precision=='float32' else 1e-10)
        return error
    check()
    # Changed physical coefficients/velocities recompute without a geometry pass.
    st.velocities.neg_();k1.mul_(1.1);div.add_(.03);diffusion.neg_();check()
    # Changed query geometry updates shared search/moments with bounded reuse.
    st.positions.add_(st.positions.new_tensor([.01*length_scale,-.015*length_scale]))
    wall.update(st)
    action()
    check();wall.check()
    assert wall.outputs['pressure_rate'].ptr==pointer


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_pressure_rate_reuses_existing_fluid_divergence(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import SupportScheme,buildVerletList,OperationProperties,OperationDirection,GradientScheme,WarpOperation,warpOperation
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,diffusion,taper=fixture(device,precision)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    div=warpOperation(st,OperationProperties(kernel=cfg.kernel,operation=WarpOperation.Divergence,
        supportMode=SupportScheme.SuperSymmetric,operationMode=OperationDirection.AllToAll,
        gradientMode=GradientScheme.Difference),queryValues=st.velocities,domain=cfg.domain,adjacency=adj)
    got=pressureEvolution(st,cfg,sc,adj,k1,k2,diffusion).clone()
    expected=pressureEvolution(st,cfg,sc,adj,k1,k2,diffusion,divergence=div)
    assert torch.equal(got,expected)
    with pytest.raises(ValueError,match='matching contiguous dtype'):
        pressureEvolution(st,cfg,sc,adj,k1.double() if precision=='float32' else k1.float(),k2,diffusion,divergence=div)


@pytest.mark.parametrize('kernel,dim',[('Wendland4',2),('Wendland6',2),('CubicSpline',2),('Wendland2',3)])
def test_pressure_rate_rejects_unqualified_kernel_dimension(kernel,dim):
    from warpSPHCore import KernelFunctions
    st,cfg,sc,*_=fixture('cpu','float32')
    cfg.kernel=getattr(KernelFunctions,kernel);cfg.domain.dim=dim
    with pytest.raises(NotImplementedError,match='2D C2'):
        resolveFluxBridgeWall(st,cfg,sc)


def test_unqualified_canonical_acsph_step_rejects_before_any_physical_work():
    from warpSPH.schemes.incompressible.artificialCompressible import artificialCompressible_step
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    sc=ArtificialCompressibleSPHConfig();sc.fluxbridgeBodies=object()
    sc.shiftProperties.active=True
    from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme
    sc.shiftProperties.scheme=ShiftingScheme.deltaSPH
    with pytest.raises(NotImplementedError,match='Michel'):
        artificialCompressible_step(None,.001,None,sc)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_complete_spatial_residual_uses_resident_viscosity_and_signed_pressure(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import SupportScheme,buildVerletList
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,div,k1,k2,diffusion,taper=fixture(device,precision)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    nu=torch.linspace(.01,.04,7,dtype=st.positions.dtype,device=device)
    body=torch.ones_like(st.velocities)*.13
    # Independent pair sum, including per-query viscosity and non-unit rho0.
    x=st.positions.cpu().double();vel=st.velocities.cpu().double();P=st.pressures.cpu().double()
    rho=st.densities.cpu().double();mass=st.masses.cpu().double();N=nu.cpu().double()
    expected_d=torch.zeros(7,dtype=torch.float64);expected_p=torch.zeros_like(x);expected_v=torch.zeros_like(x)
    for i in range(7):
        h=float(st.supports[i])
        for j in range(7):
            d=x[i]-x[j];r=float(d.norm());s=r/h
            if r==0 or s>=1:continue
            grad=-140/(math.pi*h**3)*s*(1-s)**3*d/r
            vol=mass[j]/rho[j]
            expected_d[i]+=vol*torch.dot(vel[j]-vel[i],grad)
            expected_p[i]-=vol*(P[j]+P[i])*grad/rho[i]
            expected_v[i]+=vol*torch.dot(vel[i]-vel[j],d)/(r*r+1e-14*h*h)*8*N[i]*sc.fluid.restDensity*grad/((rho[i]+rho[j])/2)
    budget=1e-5 if precision=='float32' else 1e-10
    div=expected_d.to(dtype=st.positions.dtype,device=device)
    p=expected_p.to(dtype=st.positions.dtype,device=device)
    v=expected_v.to(dtype=st.positions.dtype,device=device)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    expected_rate=pressureEvolution(st,cfg,sc,adj,k1,k2,diffusion,divergence=div,taper=taper).clone()
    expected_acc=wall.momentum(st,nu,p,v,body).clone()
    spatialResidual(st,cfg,sc,adj,k1,k2,diffusion,body,nu,taper=taper)  # compile/warm
    pointers=wall.output_views['pressure_rate'].data_ptr(),wall.output_views['ac_momentum'].data_ptr()
    # The legacy mean/std/float helper must never be reached.
    from unittest.mock import patch
    with patch('warpSPH.modules.artificialCompressible.residual.viscosityScalars',side_effect=AssertionError('host viscosity adapter')):
        rate,acc=spatialResidual(st,cfg,sc,adj,k1,k2,diffusion,body,nu,taper=taper)
    for actual,expected in ((rate,expected_rate),(acc,expected_acc)):
        assert ((actual-expected).abs()/(1+expected.abs())).max()<budget
    assert (rate.data_ptr(),acc.data_ptr())==pointers
    with pytest.raises(ValueError,match='cavitationProjection'):
        spatialResidual(st,cfg,sc,adj,k1,k2,diffusion,body,nu,unilateralWall=True)


@pytest.mark.parametrize('bc,closure,error',[('bad','alphaMirror',ValueError),('freeSlip','noslipMoment',ValueError)])
def test_momentum_rejects_unqualified_wall_model(bc,closure,error):
    st,cfg,sc,*_=fixture('cpu','float32')
    sc.fluxbridgeWallBC=bc;sc.wallViscosityClosure=closure
    with pytest.raises(error):resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)


def test_momentum_has_no_implicit_ad_or_precision_conversion():
    from warpSPHCore.type_config import get_torch_precision
    precision='float32' if get_torch_precision()==torch.float32 else 'float64'
    st,cfg,sc,_,k1,k2,diffusion,_=fixture('cpu',precision)
    nu=torch.full_like(st.pressures,.017);zero=torch.zeros_like(st.velocities)
    st.pressures.requires_grad_()
    with pytest.raises(NotImplementedError,match='primal only'):
        spatialResidual(st,cfg,sc,None,k1,k2,diffusion,zero,nu)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_constant_pressure_geometry_cancellation_on_local_wall_tank_stencil(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import SupportScheme,buildVerletList
    from warpSPH.configurations import ArtificialCompressibleSPHConfig
    dtype=get_torch_precision();f=lambda v:torch.tensor(v,dtype=dtype,device=device)
    axis=torch.arange(-3,4,dtype=dtype,device=device)*.125+32.0625
    x=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
    n=x.shape[0];full=lambda v:torch.full((n,),v,dtype=dtype,device=device)
    st=NS(positions=x,supports=full(.5),masses=full(2*.125**2),densities=full(2.),
        pressures=2-2*x[:,1],velocities=torch.zeros_like(x),kinds=torch.zeros(n,dtype=torch.int32,device=device))
    cfg=NS(kernel=__import__('warpSPHCore').KernelFunctions.Wendland2,dx=.125,dim=2,
        domain=NS(dim=2,min=f([-.5,-.5]),max=f([64.5,64.5]),periodic=torch.zeros(2,dtype=torch.bool,device=device)))
    sc=ArtificialCompressibleSPHConfig();sc.fluid.restDensity=2.
    sc.fluxbridgeBodies=(rectangleContainer(f([0.,0.]),f([64.,64.])),)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    rate,acc=spatialResidual(st,cfg,sc,adj,full(1),full(0),full(0),torch.zeros_like(x),full(0))
    center=24;X=x.cpu().double();P=st.pressures.cpu().double();expected=torch.zeros(2,dtype=torch.float64)
    for j in range(n):
        d=X[center]-X[j];r=float(d.norm());q=r/.5
        if r==0 or q>=1:continue
        grad=-140/(math.pi*.5**3)*q*(1-q)**3*d/r
        expected-=.125**2*(P[center]+P[j])*grad/2
    budget=1e-5 if dtype==torch.float32 else 1e-10
    assert ((acc[center].cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
