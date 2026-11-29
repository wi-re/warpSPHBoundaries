"""AC fluid/wall viscosity: independent integrals and actual resident consumers."""
import math
import numpy as np
import pytest
import torch
from test_fluxbridgeACSPH import fixture
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPH.modules.artificialCompressible.residual import spatialResidual


def selected():
    from warpSPHCore.type_config import get_torch_precision
    return 'float32' if get_torch_precision()==torch.float32 else 'float64'


def fluid_reference(st,nu,law,rho0):
    x,v,rho,mass,h,coeff=[a.cpu().double().numpy() for a in (st.positions,st.velocities,st.densities,st.masses,st.supports,nu)]
    out=np.zeros_like(x)
    for i in range(len(x)):
        for j in range(len(x)):
            d=x[i]-x[j];r=np.linalg.norm(d);q=r/h[i]
            if not 0<q<1:continue
            grad=-140/math.pi/h[i]**3*q*(1-q)**3*d/r
            if law=='morris':
                factor=coeff[i]*(rho[i]+rho[j])/rho[i]*np.dot(d,grad)/(r*r+.0025*h[i]*h[i])
                out[i]+=mass[j]/rho[j]*factor*(v[i]-v[j])
            else:
                mu=np.dot(v[i]-v[j],d)/(r*r+1e-14*h[i]*h[i])
                out[i]+=mass[j]/rho[j]*mu*8*coeff[i]*rho0/((rho[i]+rho[j])/2)*grad
    return torch.tensor(out,dtype=torch.float64)


def setup(device,law,closure,bc='noSlip',complement=False):
    st,cfg,sc,_,k1,k2,D,_=fixture(device,selected())
    sc.viscousTerm=ViscosityTerm.morris1997 if law=='morris' else ViscosityTerm.monaghanGingold
    sc.wallViscosityClosure=closure;sc.fluxbridgeWallBC=bc;sc.complementMoments=complement
    sc.morrisCalibration=1.;sc.alphaCalibration=1.
    sc.gravityConfig.active=False
    st.pressures.zero_();st.densities.copy_(torch.linspace(1.7,3.1,len(D),dtype=st.positions.dtype,device=device))
    nu=torch.linspace(.01,.025,len(D),dtype=st.positions.dtype,device=device)
    return st,cfg,sc,k1,k2,D,nu


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_morris_complement_layout_and_resident(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import warp as wp
    from warpSPHCore import AdjacencyList
    from warpSPHCore.type_config import index_t,offset_t
    st,cfg,sc,k1,k2,D,nu=setup(device,'morris','noslipMoment',complement=True)
    x=torch.tensor([(i*.1+1,j*.1+.05) for i in range(-4,5) for j in range(6)],dtype=st.positions.dtype,device=device)
    N=len(x);st.positions=x;st.supports=torch.full((N,),.4,dtype=x.dtype,device=device)
    st.densities=torch.ones(N,dtype=x.dtype,device=device);st.masses=torch.full_like(st.densities,.01)
    st.velocities=torch.stack((x[:,1],x[:,1].square()),1);st.pressures=torch.zeros_like(st.densities)
    st.kinds=torch.zeros(N,dtype=torch.int32,device=device);sc.fluid.restDensity=1.
    nu=torch.full_like(st.densities,.017);zero=torch.zeros_like(x)
    types={wp.int32:torch.int32,wp.int64:torch.int64}
    adj=AdjacencyList(None,torch.arange(N,dtype=types[index_t],device=device).repeat(N),torch.full((N,),N,dtype=torch.int32,device=device),torch.arange(N,dtype=types[offset_t],device=device)*N,N,N)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True);wall.contact_geometry(st)
    occupancy=wall.evaluator['occupancy'].numpy().astype(float);moments=wall.evaluator['morris_moments'].numpy().astype(float)
    normal=wall.contact_views['normal'].cpu().double().numpy()[:,:2]
    distance=wall.contact_views['distance'].cpu().double().numpy();xx=x.cpu().double().numpy();vv=st.velocities.cpu().double().numpy()
    expected=[];blends=[];fluid=fluid_reference(st,nu,'morris',1.).numpy()
    for i in range(N):
        y=xx-xx[i];q2=(y*y).sum(1)/.4**2;u=np.maximum(1-np.sqrt(q2),0)
        weight=.01*(-140/np.pi*q2*u**3/(q2+.0025)/.4**4)
        d=max(distance[i],float(st.supports[i])/16);t=d+y@normal[i]
        S0,S1,S2=weight.sum(),(weight*t).sum(),(weight*t*t).sum()
        coverage=np.sum(.01*7/np.pi/.4**2*u**4*(1+4*np.sqrt(q2)))+sc.analyticWallMass*occupancy[i]
        blend=np.clip((coverage-.92)/.05,0,1);blends.append(blend)
        if S0-S1/d<=0 or -S2+d*S1<=0:blend=0
        m0,mx,my,mxx,mxy,myy=moments[i];nx,ny=normal[i]
        m1=nx*mx+ny*my;m2=nx*nx*mxx+2*nx*ny*mxy+ny*ny*myy
        T0=-blend*S0+(1-blend)*sc.analyticWallMass*m0
        T1=-blend*S1+(1-blend)*sc.analyticWallMass*(d*m0+m1)
        T2=blend*(-1-S2)+(1-blend)*sc.analyticWallMass*(d*d*m0+2*d*m1+m2)
        G=T1/d-T0;H=(T2-d*T1)/2;nui=float(nu[i])
        L=(fluid[i]-2*nui*G*vv[i])/(nui+2*nui*H)
        A=-2*nui*(G*vv[i]+H*L)
        expected.append(fluid[i]+(A if distance[i]<float(st.supports[i]) else np.zeros(2)))
    assert min(blends)<.1 and max(blends)>.9
    pair=torch.tensor(fluid,dtype=x.dtype,device=device)
    wall.momentum(st,nu,zero,pair,zero,adjacency=adj)
    actual=wall.momentum(st,nu,zero,pair,zero,adjacency=adj).clone()
    budget=1e-5 if selected()=='float32' else 1e-10
    want=torch.tensor(np.array(expected),dtype=torch.float64)
    error=float(((actual.cpu().double()-want).abs()/(1+want.abs())).max());assert error<budget,error
    k1=torch.ones_like(st.densities);k2=k1;D=st.pressures
    spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
    _,resident=spatialResidual(st,cfg,sc,adj,k1,k2,D,zero,nu)
    torch.testing.assert_close(resident,actual,atol=budget,rtol=budget)
    assert wall.evaluator.values.shape==(N,13) and wall.evaluator.terms[-1]=='occupancy'
    print(dict(device=device,precision=selected(),law='morris',closure='complement',max_scaled_error=error))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('law,closure,bc,complement',[
    ('alpha','noslipMoment','noSlip',False),
    ('morris','alphaMirror','freeSlip',False),('morris','alphaMirror','noSlip',False),
    ('morris','noslipMoment','noSlip',False),('morris','noslipMoment','noSlip',True)])
def test_viscosity_models_complete_pseudo_time_steps(device,law,closure,bc,complement):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import importlib
    from dataclasses import replace
    from unittest.mock import patch
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    importAll();case=getCase('dambreak');base=case.configureScheme
    module=importlib.import_module('warpSPH.schemes.incompressible.artificialCompressible');solve=module.solveDualTime
    solves=[]
    def measured(*args,**kwargs):
        result=solve(*args,**kwargs);solves.append((result.iterations,result.epsilonV));return result
    def configure(ctx):
        base(ctx);sc=ctx.schemeConfig
        sc.viscousTerm=ViscosityTerm.morris1997 if law=='morris' else ViscosityTerm.monaghanGingold
        sc.wallViscosityClosure=closure;sc.fluxbridgeWallBC=bc;sc.complementMoments=complement
        sc.acParams.maxPseudoIterations=400
    current=replace(case,configureScheme=configure)
    spec=CaseSpec(caseName=case.name,scheme='artificialCompressible',params={**case.params,
        'wallRepresentation':'fluxbridge','shifting':False,
        'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5','wallBC':bc})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=3,dt=.0005,adaptiveDt=False,precision=selected(),device=device,
        integrationScheme='forwardEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
    torch.set_num_threads(1)
    with patch.object(module,'solveDualTime',measured):result=run(current,spec)
    assert result.nSteps==3 and not result.diverged
    assert len(solves)==3 and all(i<400 and e<=-6 for i,e in solves),solves
    assert torch.isfinite(result.state.state.velocities).all()
    print(dict(device=device,precision=selected(),law=law,closure=closure,bc=bc,complement=complement,solves=solves))


def test_viscosity_controls_are_bound_at_setup_and_reject_tensor_host_coercion():
    st,cfg,sc,*_=setup('cpu','alpha','alphaMirror')
    first=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    sc.viscousTerm=ViscosityTerm.morris1997
    with pytest.raises(ValueError,match='fixed at setup'):
        resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    assert sc._fluxbridgeWall is first
    st,cfg,sc,*_=setup('cpu','morris','alphaMirror')
    for name,value in (('morrisCalibration',torch.tensor(1.)),('morrisCalibration',float('nan')),('complementMoments',torch.tensor(True)),('viscousTerm',torch.tensor(1)),('wallViscosityClosure',torch.tensor(1))):
        previous=getattr(sc,name,None);setattr(sc,name,value)
        with pytest.raises(ValueError,match='fixed scalar|fixed bool|fixed ViscosityTerm|fixed strings'):
            resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
        setattr(sc,name,previous)


def test_morris_selection_never_silently_uses_sampled_mg_path():
    st,cfg,sc,k1,k2,D,nu=setup('cpu','morris','alphaMirror')
    del sc.fluxbridgeBodies
    with pytest.raises(NotImplementedError,match='Morris viscosity requires the canonical FluxBridge'):
        spatialResidual(st,cfg,sc,None,k1,k2,D,torch.zeros_like(st.velocities),nu)
