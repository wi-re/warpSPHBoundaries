"""Michel wall extrema, analytic tensile gradients and accepted-state remap."""
import math
from functools import lru_cache
import pytest
import torch
from test_fluxbridgeACSPH import fixture as pressure_fixture, wall_bounds
from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall


def fixture(device,precision,bc='freeSlip',scale=1.):
    st,cfg,sc,*_=pressure_fixture(device,precision)
    sc._fluxbridgeACStep=True;sc.shiftProperties.active=True;sc.surfaceDetectionConfig.active=False
    sc.fluxbridgeWallBC=bc
    st.positions.mul_(scale);st.supports.mul_(scale);st.masses.mul_(scale*scale)
    cfg.domain.min.mul_(scale);cfg.domain.max.mul_(scale)
    sc.fluxbridgeBodies=(rectangleContainer(st.positions.new_tensor([0.,0.]),st.positions.new_tensor([2.,2.])*scale),)
    return st,cfg,sc


def relative(q,v,lo,hi,bc):
    # Independent nearest rectangle edge clamp, deterministic edge order.
    a=[(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])]
    normals=[(0.,1.),(-1.,0.),(0.,-1.),(1.,0.)]
    distances=[]
    for j,(x,y) in enumerate(a):
        b=a[(j+1)%4];dx=b[0]-x;dy=b[1]-y
        t=min(1.,max(0.,((q[0]-x)*dx+(q[1]-y)*dy)/(dx*dx+dy*dy)))
        distances.append((q[0]-x-t*dx)**2+(q[1]-y-t*dy)**2)
    n=normals[min(range(4),key=lambda j:distances[j])]
    if bc=='noSlip':return [-2*v[0],-2*v[1]]
    vn=v[0]*n[0]+v[1]*n[1]
    return [-2*vn*n[0],-2*vn*n[1]]


def maximum(q,h,rel,lo,hi):
    # Independent circle extrema: critical projection directions and all
    # circle/face intersections. Keep only points in the solid union.
    if any(q[k]<=lo[k] or q[k]>=hi[k] for k in range(2)):return math.hypot(*rel)
    if min(q[k]-lo[k] for k in range(2))>=h and min(hi[k]-q[k] for k in range(2))>=h:return 0.
    theta=math.atan2(rel[1],rel[0]);angles=[theta,theta+math.pi]
    for axis in range(2):
        for plane in (lo[axis],hi[axis]):
            a=(plane-q[axis])/h
            if abs(a)<1:
                if axis==0:angles.extend([math.acos(a),-math.acos(a)])
                else:angles.extend([math.asin(a),math.pi-math.asin(a)])
    out=0.
    for t in angles:
        u=(math.cos(t),math.sin(t));point=[q[k]+h*u[k] for k in range(2)]
        if any(point[k]<=lo[k]+2e-14*h or point[k]>=hi[k]-2e-14*h for k in range(2)):
            out=max(out,abs(sum(rel[k]*u[k] for k in range(2))))
    return out


@lru_cache(None)
def edge_power(q,h,lo,hi,power):
    from wall_traces import rectangle_gradient
    return rectangle_gradient(q, h, lo, hi, power)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_uchar_geometry_branches_and_null_support(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    precision=str(get_torch_precision()).split('.')[-1]
    st,cfg,sc=fixture(device,precision,'noSlip')
    # Interior tangential extremum, two-wall corner, outside, boundary, tangent,
    # zero relative speed and unsupported interior. Keep declared h<=.4.
    st.positions.copy_(st.positions.new_tensor([[1.,.3],[.1,.1],[-.02,.5],[1.,0.],[1.,.4],[.1,1.],[1.,1.]]))
    st.velocities.copy_(st.velocities.new_tensor([[1.,0.],[.3,.4],[.2,.4],[.2,.4],[1.,0.],[0.,0.],[.7,.2]]))
    wall=resolveFluxBridgeWall(st,cfg,sc);got=wall.characteristic(st).cpu().double()
    expected=[maximum(q,.4000000059604645 if precision=='float32' else .4,[-2*u for u in v],(0.,0.),(2.,2.)) for q,v in zip(st.positions.cpu().tolist(),st.velocities.cpu().tolist())]
    assert torch.allclose(got,torch.tensor(expected,dtype=torch.float64),atol=1e-5 if precision=='float32' else 1e-10,rtol=0)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_complete_michel_units_pair_oracle_remap_and_resident_path(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import buildVerletList,SupportScheme
    from warpSPH.modules.shifting.michel import computeMichelShift
    from warpSPH.modules.shifting.transport import taylorShiftFields
    precision=str(get_torch_precision()).split('.')[-1]
    st,cfg,sc=fixture(device,precision);sc.gravityConfig.active=False
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    beta=(st.supports/torch.sqrt(st.masses/sc.fluid.restDensity))**3
    def action(dt):return computeMichelShift(st,cfg,sc,cfg.domain,adj,beta,dt,iters=1,returnVelocity=True,returnCharacteristic=True)
    x_ptr=st.positions.data_ptr();rho_ptr=st.densities.data_ptr()
    x_before=st.positions.clone();rho_before=st.densities.clone()
    dx,_,du,U=action(.003)
    x=st.positions.cpu().double();v=st.velocities.cpu().double();p=st.pressures.cpu().double()
    h=st.supports.cpu().double();mass=st.masses.cpu().double();rho=st.densities.cpu().double()
    lo,hi=(tuple(b) for b in wall_bounds(sc))
    raw=[];maxima=[];pg=[];vg=[]
    for i in range(len(x)):
        q=x[i].tolist();H=float(h[i]);rel=relative(q,v[i].tolist(),lo,hi,'freeSlip')
        G=torch.tensor(edge_power(tuple(q),H,lo,hi,1),dtype=torch.float64)
        P=torch.tensor(edge_power(tuple(q),H,lo,hi,5),dtype=torch.float64)
        z=math.sqrt(float(mass[i])/sc.fluid.restDensity)/1.897367/H
        w0=7/(math.pi*H*H)*(1-z)**4*(1+4*z)
        g=sc.analyticWallMass*sc.fluid.restDensity/rho[i]*(G+.2/(5*w0**4)*P)
        u=maximum(q,H,rel,lo,hi)
        gp=torch.zeros(2,dtype=torch.float64)
        gv=sc.analyticWallMass*sc.fluid.restDensity/rho[i]*torch.outer(torch.tensor(rel,dtype=torch.float64),G)
        for j in range(len(x)):
            d=x[i]-x[j];r=float(d.norm());z=r/H
            if r==0 or z>=1:continue
            W=7/(math.pi*H*H)*(1-z)**4*(1+4*z)
            grad=-140/(math.pi*H**3)*z*(1-z)**3*d/r
            q0=math.sqrt(float(mass[j])/sc.fluid.restDensity)/1.897367/H
            W0=7/(math.pi*H*H)*(1-q0)**4*(1+4*q0)
            g+=(mass[j]/rho[j])*(1+.2*(W/W0)**4)*grad
            u=max(u,abs(float((v[j]-v[i])@d/r)))
            gp+=(mass[j]/rho[j])*(p[j]-p[i])*grad
            gv+=(mass[j]/rho[j])*torch.outer(v[j]-v[i],grad)
        raw.append(g);maxima.append(u);pg.append(gp);vg.append(gv)
    raw=torch.stack(raw)
    # Test the actual tensile gradient before the norm clamp: a collinear
    # velocity check alone can normalize away scalar-control rounding errors.
    from warpSPH.sample.wp_deltaShift import computeDeltaShiftWarp
    from warpSPHCore import OperationProperties,WarpOperation
    gradient=computeDeltaShiftWarp(st,OperationProperties(operation=WarpOperation.Density,
        kernel=cfg.kernel,supportMode=SupportScheme.Gather),domain=cfg.domain,adjacency=adj,
        rho0=sc.fluid.restDensity,dx=0.,R=.2,n=4,volumeWeighted=True,CFL=0.,computeMach=False,c_max=0.)
    gradient=gradient+sc._fluxbridgeWall.shift(st,.2,True)
    raw_budget=1e-5 if precision=='float32' else 1e-10
    assert ((gradient.cpu().double()-raw).abs()/(1+raw.abs())).max()<raw_budget
    expected_u=torch.tensor(maxima,dtype=torch.float64)
    B=beta.cpu().double();cap=.5*h/torch.sqrt(mass/sc.fluid.restDensity)
    expected_du=-.5*expected_u[:,None]*torch.where((B*h*raw.norm(dim=1)>=cap)[:,None],
        cap[:,None]*torch.nn.functional.normalize(raw,dim=1), (B*h)[:,None]*raw)
    budget=1e-5 if precision=='float32' else 1e-10
    for got,expected in ((U,expected_u),(du,expected_du),(dx,.003*expected_du)):
        assert ((got.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    assert torch.equal(x_before,st.positions) and torch.equal(rho_before,st.densities)
    assert (x_ptr,rho_ptr)==(st.positions.data_ptr(),st.densities.data_ptr())
    dx2,_,du2,_=action(.0015)
    assert torch.equal(du,du2)
    assert ((dx2*2-dx).abs().max())<budget
    wall=sc._fluxbridgeWall
    delta=torch.full_like(st.positions,.002)
    result_p,result_v=taylorShiftFields(st,delta,cfg,adj,wall=wall)
    expected_p=p+(torch.stack(pg)*delta.cpu().double()).sum(1)
    expected_v=v+torch.einsum('ncd,nd->nc',torch.stack(vg),delta.cpu().double())
    for got,expected in ((result_p,expected_p),(result_v,expected_v)):
        assert ((got.cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    action(.003);taylorShiftFields(st,delta,cfg,adj,wall=wall)
    # Constants compatible with the stationary wall are preserved bitwise.
    st.velocities.zero_();st.pressures.fill_(3.25)
    pp,vv=taylorShiftFields(st,delta,cfg,adj,wall=wall)
    assert torch.equal(pp,st.pressures) and torch.equal(vv,st.velocities)
    wall.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_surface_projection_and_relative_outer_cap(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.modules.shifting.wrapper import _michelSurfaceShift,_capAndClampShift
    f=lambda x:torch.tensor(x,dtype=get_torch_precision(),device=device)
    update=f([[.02,.03]]*6);H=f([1.]*6);distance=f([0.,.5,.75,1.,0.,0.])
    normal=f([[0.,1.]]*6);lmin=f([.8,.8,.8,.8,.3,.8]);surface=torch.tensor([True]*5+[False],device=device)
    out=_michelSurfaceShift(update,distance,normal,H,lmin,surface)
    expected=f([[.0128,0.],[.0128,0.],[.0128,.0096],[.0128,.0192],[0.,0.],[.02,.03]])
    torch.testing.assert_close(out,expected)
    kinds=torch.zeros(6,dtype=torch.int32,device=device);speed=f([.1]*6)
    a=_capAndClampShift(update,f([[1.,2.]]*6),kinds,.5,.1,f(1.),speed)
    b=_capAndClampShift(update,f([[101.,-98.]]*6),kinds,.5,.1,f(1.),speed)
    assert torch.equal(a,b)
    torch.testing.assert_close(a.norm(dim=1),f([.005]*6))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('iterations',[1,2])
def test_shifted_real_step_remap_order_and_bdf_history(device,monkeypatch,iterations):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    import importlib
    from warpSPHCore.type_config import get_torch_precision
    from warpSPH.cases import importAll
    from warpSPH.runner import getCase,run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPH.systems.artificialCompressible import ArtificialCompressibleSystem
    system_module=importlib.import_module('warpSPH.systems.artificialCompressible')
    transport_module=importlib.import_module('warpSPH.modules.shifting.transport')
    importAll();case=getCase('dambreak');precision=str(get_torch_precision()).split('.')[-1]
    from dataclasses import replace
    configure=case.configureScheme
    def configuration(ctx):
        configure(ctx);ctx.schemeConfig.shiftProperties.iterations=iterations
    case=replace(case,configureScheme=configuration)
    spec=CaseSpec(caseName=case.name,scheme='artificialCompressible',params={**case.params,
        'wallRepresentation':'fluxbridge','shifting':True,
        'acBounceBack':False,'acLowCostAlign':False,'acAuthors':False,'acAuthorsOff':'d5'})
    spec=spec.merged(**case.defaults).merged(nx=24,nSteps=3,dt=.0005,adaptiveDt=False,precision=precision,device=device,
        integrationScheme='forwardEuler',cudaGraph=False,execution='eager',plot=False,store=False,progress=False,video=False,show=False,quiet=True)
    pending={};checks=[];solve=system_module.solveShifting;remap=transport_module.taylorShiftFields;roll=ArtificialCompressibleSystem.rollHistory
    def shift(**kw):
        state=kw['systemState'];pending['x']=state.positions.clone();pending['v']=state.velocities.clone();pending['p']=state.pressures.clone()
        pending['x_pointer']=state.positions.data_ptr();pending['x_version']=state.positions._version
        if checks:
            dx=solve(**kw)
        else:dx=solve(**kw)
        assert torch.equal(state.positions,pending['x'])
        assert state.positions.data_ptr()==pending['x_pointer'] and state.positions._version==pending['x_version']
        value=dx[0] if isinstance(dx,tuple) else dx
        if iterations==1:
            wall=kw['schemeConfig']._fluxbridgeWall
            assert wall._positions is state.positions
        pending['dx']=value.clone()
        return dx
    def transport(state,dx,*args,**kw):
        assert torch.equal(state.positions,pending['x'])
        assert torch.equal(state.velocities,pending['v']) and torch.equal(state.pressures,pending['p'])
        if checks:
            pv=remap(state,dx,*args,**kw)
        else:pv=remap(state,dx,*args,**kw)
        pending['transported']=tuple(t.clone() for t in pv)
        return pv
    def history(self,dt):
        assert torch.equal(self.state.positions,pending['x']+pending['dx'])
        assert torch.equal(self.state.pressures,pending['transported'][0]) and torch.equal(self.state.velocities,pending['transported'][1])
        if checks:
            assert torch.equal(self.positionsPrev,checks[-1]['accepted']+pending['dx'])
        roll(self,dt)
        assert torch.equal(self.positionsPrev,self.state.positions) and self.positionsPrev.data_ptr()!=self.state.positions.data_ptr()
        assert torch.equal(self.velocitiesPrev,self.state.velocities)
        checks.append(dict(accepted=self.state.positions.clone(),shift=float(pending['dx'].abs().max())))
    monkeypatch.setattr(system_module,'solveShifting',shift);monkeypatch.setattr(transport_module,'taylorShiftFields',transport)
    monkeypatch.setattr(ArtificialCompressibleSystem,'rollHistory',history)
    torch.set_num_threads(1);result=run(case,spec)
    assert result.nSteps==3 and not result.diverged and len(checks)==3
    assert max(row['shift'] for row in checks)>0
    wall=result.ctx.schemeConfig._fluxbridgeWall
    assert wall.evaluator.values.shape==(128,14)
    assert result.state.positionLow is None
    wall.check()


def test_neighbor_cache_owns_its_source_identities_across_geometry_updates():
    import weakref,gc
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import buildVerletList,SupportScheme
    precision=str(get_torch_precision()).split('.')[-1]
    st,cfg,sc=fixture('cpu',precision)
    wall=resolveFluxBridgeWall(st,cfg,sc)
    wall.particle_adjacency(st)
    original=weakref.ref(st.positions)
    st.positions=st.positions+st.positions.new_tensor([.001,0.])
    wall.update(st);gc.collect()
    wall.particle_adjacency(st);gc.collect()
    assert original() is None
    wall.shift_adjacency.residentOwner.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_relative_velocity_invariance_and_raw_surface_normal_inheritance(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from warpSPHCore.type_config import get_torch_precision
    from warpSPHCore import buildVerletList,SupportScheme,OperationProperties,WarpOperation
    from warpSPH.modules.shifting.wp_michelUChar import computeUCharWarp
    from warpSPH.modules.surfaceDetection.wp_nearestSurfaceNormal import computeNearestSurfaceNormalWarp
    precision=str(get_torch_precision()).split('.')[-1]
    st,cfg,sc=fixture(device,precision)
    adj=buildVerletList(st,cfg.domain,supportMode=SupportScheme.SuperSymmetric)
    props=OperationProperties(operation=WarpOperation.Density,kernel=cfg.kernel,supportMode=SupportScheme.Gather)
    original=st.velocities
    a=computeUCharWarp(st,props,cfg.domain,adjacency=adj).clone()
    boost=st.positions.new_tensor([.25,-.5])
    st.velocities=original+boost
    b=computeUCharWarp(st,props,cfg.domain,adjacency=adj)
    budget=1e-5 if precision=='float32' else 1e-10
    assert ((a-b).abs()/(1+a.abs())).max()<budget
    # The wall primitive is defined in the stationary body's rest frame.
    # Transforming two observers to that frame tests the same relative law;
    # this does not claim a moving-wall world-frame API (package 10).
    fluid=original;body=st.positions.new_tensor([.1,.2])
    st.velocities=(fluid-body).contiguous()
    wall=resolveFluxBridgeWall(st,cfg,sc);u=wall.characteristic(st).clone()
    st.velocities=((fluid+boost)-(body+boost)).contiguous()
    v=wall.characteristic(st)
    assert ((u-v).abs()/(1+u.abs())).max()<budget
    st.velocities=original
    raw=torch.zeros_like(st.supports);raw[[0,2,4]]=1
    normals=torch.zeros_like(st.positions);normals[0]=st.positions.new_tensor([0.,1.]);normals[2]=st.positions.new_tensor([1.,0.]);normals[4]=st.positions.new_tensor([0.,-1.])
    distance,inherited=computeNearestSurfaceNormalWarp(st,props,cfg.domain,raw,normals,adjacency=adj)
    x=st.positions.cpu().double();h=st.supports.cpu().double();mask=raw.cpu();normal=normals.cpu().double()
    expected_d=[];expected_n=[]
    for i in range(len(x)):
        candidates=[j for j in range(len(x)) if mask[j]>.5 and float((x[i]-x[j]).norm())<float(h[i])]
        j=i if mask[i]>.5 else min(candidates,key=lambda j:float((x[i]-x[j]).norm())) if candidates else None
        expected_d.append(float((x[i]-x[j]).norm()) if j is not None else 1e30)
        expected_n.append(normal[j] if j is not None else torch.zeros(2,dtype=torch.float64))
    assert ((distance.cpu().double()-torch.tensor(expected_d,dtype=torch.float64)).abs()/(1+torch.tensor(expected_d,dtype=torch.float64))).max()<budget
    assert ((inherited.cpu().double()-torch.stack(expected_n)).abs()/(1+torch.stack(expected_n).abs())).max()<budget
