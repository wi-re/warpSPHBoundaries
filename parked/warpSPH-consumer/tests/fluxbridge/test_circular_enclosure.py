"""Fixed/contained-moving circular wall through the ordinary solver runner."""
from importlib import import_module

import pytest
import torch
import warp as wp

from warpSPH.cases.common.weaklyCompressible import (
    WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS, buildRegionSystem, fluidRegion, shapeSdf,
)
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.runner import Case, run
from warpSPH.runner.caseSpec import CaseSpec
from warpSPHBoundaries import Body
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore.type_config import get_torch_precision


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('scheme_name',['deltaSPH','dfsphShift'])
@pytest.mark.parametrize('mixed',[False,True],ids=['fixed','contained-body'])
def test_circular_enclosure_uses_live_wall_actions(device,scheme_name,mixed,monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    dtype = get_torch_precision()
    precision = str(dtype).removeprefix('torch.')
    atol = 1e-5 if dtype==torch.float32 else 1e-10
    radius,half = .6875,.125
    center,inner = (.0625,-.0625),(.25,.0625)
    projected = scheme_name!='deltaSPH'
    steps,dt = (4,.001) if projected else (5,.00025)
    physical_solves = []
    exchanged = []
    min_distance = []
    previous = None

    def selected(ctx,values):
        return torch.tensor(values,dtype=ctx.dtype,device=ctx.device)

    def configure(ctx):
        config,scheme = ctx.config,ctx.schemeConfig
        config.domain.min = selected(ctx,[-1.,-1.])
        config.domain.max = selected(ctx,[1.,1.])
        config.domain.periodic.fill_(False)
        config._hasBoundaryParticles = False
        config.dx = ctx.spec.L/ctx.spec.nx
        scheme.gravityConfig.active = False
        scheme.surfaceDetectionConfig.active = False
        scheme.shiftProperties.active = not mixed and not projected
        scheme.diffusionParams.inviscid = False
        scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        scheme.diffusionParams.viscidNu = .01
        scheme.fluxbridgeWallBC = 'noSlip' if mixed else 'freeSlip'
        scheme.wallViscosityClosure = 'noslipMoment' if mixed else 'mirror'
        if projected:
            scheme.iisph.boundaryPressure = 'self'
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(ctx.device))) if device.startswith('cuda') else wp.ScopedDevice('cpu'):
            local = [0.,0.] if mixed else center
            ctx.scratch['outer'] = Geometry.discs(wp.from_torch(selected(ctx,[local])),
                wp.from_torch(selected(ctx,[radius])),solid='outside')
            # A fixed wall is a fixed body; rigid bodies supply their own geometry.
            if not mixed:
                scheme.fluxbridgeBodies = [Body(ctx.scratch['outer'])]
            if mixed:
                x = selected(ctx,[[-half,-half],[half,-half],[half,half],[-half,half]])
                ctx.scratch['inner'] = Geometry.polygon(wp.from_torch(torch.stack((x,x.roll(-1,dims=0)),dim=1)))

    def build(ctx):
        circle = shapeSdf('circle',size=radius,offset=center)
        square = shapeSdf('box',args=[[half,half]],offset=inner)
        def fluid(x):
            d,n = circle(x)
            if not mixed:
                return d,n
            gap,axis = square(x)
            return torch.maximum(d,-gap),torch.where((-gap>d)[:,None],-axis,n)
        return buildRegionSystem(ctx,[fluidRegion(ctx,fluid)])

    def initialize(ctx,system):
        state = system.state
        p = state.positions
        x,y = (p-selected(ctx,center)).unbind(1)
        state.velocities[:] = .06*torch.stack((-y,x),dim=1)
        if mixed:
            scheme = ctx.schemeConfig
            bodies = []
            for i,(c,spin,geometry) in enumerate(((center,0.,ctx.scratch['outer']),(inner,.35,ctx.scratch['inner']))):
                v,s,index = p[:0],state.masses[:0],state.kinds[:0]
                bodies.append(RigidBody(centerOfMass=selected(ctx,c),orientation=selected(ctx,0.),
                    angularVelocity=selected(ctx,spin),linearVelocity=selected(ctx,[0.,0.] if i==0 else [.045,-.015]),
                    mass=selected(ctx,.5),inertia=selected(ctx,.5*(2*half)**2/6),
                    particlePositions=v,particleVelocities=v,particleMasses=s,particleUIDs=index,particleIndices=index,
                    particleBoundaryDistances=s,particleBoundaryNormals=v,ghostParticlePositions=v,
                    ghostParticleIndices=index,ghostParticleUIDs=index,ghostParticleBoundaryDistances=s,
                    ghostParticleBoundaryNormals=v,sdf=None,dynamic=bool(i),representation=geometry))
            scheme.rigidBodies = bodies

    if projected:
        module = import_module('warpSPH.modules.dfsph.composition')
        name = 'solveDFSPHProjection'
        solve = getattr(module,name)
        def record(*args,**kwargs):
            result = solve(*args,**kwargs)
            physical_solves.append((result.termination,float(result.error)))
            return result
        monkeypatch.setattr(module,name,record)

    def diagnostics(ctx,system):
        nonlocal previous
        state = system.state
        min_distance.append(float((radius-(state.positions-selected(ctx,center)).norm(dim=1)).min()))
        if mixed:
            outer,body = ctx.schemeConfig.rigidBodies
            velocity = torch.cat((body.linearVelocity,body.angularVelocity.reshape(1)))
            if previous is not None:
                loads = torch.stack((outer.load,body.load))
                assert bool(torch.isfinite(loads).all())
                mass = torch.stack((body.mass,body.mass,body.inertia))
                torch.testing.assert_close(velocity-previous,dt*body.load.sum(0)/mass,atol=atol,rtol=atol)
                local = state.positions-body.centerOfMass
                c,s = torch.cos(body.orientation),torch.sin(body.orientation)
                x,y = local.unbind(1)
                xy = torch.stack((c*x+s*y,-s*x+c*y),dim=1).abs()-half
                clearance = xy.clamp_min(0.).norm(dim=1)+xy.amax(dim=1).clamp_max(0.)
                min_distance.append(float(clearance.min()))
                exchanged.append(loads.clone())
            previous = velocity
        return {}

    case = Case(name='circularEnclosureRegression',scheme=scheme_name,description='Fluid in a circular enclosure',
                configureScheme=configure,buildSystem=build,initialConditions=initialize,diagnostics=diagnostics,
                defaults=WEAKLY_COMPRESSIBLE_DEFAULTS,params={**WEAKLY_COMPRESSIBLE_PARAMS,'soundSpeed':10.})
    overrides = {'dfsph':{'density':{'relaxationFactor':.25},
                          'divergence':{'relaxationFactor':.25}}} if projected else {}
    spec = CaseSpec(scheme=scheme_name,params=case.params).merged(**case.defaults).merged(
        nx=32,L=2.,n_h=4.,nSteps=steps,dt=dt,device=device,precision=precision,kernel='Wendland2',
        calibrateNormalization=projected,schemeOverrides=overrides,
        integrationScheme='semiImplicitEuler' if projected else 'rungeKutta2',execution='eager',cudaGraph=False,
        adaptiveDt=False,tLimit=None,plot=False,store=False,show=False,progress=False,quiet=True)
    result = run(case,spec)
    assert result.nSteps==steps and not result.diverged
    wall = result.ctx.schemeConfig._fluxbridgeWall
    wall.check()
    assert min(min_distance)>0.
    assert not result.velocityAlarms
    if mixed:
        assert len(exchanged)==steps
        assert all(bool((torch.stack(exchanged)[:,i,j].abs().max()>atol)) for i in range(2) for j in range(2))
    if projected:
        assert physical_solves and all(status=='converged' for status,_ in physical_solves),physical_solves
