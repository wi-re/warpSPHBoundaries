"""Body-local wall laws, periodic velocity and sticky status at the solver entry point."""
from types import SimpleNamespace as NS

import pytest
import torch
import warp as wp

from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import updateFluxBridgeWall
from warpSPHBoundaries import Body
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore import KernelFunctions
from warpSPHCore.type_config import get_torch_precision


@pytest.fixture(params=['cpu', 'cuda:0'])
def scene(request):
    device = request.param
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    def tensor(values):
        return torch.tensor(values, dtype=get_torch_precision(), device=device)
    state = NS(positions=tensor([[0,0],[0,0]]), supports=tensor([.125,.25]),
               velocities=tensor([[-1,-.5],[-1,-.5]]), masses=tensor([.01,.01]), densities=tensor([1,1]))
    config = NS(domain=NS(min=tensor([-1,-1]), max=tensor([1,1]), dim=2,
                          periodic=torch.tensor([True,False],device=device)), dx=.0625,
                kernel=KernelFunctions.Wendland2, n_h=4.)
    scheme = NS(fluid=NS(restDensity=1.,fixedSoundSpeed=10.), shiftProperties=NS(active=False),
                gravityConfig=NS(type=GravityType.Directional,active=False,direction=[0.,-1.],magnitude=0.),
                diffusionParams=NS(inviscid=False,inviscidAlpha=.01,viscidNu=.017),
                surfaceDetectionConfig=NS(barecascoThreshold=1.),wallViscosityClosure='mirror')
    vertices = tensor([[-.04,-.04],[.04,-.04],[.04,.04],[-.04,.04]])
    geometry = Geometry.polygon(wp.from_torch(torch.stack((vertices,vertices.roll(-1,0)),1).contiguous()))
    return state, config, scheme, tensor, geometry


def test_wall_force_parts_follow_declaration_order(scene):
    state, config, scheme, tensor, geometry = scene
    walls = [Body(geometry,centre=(-.125,0)), Body(geometry,centre=(0,-.125))]
    def evaluate(declarations):
        wall = updateFluxBridgeWall(state,config,NS(**vars(scheme),fluxbridgeBodies=declarations))
        total, parts = wall.viscosity(state,True,returnParts=True)
        pressures = wall.pressure(tensor([1,1]),tensor([1,1]),state.densities,perBody=True)
        wall.check()
        return total, parts, pressures
    singles = [evaluate([w]) for w in walls]
    for order in ((0,1),(1,0)):
        total, parts, pressures = evaluate([walls[i] for i in order])
        torch.testing.assert_close(parts,torch.stack([singles[i][0] for i in order]))
        torch.testing.assert_close(total,parts.sum(0))
        torch.testing.assert_close(pressures,torch.cat([singles[i][2] for i in order]))
        assert total[1,0] > 0 and total[1,1] > 0


def test_mixed_wall_is_periodic_and_keeps_velocity_failure(scene):
    state, config, scheme, tensor, geometry = scene
    state.positions = tensor([[0,.25],[2,.25]])
    state.velocities.zero_()
    state.rigidPose, state.rigidVelocity = tensor([[0,0,0]]), tensor([[0,0,1]])
    scheme.rigidBodies = [NS(representation=Geometry.discs(wp.from_torch(tensor([[0,0]])),
                                                            wp.from_torch(tensor([.25]))))]
    scheme.fluxbridgeBodies = [Body(geometry,centre=(.75,0))]
    scheme.fluxbridgeWallBC,scheme.wallViscosityClosure = 'noSlip','noslipMoment'
    scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
    wall = updateFluxBridgeWall(state,config,scheme)
    assert wall.bodies.count == 2 and wall.rigid_loads.shape == (2,1,3)
    impulse = wall.impulse(state,config.dx)
    torch.testing.assert_close(impulse,torch.zeros_like(impulse))
    state.pressures = tensor([1,1])
    state.kinds = torch.zeros(2,dtype=torch.int32,device=state.positions.device)
    state.surfaceIndicators = torch.zeros_like(state.kinds)
    wall.prepare_rigid_rhs(state)
    parts = wall.pressure(state.pressures,tensor([1,1]),state.densities,perBody=True)
    assert parts.shape == (2,2,2)
    torch.testing.assert_close(parts.sum(0),wall.output_views['pressure'])
    wall.check()
    state.rigidVelocity[0,0] = float('nan')
    wall.update_body_velocities(state)
    assert torch.isnan(wp.to_torch(wall.evaluator.contact.velocity)).all()
    state.rigidVelocity.zero_()
    assert updateFluxBridgeWall(state,config,scheme) is wall
    with pytest.raises(ValueError,match='status 4'):
        wall.check()
    wall.check()


def test_physical_failure_survives_output_reuse(scene):
    state, config, scheme, tensor, geometry = scene
    scheme.fluxbridgeBodies = [Body(geometry,centre=(-.1,0))]
    scheme.wallViscosityClosure, scheme.fluxbridgeWallBC = 'noslipMoment','noSlip'
    scheme.complementMoments = False
    wall = updateFluxBridgeWall(state,config,scheme)
    state.densities.zero_()
    assert torch.isnan(wall.no_slip_viscosity(state,torch.zeros_like(state.velocities))).any()
    state.densities.fill_(1)
    wall.no_slip_viscosity(state,torch.zeros_like(state.velocities))
    with pytest.raises(ValueError,match='status 6'):
        wall.check()

def test_stationary_search_follows_support_changes(scene):
    state, config, scheme, tensor, geometry = scene
    scheme.fluxbridgeBodies = [Body(geometry,centre=(-.125,0))]
    wall = updateFluxBridgeWall(state,config,scheme)
    search = wall.evaluator.groups[0].search
    generation = int(search.generation.numpy()[0])
    expected = wp.to_torch(wall.evaluator['occupancy']).clone()
    state.supports.copy_(state.supports.flip(0))
    wall.update(state).check()
    assert int(search.generation.numpy()[0]) == generation
    torch.testing.assert_close(wp.to_torch(wall.evaluator['occupancy']),expected.flip(0))
    for support in (.375,.125):
        state.supports.fill_(support)
        wall.update(state).check()
        assert int(search.generation.numpy()[0]) > generation
        generation = int(search.generation.numpy()[0])
        torch.testing.assert_close(wp.to_torch(wall.slots.radius),tensor([support]))
