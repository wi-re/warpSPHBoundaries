"""The same static solid at the automatic delta-SPH wall entry point."""
import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPHBoundaries import Body
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore import KernelFunctions


def array_view(array):
    return torch.from_dlpack(wp.to_dlpack(array))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision,budget", [("float32", 1e-5), ("float64", 1e-10)])
@pytest.mark.parametrize("wall_bc", ["freeSlip", "noSlip"])
@pytest.mark.parametrize("kernel", [
    KernelFunctions.Wendland2, KernelFunctions.Wendland4,
    KernelFunctions.Wendland6, KernelFunctions.CubicSpline,
], ids=lambda kernel: kernel.name)
@pytest.mark.parametrize("morris", [False, True], ids=["laplacian", "morris"])
def test_fixed_typed_triangle_mirror_matches_polygon(device, precision, budget, wall_bc, kernel, morris):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)

    corners = data([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]])
    element_indices = torch.tensor([[0, 1, 2], [0, 2, 3]], device=device)
    edge_indices = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], device=device)
    vertices = corners[element_indices].contiguous()
    edges = corners[edge_indices].contiguous()
    sides = wp.array([0, 1, 4, 5], dtype=wp.int32, device=device)
    polygon = Geometry.polygon(wp.from_torch(edges))
    triangles = Geometry(wp.from_torch(vertices), 2, boundary_sides=sides)
    state = SimpleNamespace(positions=data([[-.3125, .03125], [.03125, .3125], [.3125, .28125],
                                           [.0625, .21875], [.625, -.125]]),
        supports=data([.1875]*5), densities=data([1., .97, 1.02, 1., 1.]),
        velocities=data([[.4, .1], [.15, -.4], [-.3, -.3], [.1, -.25], [-.1, .1]]))
    config = SimpleNamespace(dx=.0625, kernel=kernel, domain=SimpleNamespace(
        min=data([-1., -1.]), max=data([1., 1.]),
        periodic=torch.zeros(2, dtype=torch.bool, device=device)))
    scheme = SimpleNamespace(fluxbridgeBodies=(Body(polygon),),
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.), wallViscosityClosure="mirror", fluxbridgeWallBC=wall_bc,
        gravityConfig=SimpleNamespace(active=False, type=GravityType.Directional, direction=[0., -1.], magnitude=0.),
        diffusionParams=SimpleNamespace(inviscid=False, inviscidAlpha=.17, viscidNu=.017),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    if morris:
        scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
    baseline = resolveFluxBridgeWall(state, config, SimpleNamespace(**vars(scheme)))
    scheme.fluxbridgeBodies = (Body(triangles),)
    wall = resolveFluxBridgeWall(state, config, scheme)
    assert wall.bodies.bodies[0].geometry is triangles and baseline.bodies.bodies[0].geometry is polygon
    assert wall.evaluator.terms == baseline.evaluator.terms
    assert wall.evaluator.terms == ('occupancy', 'gradient', 'first_moment_gradient', 'cone_gradient', 'hessian',
                                    'support', 'power5_gradient') + (('morris',) if morris else ())
    axes = data([[1., 0., 0.], [0., -1., 0.], [-1., -1., 0.], [0., 1., 0.], [-1., 0., 0.]])
    pressures = data([.3, -.04, .13, .08, .2])
    pressure_switch = data([1., -1., 1., 1., 1.])
    for selected in (baseline, wall):
        selected.axes.assign(wp.from_torch(axes, dtype=selected.k.vec))
        selected.evaluator.sector_area_device(selected.axes, selected.halves, selected.area)
        selected.pressure(pressures, pressure_switch, state.densities)
        selected.viscosity(state, True)
        selected.impulse(state, config.dx)
        selected.check()

    expected_distance = data([.0625, .0625, math.hypot(.0625, .03125), -.03125, .375])
    torch.testing.assert_close(array_view(wall.distance), expected_distance, atol=budget, rtol=0)
    torch.testing.assert_close(array_view(wall.normal), array_view(baseline.normal), atol=budget, rtol=0)
    torch.testing.assert_close(array_view(wall.feature), array_view(baseline.feature), atol=0, rtol=0)
    torch.testing.assert_close(array_view(wall.normal)[0], data([-1., 0., 0.]), atol=budget, rtol=0)
    torch.testing.assert_close(array_view(wall.normal)[3], data([0., 1., 0.]), atol=budget, rtol=0)
    torch.testing.assert_close(array_view(wall.area), array_view(baseline.area), atol=budget*.1875**2, rtol=budget)
    expected_sector = .1875**2 * math.pi/6 - .0625**2 * math.tan(math.pi/6)
    torch.testing.assert_close(array_view(wall.area)[0], data(expected_sector), atol=budget*.1875**2, rtol=budget)
    assert float(array_view(wall.area)[-1]) == 0.

    scales = data([.1875**(-request.scale) for request in wall.evaluator.requests])
    torch.testing.assert_close(array_view(wall.evaluator.values)*scales,
                               array_view(baseline.evaluator.values)*scales, atol=budget, rtol=budget)
    for action in ("pressure", "viscosity", "impulse"):
        torch.testing.assert_close(wall.output_views[action], baseline.output_views[action], atol=budget, rtol=budget)
        assert torch.linalg.vector_norm(wall.output_views[action]).item() > 0.
        torch.testing.assert_close(wall.output_views[action][-1], data([0., 0.]), atol=budget, rtol=0)

    normals = array_view(baseline.normal)[:, :2].double()
    velocity = state.velocities.double()
    vn = (velocity*normals).sum(dim=1)
    coefficient = .017
    if morris:
        relative = vn[:, None]*normals if wall_bc == "freeSlip" else velocity
        expected = (4*coefficient*array_view(baseline.evaluator['morris']).double())[:, None]*relative
    else:
        relative = vn.clamp_max(0)[:, None]*normals if wall_bc == "freeSlip" else velocity
        hessian = array_view(baseline.evaluator['hessian']).double()
        expected = (-2*coefficient*(hessian[:,0]+hessian[:,2])
                    /state.densities.double())[:,None]*relative
    torch.testing.assert_close(wall.output_views['viscosity'].double(), expected, atol=budget, rtol=budget)
    assert float((wall.output_views['viscosity'][0]*state.velocities[0]).sum()) < 0.
    assert float(wall.output_views['impulse'][3, 1]) > 0.

    # At the top-right corner the rays into the solid have two nonpositive
    # components. An axis along (1,-1) attains 1 on either incident edge.
    state.positions[-1] = corners[2]
    axes[-1] = data([1., -1., 0.])
    speeds = []
    for selected in (baseline, wall):
        speed = data([.02]*len(axes))
        selected.update(state)
        selected.axes.assign(wp.from_torch(axes, dtype=selected.k.vec))
        selected.evaluator.directional_speed_device(selected.axes, wp.from_torch(speed))
        torch.testing.assert_close(speed[-1], data(1.), atol=budget, rtol=budget)
        speeds.append(speed)
    torch.testing.assert_close(*speeds, atol=budget, rtol=budget)

    scheme = SimpleNamespace(**{k:v for k,v in vars(scheme).items() if k != "_fluxbridgeWall"})
    scheme.fluxbridgeBodies = (Body(Geometry(wp.from_torch(vertices), 2)),)
    with pytest.raises(NotImplementedError, match="authored exterior boundary_sides"):
        resolveFluxBridgeWall(state, config, scheme)
    seams = wp.array([[3, 1]], dtype=wp.int32, device=device)
    scheme.fluxbridgeBodies = (Body(Geometry(wp.from_torch(vertices), 2, boundary_sides=sides,
                                            periodic_seams=seams)),)
    with pytest.raises(NotImplementedError, match="require a periodic search"):
        resolveFluxBridgeWall(state, config, scheme)
