"""Periodic fixed channel moments and physical actions across the authored cut."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from warpSPH.configurations.moduleConfigurations.gravity import GravityType
from warpSPH.enumTypes import ViscosityTerm
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
from warpSPHBoundaries import Body
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHCore import KernelFunctions
from wall_traces import edge_trace, half_plane_occupancy


@pytest.mark.parametrize("kernel,key", [
    (KernelFunctions.Wendland2, "w2"), (KernelFunctions.Wendland4, "w4"),
    (KernelFunctions.Wendland6, "w6"), (KernelFunctions.CubicSpline, "cubic"),
])
def test_periodic_morris_normalization_matches_discrete_shear(kernel, key):
    from warpSPH.modules.analyticBoundary.viscosityCalibration import morrisLatticeFactor
    from warpSPHBoundaries.kernels import KERNELS, peval

    terms = []
    for x in range(-3, 4):
        for y in range(-3, 4):
            distance = math.hypot(x, y)/4
            if 0 < distance < 1:
                for lo, hi, coefficients in KERNELS[key].pieces:
                    if lo <= distance < hi:
                        derivative = tuple(i*c for i, c in enumerate(coefficients) if i)
                        gradient = float(peval(derivative, distance))/math.pi
                        terms.append(-gradient*distance*y*y/(4**4*(distance**2+.0025)))
                        break
    assert morrisLatticeFactor(kernel, 4) == pytest.approx(math.fsum(terms), abs=5e-13)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision,budget", [("float32", 1e-5), ("float64", 1e-10)])
@pytest.mark.parametrize("kernel,key", [
    (KernelFunctions.Wendland2, "w2"), (KernelFunctions.Wendland4, "w4"),
    (KernelFunctions.Wendland6, "w6"), (KernelFunctions.CubicSpline, "cubic"),
])
@pytest.mark.parametrize("law", ["morris", "alpha"])
def test_fixed_periodic_wall_matches_plane_channel(device, precision, budget, kernel, key, law):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    wp.init()
    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)

    def rectangle_edges(lo, hi):
        return data([[[lo, 0.], [hi, 0.]], [[hi, 0.], [hi, .5]],
                     [[hi, .5], [lo, .5]], [[lo, .5], [lo, 0.]]])

    periodic = torch.tensor([True, False], dtype=torch.bool, device=device)
    false = torch.zeros_like(periodic)
    seams = torch.tensor([[1, 3]], dtype=torch.int32, device=device)
    tile, plane = rectangle_edges(-.5, .5), rectangle_edges(-2., 3.)
    channel = Geometry.polygon(wp.from_torch(tile), solid="outside", periodic_seams=wp.from_torch(seams))
    finite = Geometry.polygon(wp.from_torch(plane), solid="outside")
    state = SimpleNamespace(positions=data([[0., .03125], [1., .03125], [.984375, .453125],
                                            [.015625, .234375], [.015625, -.03125]]),
                            supports=data([.125]*5), densities=data([1., 1., .98, .97, 1.02]),
                            masses=data([.03125**2]*5),
                            velocities=data([[.25, .1], [.25, .1], [.21, -.2], [.3, -.1], [.24, -.2]]))
    def config(flags):
        return SimpleNamespace(dx=.03125, kernel=kernel, domain=SimpleNamespace(
            min=data([0., -.3125]), max=data([1., .8125]), periodic=flags))
    def scheme(geometry, centre=(0., 0.)):
        return SimpleNamespace(fluxbridgeBodies=(Body(geometry, centre=centre),),
            fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.), fluxbridgeWallBC="noSlip",
            wallViscosityClosure="mirror" if law == "morris" else "alphaMirror",
            gravityConfig=SimpleNamespace(active=False, type=GravityType.Directional,
                                          direction=[0., -1.], magnitude=0.),
            diffusionParams=SimpleNamespace(inviscid=law == "alpha", inviscidAlpha=.17, viscidNu=.017,
                    viscousTerm=ViscosityTerm.morris1997 if law == "morris" else ViscosityTerm.monaghanGingold),
            surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    sc = scheme(channel, (.5, 0.))
    sc.bodyForce = (.05, 0.)
    sc.bodyForceAtWall = False
    wall = resolveFluxBridgeWall(state, config(periodic), sc)
    height = [.03125, .03125, .453125, .234375, -.03125]
    distance = np.minimum(height, .5-np.asarray(height))
    normals = np.array([[0., 1., 0.], [0., 1., 0.], [0., -1., 0.],
                        [0., 1., 0.], [0., 1., 0.]])
    directions = data(-normals)
    wall.axes.assign(wp.from_torch(directions, dtype=wall.k.vec))
    pressure = data([.02, .02, .03, .05, .018])
    switch = data([1., 1., 1., 1., 1.])
    overlap = wall.evaluator.contact_device().solid_support
    wall.evaluator.sector_area_device(wall.axes, wall.halves, wall.area)
    wall.pressure(pressure, switch, state.densities)
    wall.viscosity(state, False)
    wall.shift(state, .2)
    wall.check()
    np.testing.assert_allclose(wall.distance.numpy(), distance, atol=budget, rtol=0)
    np.testing.assert_allclose(wall.normal.numpy(), normals, atol=budget, rtol=0)
    np.testing.assert_array_equal(wall.feature.numpy(), [0, 0, 2, 0, 0])
    np.testing.assert_array_equal(overlap.numpy(), [True, True, True, False, True])
    expected_area = .125**2*math.pi/6-distance[:3]**2*math.tan(math.pi/6)
    np.testing.assert_allclose(wall.area.numpy()[:3], expected_area, atol=budget*.125**2, rtol=budget)

    # Only the two infinite plates contribute after identifying the periodic cut.
    normal_gradient = np.asarray([edge_trace(.5-y, -.125, .125, .125, key)
                                  - edge_trace(y, -.125, .125, .125, key) for y in height])
    density = state.densities.cpu().numpy()
    expected_pressure = np.zeros((len(height), 2))
    expected_pressure[:, 1] = -2*pressure.cpu().numpy()*normal_gradient/density
    np.testing.assert_allclose(wall.output_views["pressure"].cpu(), expected_pressure,
                               atol=budget, rtol=budget)
    occupancy = np.asarray([half_plane_occupancy(y, .125, key)
                            + half_plane_occupancy(.5-y, .125, key) for y in height])

    if law == "morris":
        control = resolveFluxBridgeWall(state, config(false), scheme(finite))
        torch.testing.assert_close(control.viscosity(state, False), wall.output_views["viscosity"],
                                   atol=budget, rtol=budget)
    assert (wall.output_views["viscosity"][[0,1,2,4],0] < 0).all()
    for name in ("pressure", "viscosity", "shift"):
        out = wall.output_views[name]
        torch.testing.assert_close(out[0], out[1], atol=budget, rtol=budget)
        assert float(torch.linalg.vector_norm(out)) > 0.
        torch.testing.assert_close(out[3], data([0.,0.]), atol=budget, rtol=0)

    zero_pressure = data([0.]*5)
    off = wall.pressure(zero_pressure, switch, state.densities).clone()
    torch.testing.assert_close(off, torch.zeros_like(off), atol=0., rtol=0.)
    first = None
    for amplitude in (.05, .10):
        driven = scheme(channel, (.5, 0.))
        driven.bodyForce = (amplitude, 0.)
        driven.bodyForceAtWall = True
        with_wall_force = resolveFluxBridgeWall(state, config(periodic), driven)
        observed = with_wall_force.pressure(zero_pressure, switch, state.densities)
        # Tangential integration by parts gives M_xx = occupancy and M_xy = 0.
        expected = np.zeros((len(height), 2))
        expected[:, 0] = -amplitude*occupancy/density
        np.testing.assert_allclose(observed.cpu(), expected, atol=budget, rtol=budget)
        assert float(torch.linalg.vector_norm(observed)) > 0.
        if first is None:
            first = observed.clone()
        else:
            torch.testing.assert_close(observed, 2.*first, atol=budget, rtol=budget)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("precision,budget", [("float32", 1e-5), ("float64", 1e-10)])
@pytest.mark.parametrize("wall_bc", ["noSlip", "freeSlip"])
def test_michel_fixed_plate_characteristic(device, precision, budget, wall_bc):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    wp.init()

    def data(values):
        return torch.tensor(values, dtype=getattr(torch, precision), device=device)

    # The same lower plate at each side of the cut, the opposite upper plate,
    # empty support, exact support tangency, and a query inside the wall.
    y = [.09375, .09375, .40625, .25, .125, -.03125]
    h = .125
    edges = data([[[-.5, 0.], [.5, 0.]], [[.5, 0.], [.5, .5]],
                  [[.5, .5], [-.5, .5]], [[-.5, .5], [-.5, 0.]]])
    seams = torch.tensor([[1, 3]], dtype=torch.int32, device=device)
    geometry = Geometry.polygon(wp.from_torch(edges), solid="outside", periodic_seams=wp.from_torch(seams))
    state = SimpleNamespace(
        positions=data(list(zip([.015625, .984375, .984375, .015625, .984375, .015625], y))),
        velocities=data([[.6, .07], [.6, .07], [.6, -.07], [.6, .07], [.6, .07], [.6, .07]]),
        supports=data([h]*6), densities=data([1.]*6), masses=data([.03125**2]*6))
    config = SimpleNamespace(dx=.03125, kernel=KernelFunctions.Wendland2, domain=SimpleNamespace(
        min=data([0., -.3125]), max=data([1., .8125]),
        periodic=torch.tensor([True, False], device=device)))
    scheme = SimpleNamespace(fluxbridgeBodies=(Body(geometry, centre=(.5, 0.)),), fluxbridgeWallBC=wall_bc,
        fluid=SimpleNamespace(restDensity=1., fixedSoundSpeed=10.), wallViscosityClosure="alphaMirror",
        gravityConfig=SimpleNamespace(active=False, type=GravityType.Directional, direction=[0., -1.], magnitude=0.),
        diffusionParams=SimpleNamespace(inviscid=True, inviscidAlpha=.17, viscidNu=.017,
                                        viscousTerm=ViscosityTerm.monaghanGingold),
        surfaceDetectionConfig=SimpleNamespace(barecascoThreshold=math.pi/3))
    wall = resolveFluxBridgeWall(state, config, scheme)
    initial = data([.02, .02, .02, .7, .2, .02])
    result = initial.clone()

    def expected_characteristic():
        ref = initial.cpu().numpy().astype(float).copy()
        for i, (height, velocity) in enumerate(zip(y, state.velocities.cpu().numpy().astype(float))):
            normal_sign = 1 if height <= .25 else -1
            distance = min(height, .5-height)
            support = float(state.supports[i])
            if distance >= support:
                continue
            vx, vy = velocity
            rel = np.array([0., -2*vy] if wall_bc == "freeSlip" else [-2*vx, -vy])
            speed = np.linalg.norm(rel)
            if distance <= 0:
                ref[i] = max(ref[i], speed)
            elif speed:
                # Extrema of the directional linear functional occur at a
                # clipped arc endpoint or an admissible stationary direction.
                boundary = -normal_sign*distance/support
                tangent = math.sqrt(1-boundary**2)
                directions = [np.array([tangent, boundary]), np.array([-tangent, boundary])]
                for direction in (rel/speed, -rel/speed):
                    if normal_sign*(direction[1]-boundary) <= 0:
                        directions.append(direction)
                ref[i] = max(ref[i], max(abs(rel@direction) for direction in directions))
        return ref

    # Independent differentiation of the half-plane integrals reduces to
    # their line traces in units of inverse length.

    def expected_gradient():
        out = np.zeros((len(y), 2))
        for i, (height, support) in enumerate(zip(y, state.supports.cpu().numpy().astype(float))):
            d = min(height, .5-height)
            if abs(d) >= support:
                continue
            chord = math.sqrt(support**2-d**2)
            norm = 7/(math.pi*support**2)
            q0 = .03125/(1.897367*support)
            w0 = norm*(1-q0)**4*(1+4*q0)
            sign = -1 if height <= .25 else 1
            out[i,1] = sign*(edge_trace(d, -chord, chord, support)
                             + .2/(5*w0**4)*edge_trace(d, -chord, chord, support, power=5))
        return out

    for scale in (1., -.625, 0.):
        state.velocities = state.velocities*scale
        if scale == 0.:
            state.supports[2] = .0625
            wall.update(state)
        result.copy_(initial)
        actual = wall.characteristic(state, fluid=result)
        gradient = wall.shift(state, .2, volumeWeighted=True)
        assert actual is result
        np.testing.assert_allclose(result.cpu(), expected_characteristic(), rtol=budget, atol=budget*.02)
        torch.testing.assert_close(result[0], result[1], rtol=0., atol=0.)
        torch.testing.assert_close(result[3:5], initial[3:5], rtol=0., atol=0.)
        # The existing W and W⁵ gradient directs the negative Michel shift
        # into the fluid on either plate. Tangential residual uses the raw
        # physical magnitude, because the exact tangential component is zero.
        assert gradient[0,1] < 0
        assert gradient[2,1] >= 0
        reference_gradient = expected_gradient()
        np.testing.assert_allclose(gradient.cpu(), reference_gradient, rtol=budget,
                                   atol=budget*np.abs(reference_gradient).max())
        torch.testing.assert_close(gradient[0], gradient[1], rtol=budget, atol=0.)
        assert float(gradient[:,0].abs().max()) <= budget*float(gradient[:,1].abs().max())
        torch.testing.assert_close(gradient[3:5], data([[0., 0.]]*2), rtol=0., atol=0.)
    wall.check()

    # A new particle state is rejected until the wall is updated for it.
    state.positions = state.positions.clone()
    state.velocities = data([[.6, .07]]*len(y))
    with pytest.raises(RuntimeError, match="not updated for this particle state"):
        wall.characteristic(state, fluid=result)
    wall.update(state)
    result.copy_(initial)
    wall.characteristic(state, fluid=result)
    np.testing.assert_allclose(result.cpu(), expected_characteristic(), rtol=budget, atol=budget*.02)


def test_periodic_channel_registered_michel_and_plate_load_defaults(monkeypatch):
    from warpSPH.cases.boundaries.periodicChannel import periodicChannelCase
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPH.runner import getCase, run
    from warpSPH.runner.caseSpec import CaseSpec

    case = getCase('periodicChannel')
    assert case is periodicChannelCase
    assert case.params['shifting'] and case.params['shiftScheme'] == 'michel2022'
    assert case.params['measurePlateLoad']
    spec = CaseSpec(scheme=case.scheme, params={**case.params, 'wallRepresentation': 'fluxbridge'}).merged(**case.defaults).merged(
        nSteps=3, device='cpu', precision='float32', execution='eager', plot=False, store=False,
        show=False, video=False, progress=False, quiet=True)
    calls = []
    original = FluxBridgeWall.characteristic

    def characteristic(self, state, *, fluid=None):
        result = original(self, state, fluid=fluid)
        calls.append(float(result.max()))
        return result

    monkeypatch.setattr(FluxBridgeWall, 'characteristic', characteristic)
    run_result = run(case, spec)
    assert not run_result.diverged and len(run_result.trajectory) == 4
    assert len(calls) >= 3 and min(calls) > 0.
    final = run_result.trajectory[-1]
    assert final['plateLoad'] != 0.
    assert final['plateLoad'] == pytest.approx(final['platePressureLoad'] + final['plateViscousLoad'])
