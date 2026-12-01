"""Rigid-body acceleration on the wall rows of sampled bodies in registered cases.

The default mDBC closure extends the ghost pressure to the wall by
`rho0 (g - a_wall) . r_bg`, so the wall rows must carry their body's
acceleration `a_COM + alpha J r - omega^2 r` at each stage. The test checks
that input in the stage state the delta-SPH step returns, against the rigid
kinematics evaluated here in closed form from the returned pose, velocity and
the known body acceleration: the weight `g` of a falling body, or the analytic
acceleration of `drivenSquare`'s prescribed swing. The same holds for every
accepted state at the accepted time: finalization places the walls again.
The density closure itself is particle code and is not reimplemented.
"""

from dataclasses import replace
from importlib import import_module
import math

import pytest
import torch

pytestmark = pytest.mark.registered_case

GRAVITY = {"gravity": True, "gravityType": "Directional", "gravityMagnitude": 9.81}


def _run(case, tensor, monkeypatch, steps, params, initial=None):
    from warpSPH.runner import run

    like = tensor(0)
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta._deltaSPH_rhs
    stages, accepted, acceptedStates, setup = [], [], [], {}

    def rhs(system, dt, config, schemeConfig, *args, **kwargs):
        time = float(system.t)
        result = original(system, dt, config, schemeConfig, *args, **kwargs)
        update, state = result[0], result[2]
        copy = lambda value: value.detach().cpu().double().clone()
        stages.append(dict(
            t=time, rows=[(body.particleIndices.cpu(), body.ghostParticleIndices.cpu())
                          for body in state.rigidBodies],
            positions=copy(state.positions), poses=copy(state.bodyPoses), velocities=copy(state.bodyVelocities),
            wall=copy(state.boundaryAccelerations), rate=copy(update.dBodyVelocities)))
        setup.update(domain=config.domain, gravity=schemeConfig.gravityConfig, dt=config.dt)
        return result

    def initialConditions(ctx, system):
        case.initialConditions(ctx, system)
        if initial is not None:
            system.state = initial(system.state)
        setup.update(start=system.state.bodyPoses.cpu().double().clone())

    def acceptedStep(ctx, state, step):
        accepted.append((float(state.t), state.state.bodyPoses.cpu().double().clone(),
                         state.state.bodyVelocities.cpu().double().clone()))
        particles = state.state
        copy = lambda value: value.detach().cpu().double().clone()
        acceptedStates.append(dict(
            t=float(state.t), rows=[(body.particleIndices.cpu(), body.ghostParticleIndices.cpu())
                                    for body in particles.rigidBodies],
            positions=copy(particles.positions), poses=copy(particles.bodyPoses),
            velocities=copy(particles.bodyVelocities), wall=copy(particles.boundaryAccelerations),
            body=copy(particles.bodyAccelerations)))

    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    result = run(replace(case, initialConditions=initialConditions, acceptedStep=acceptedStep),
                 device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1], nSteps=steps,
                 cudaGraph=False, plot=False, video=False, store=False, show=False, progress=True,
                 quiet=True, params=params)
    assert not result.diverged and len(stages) == 2 * steps and len(accepted) == steps
    setup.update(acceptedStates=acceptedStates)
    return stages, accepted, setup


def _expected(stage, row, bodyAcceleration, domain):
    """Rigid kinematics `a + alpha J r - omega^2 r` on the body's wall and ghost rows."""
    wall, ghost = stage["rows"][row]
    lengths = (domain.max - domain.min).cpu().double()
    periodic = domain.periodic.cpu().bool()
    r = stage["positions"][wall] - stage["poses"][row, :2]
    r = torch.where(periodic, r - lengths * torch.round(r / lengths), r)
    omega, alpha = stage["velocities"][row, 2], bodyAcceleration[2]
    expected = bodyAcceleration[:2] + alpha * torch.stack((-r[:, 1], r[:, 0]), dim=1) - omega ** 2 * r
    scale = bodyAcceleration[:2].abs().max() + (omega ** 2 + alpha.abs()) * (
        r.norm(dim=1) + stage["positions"][wall].abs().max())
    return wall, ghost, expected, scale


def _checkWalls(stages, row, bodyAcceleration, domain, eps):
    for stage in stages:
        acceleration = bodyAcceleration(stage)
        wall, ghost, expected, scale = _expected(stage, row, acceleration, domain)
        tolerance = 16 * eps * scale[:, None]
        # Ghost rows carry the acceleration of their paired wall sample.
        for rows in (wall, ghost):
            error = (stage["wall"][rows] - expected).abs()
            assert (error <= tolerance).all(), (stage["t"], error.max(), tolerance.min())


@pytest.mark.parametrize("omega", [0.0, 1.0], ids=["fall", "spinning-fall"])
def test_falling_body_walls_carry_its_weight_acceleration(tensor, monkeypatch, omega):
    from warpSPH.cases import importCase

    def dynamic(state):
        bodies = (replace(state.rigidBodies[0], dynamic=True), *state.rigidBodies[1:])
        velocities = state.bodyVelocities.clone()
        velocities[0] = velocities.new_tensor([0.125, 0.0625, omega])
        return replace(state, rigidBodies=bodies, bodyVelocities=velocities)

    stages, _, setup = _run(importCase("movingObstacle"), tensor, monkeypatch, 4,
                            dict(GRAVITY, obstacleOmega=omega), dynamic)
    gravity = setup["gravity"]
    g = torch.tensor([float(c) for c in gravity.direction], dtype=torch.float64)[:2] * float(gravity.magnitude)
    weight = torch.cat((g, g.new_zeros(1)))
    eps = torch.finfo(tensor(0).dtype).eps
    _checkWalls(stages, 0, lambda stage: weight, setup["domain"], eps)
    # The accepted state carries the weight too, on the body and its walls.
    _checkWalls(setup["acceptedStates"], 0, lambda stage: weight, setup["domain"], eps)
    for state in setup["acceptedStates"]:
        assert ((state["body"][0] - weight).abs() <= 4 * eps * weight.abs().max()).all(), state["t"]
    if omega == 0.0:
        # Free fall: the walls accelerate with the fluid's gravity, so the
        # extension's g - a_wall vanishes on every row.
        for stage in stages:
            rows = torch.cat(stage["rows"][0])
            assert ((stage["wall"][rows] - g).abs() <= 4 * eps * g.abs().max()).all()


def test_driven_square_moves_with_its_prescribed_acceleration(tensor, monkeypatch):
    from warpSPH.cases import importCase

    case = importCase("drivenSquare")
    steps = 100
    params = {name: case.params[name] for name in ("oscillationAmplitude", "oscillationPeriod")}
    amplitude, omega = params["oscillationAmplitude"], 2 * math.pi / params["oscillationPeriod"]
    stages, accepted, setup = _run(case, tensor, monkeypatch, steps, {})
    eps = torch.finfo(tensor(0).dtype).eps
    swing = lambda t: torch.tensor([-amplitude * omega ** 2 * math.cos(omega * t), 0.0, 0.0], dtype=torch.float64)

    # Each stage: the wall rows and the body's rate carry a(t_stage).
    _checkWalls(stages, 0, lambda stage: swing(stage["t"]), setup["domain"], eps)
    peak = amplitude * omega ** 2
    # Each accepted state: the body and its walls carry a(t) at the accepted time.
    _checkWalls(setup["acceptedStates"], 0, lambda state: swing(state["t"]), setup["domain"], eps)
    for state in setup["acceptedStates"]:
        assert ((state["body"][0] - swing(state["t"])).abs() <= 4 * eps * peak).all(), state["t"]
    for stage in stages:
        assert ((stage["rate"][0] - swing(stage["t"])).abs() <= 4 * eps * peak).all(), stage["t"]

    # The accepted motion follows x = x0 - A + A cos(omega t), v = -A omega sin(omega t).
    # Symplectic Euler takes the midpoint acceleration for the velocity and the
    # trapezoid of the velocities for the position: truncation errors at most
    # t dt^2 A omega^4 / 24 and t dt^2 A omega^3 / 12 + t^2 dt^2 A omega^4 / 24.
    dt = float(setup["dt"])
    start = setup["start"][0]
    for n, (t, pose, velocity) in enumerate(accepted, start=1):
        x = start[0] - amplitude + amplitude * math.cos(omega * t)
        v = -amplitude * omega * math.sin(omega * t)
        velocityBound = t * dt ** 2 * amplitude * omega ** 4 / 24 + 4 * n * eps * amplitude * omega
        positionBound = (t * dt ** 2 * amplitude * omega ** 3 / 12 + t ** 2 * dt ** 2 * amplitude * omega ** 4 / 24
                         + 4 * n * eps * (abs(x) + amplitude) + t * velocityBound)
        assert abs(velocity[0, 0] - v) <= velocityBound, (n, velocity[0], v, velocityBound)
        assert abs(pose[0, 0] - x) <= positionBound, (n, pose[0], x, positionBound)
        assert (velocity[0, 1:] == 0).all() and pose[0, 1] == start[1] and pose[0, 2] == start[2]
    # The swing is resolved well above those bounds.
    assert abs(accepted[-1][1][0, 0] - start[0]) > 20 * positionBound
