"""Dynamic rigid bodies under their weight in registered delta-SPH cases.

The cases run through warpSPH's runner with directional gravity. The test only
observes the stage loads the delta-SPH step returns and the accepted states,
and compares body motion and weight against Maple's exact solution
(`maple/29_body_trajectory.mpl`) on the same representable inputs. The
pressure channel measures the fluid's load (`test_pressure_loads.py`); the
exact trajectories show that it never moves a body.
"""

from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path
import subprocess

import pytest
import torch

from test_registered_geometry import _maple_literal, _obstacle_body, maple  # noqa: F401

pytestmark = pytest.mark.registered_case

GRAVITY = {"gravity": True, "gravityType": "Directional", "gravityMagnitude": 9.81}
STEPS = 60


def _bodies(ctx, state, case_name):
    """Make roster bodies dynamic, add an element body and set start velocities.

    movingObstacle: the spinning sampled obstacle falls. obstaclePair: the
    sampled disc falls, the sampled box keeps a prescribed velocity, and an
    added element body of another mass falls beside them.
    """
    bodies = list(state.rigidBodies)
    velocities = state.bodyVelocities.clone()
    poses = state.bodyPoses
    bodies[0] = replace(bodies[0], dynamic=True)
    velocities[0, :2] = velocities.new_tensor([0.125, 0.0625])
    if case_name == "obstaclePair":
        velocities[0, 2] = 0.5
        velocities[1] = velocities.new_tensor([-0.0625, 0.03125, 0.25])
        half = ctx.spec.L / 16
        probe, pose, _ = _obstacle_body(state, 1, "polygons", (half, half), (ctx.spec.L / 4, 0.0))
        probe.bodyID = len(bodies)
        probe.mass = velocities.new_tensor(2.0)
        probe.inertia = velocities.new_tensor(0.5)
        probe.dynamic = True
        bodies.append(probe)
        poses = torch.cat((poses, pose[None]))
        velocities = torch.cat((velocities, velocities.new_tensor([[0.0, 0.25, -1.0]])))
    from warpSPH.rigidBody import withRoster

    return withRoster(state, bodies, bodyPoses=poses, bodyVelocities=velocities,
                      bodyAccelerations=torch.zeros_like(poses))


def _run(case_name, tensor, monkeypatch):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration, run

    like = tensor(0)
    case = importCase(case_name)
    params = dict(GRAVITY)
    if case_name == "obstaclePair":
        variant = RunConfiguration(case=case.name, variant="circleBox")
        params = dict(variant.resolve(case).params, **GRAVITY)
    observed = {"loads": [], "states": []}
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta._deltaSPH_rhs

    def rhs(*args, **kwargs):
        result = original(*args, **kwargs)
        observed["loads"].append(result[-1].bodies.detach().cpu().clone())
        observed.setdefault("measured", []).append(result[-1].measured.detach().cpu().clone())
        return result

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        system.state = _bodies(ctx, system.state, case_name)
        state = system.state
        gravity = ctx.schemeConfig.gravityConfig
        assert gravity.active
        observed.update(
            dt=ctx.config.dt,
            poses=state.bodyPoses.tolist(), velocities=state.bodyVelocities.tolist(),
            masses=[body.mass.item() for body in state.rigidBodies],
            inertias=[body.inertia.item() for body in state.rigidBodies],
            dynamic=[bool(body.dynamic) for body in state.rigidBodies],
            sampled=[body.discretization is None for body in state.rigidBodies],
            gravity=[Fraction(float(component)) * Fraction(float(gravity.magnitude))
                     for component in gravity.direction],
        )

    def accepted(ctx, state, step):
        assert ctx.config.dt == observed["dt"]
        particles = state.state
        centroids = {}
        for row, body in enumerate(particles.rigidBodies):
            if body.discretization is None:
                wall = particles.positions[body.particleIndices]
                weight = body.particleMasses[:, None]
                centroids[row] = ((weight * wall).sum(0) / weight.sum()).cpu()
        observed["states"].append((step, particles.bodyPoses.cpu().clone(),
                                   particles.bodyVelocities.cpu().clone(), centroids))

    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    result = run(replace(case, initialConditions=initial_conditions, acceptedStep=accepted),
                 device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                 nSteps=STEPS, cudaGraph=False, plot=False, video=False, store=False,
                 show=False, progress=True, quiet=True, params=params)
    assert not result.diverged and [state[0] for state in observed["states"]] == list(range(1, STEPS + 1))
    return observed


def _exact(maple, observed):
    """Maple's pose, velocity and weight for every body at every accepted step."""
    root = Path(__file__).resolve().parents[1] / "maple"
    times = [Fraction(float(observed["dt"])) * step for step in range(1, STEPS + 1)]
    arguments = [_maple_literal(observed[name]) for name in ("poses", "velocities", "masses", "inertias")]
    arguments.append("[" + ",".join(map(str, observed["gravity"])) + "]")
    arguments.append(_maple_literal(observed["dynamic"]))
    arguments.append("[" + ",".join(map(str, times)) + "]")
    source = f'read "{root / "29_body_trajectory.mpl"}":\ncheckBodies({",".join(arguments)}):\nquit:\n'
    output = subprocess.run([maple, "-q"], input=source, text=True, capture_output=True,
                            check=True, timeout=300)
    assert not output.stderr, output.stderr
    assert output.stdout.endswith("bodies-complete\n"), output.stdout[-2000:]
    count = len(observed["masses"])
    states = torch.full((STEPS, count, 3, 2), float("nan"), dtype=torch.float64)
    weights = torch.full((count, 3), float("nan"), dtype=torch.float64)
    for line in output.stdout.splitlines():
        fields = line.split(",")
        if fields[0] == "state":
            step, body, component = map(int, fields[1:4])
            states[step, body, component] = torch.tensor(list(map(float, fields[4:])), dtype=torch.float64)
        elif fields[0] == "weight":
            weights[int(fields[1])] = torch.tensor(list(map(float, fields[2:])), dtype=torch.float64)
    assert torch.isfinite(states).all() and torch.isfinite(weights).all()
    return states, weights, float(times[-1])


@pytest.mark.parametrize("case_name", ["movingObstacle", "obstaclePair"])
def test_dynamic_bodies_fall_under_their_weight(tensor, maple, monkeypatch, case_name):
    from warpSPH.rigidBody.loads import BodyLoadChannel

    observed = _run(case_name, tensor, monkeypatch)
    states, weights, duration = _exact(maple, observed)
    eps = torch.finfo(tensor(0).dtype).eps
    if case_name == "obstaclePair":
        # A falling sampled disc, a prescribed sampled box and a falling polygon probe.
        expected_dynamic, expected_sampled = [True, False, True], [True, True, False]
    else:
        expected_dynamic, expected_sampled = [True], [True]
    assert observed["dynamic"] == expected_dynamic
    assert observed["sampled"] == expected_sampled
    dynamic = torch.tensor(expected_dynamic)
    sampled = torch.tensor(expected_sampled)
    pressure = BodyLoadChannel.pressure
    viscous = BodyLoadChannel.viscous
    weight = BodyLoadChannel.gravity
    channels = len(BodyLoadChannel)

    assert len(observed["loads"]) == 2 * STEPS
    for load, measured in zip(observed["loads"], observed["measured"], strict=True):
        load = load.double()
        assert load.shape == (len(dynamic), channels, 3) and torch.isfinite(load).all()
        assert (load[sampled, viscous] == 0).all(), "Sampled viscous loads are unmeasured"
        assert (load[~sampled, viscous, 2] == 0).all(), "Mirror viscosity supplies only force"
        assert (load[:, weight, 2] == 0).all(), "Weight has no torque about the centre of mass"
        assert ((load[dynamic, weight] - weights[dynamic]).abs() <= 4 * eps * weights[dynamic].abs()).all()
        assert (load[~dynamic, weight] == 0).all(), "A prescribed body takes no weight"

        assert measured.shape == (len(dynamic), channels) and measured.dtype == torch.bool
        assert measured[:, pressure].all()
        assert torch.equal(measured[:, viscous], ~sampled)
        assert torch.equal(measured[:, weight], dynamic)

    # Require a resolved force witness in each measured fluid channel. Use
    # the independent weight scale and the same rounding factor as above.
    loads = torch.stack(observed["loads"])
    weight_scale = weights[:, :2].abs().amax(dim=1)
    pressure_peaks = loads[:, :, pressure, :2].abs().amax(dim=(0, 2))
    assert (pressure_peaks > 4 * eps * weight_scale.max()).all(), pressure_peaks
    if case_name == "obstaclePair":
        probe_peaks = loads[:, ~sampled, viscous, :2].abs().amax(dim=(0, 2))
        assert (probe_peaks > 4 * eps * weight_scale[~sampled]).all(), probe_peaks

    # Rounding of STEPS accepted updates, each a few additions on the pose
    # and velocity.
    velocity_tolerance = 4 * STEPS * eps * states[..., 1].abs().amax(dim=0)
    pose_tolerance = (4 * STEPS * eps * states[..., 0].abs().amax(dim=0)
                      + duration * velocity_tolerance)
    # The measured pressure impulse on each dynamic sampled body would leave
    # the exact trajectory if it moved the body.
    moving = dynamic & sampled
    impulse = sum(load.double()[:, pressure, :2] for load in observed["loads"][1::2]) * float(observed["dt"])
    masses = torch.tensor(observed["masses"], dtype=torch.float64)
    assert ((impulse[moving].abs().amax(dim=1) / masses[moving])
            > 100 * velocity_tolerance[moving, :2].amax(dim=1)).all()
    gravity = torch.tensor([float(value) for value in observed["gravity"]], dtype=torch.float64)
    fall = 0.5 * gravity.abs().max() * duration ** 2
    assert fall > 100 * pose_tolerance[dynamic, :2].max()

    for step, poses, velocities, centroids in observed["states"]:
        expected = states[step - 1]
        assert ((poses.double() - expected[..., 0]).abs() <= pose_tolerance).all(), (step, poses, expected[..., 0])
        assert ((velocities.double() - expected[..., 1]).abs() <= velocity_tolerance).all(), (
            step, velocities, expected[..., 1])
        # The sampled wall particles move with their body.
        for row, centroid in centroids.items():
            wall_tolerance = pose_tolerance[row, :2] + 64 * eps * states[..., :2, 0].abs().max()
            assert ((centroid.double() - expected[row, :2, 0]).abs() <= wall_tolerance).all(), (
                step, row, centroid, expected[row, :2, 0])


def _bits(value):
    return value.contiguous().view(torch.uint8)


def test_sampled_body_state_checkpoint_matches_uninterrupted_run(tensor, tmp_path):
    """Restart restores the accepted state exactly and continues the run.

    The restored state must equal the checkpointed one bitwise: that is what
    restart owns. After the next step, time and body kinematics (weight or a
    prescribed motion, independent of fluid sums) stay bitwise. Restart
    rebuilds the neighbour list, so fluid sums run in another order; that
    changes each field by about (neighbour count) * eps of its peak. The fluid
    bound sqrt(eps) of the peak sits far above that and far below the O(1)
    relative error of a broken restore (missing wall rows, bodies or fields).
    """
    from warpSPH.cases import importCase
    from warpSPH.runner import run

    like = tensor(0)
    case = importCase("movingObstacle")
    options = dict(device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                   cudaGraph=False, plot=False, video=False,
                   show=False, progress=False, quiet=True)
    first = run(case, nSteps=1, store=True, storeMode="states", exportRoot=str(tmp_path), **options)
    checkpoint = Path(first.exportPath) / "trajectory" / "finalState.h5"
    restored = run(case, nSteps=0, store=False, resumeFrom=str(checkpoint), **options)
    resumed = run(case, nSteps=1, store=False, resumeFrom=str(checkpoint), **options)
    uninterrupted = run(case, nSteps=2, store=False, **options)

    assert not first.diverged and not resumed.diverged and not uninterrupted.diverged
    bodies = ("bodyPoses", "bodyVelocities", "bodyAccelerations")
    fluid = ("positions", "velocities", "densities", "pressures")
    assert torch.equal(restored.state.t, first.state.t)
    for field in bodies + fluid:
        actual, expected = (getattr(r.state.state, field) for r in (restored, first))
        assert torch.equal(_bits(actual), _bits(expected)), field

    assert resumed.state.t > first.state.t
    assert torch.equal(resumed.state.t, uninterrupted.state.t)
    for field in bodies:
        actual, expected = (getattr(r.state.state, field) for r in (resumed, uninterrupted))
        assert torch.equal(_bits(actual), _bits(expected)), field
    bound = torch.finfo(like.dtype).eps ** 0.5
    for field in fluid:
        actual, expected = (getattr(r.state.state, field) for r in (resumed, uninterrupted))
        peak = expected.abs().max()
        assert peak > 0, field
        assert (actual - expected).abs().max() <= bound * peak, field
    assert not torch.equal(first.state.state.bodyPoses, uninterrupted.state.state.bodyPoses)
