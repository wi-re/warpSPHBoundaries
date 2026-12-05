"""Local surface geometry and the read-only impulse on registered obstacles."""

from dataclasses import replace
from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp
from warpSPHCore.wp_type_config import index_t, scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

from test_pressure_wall import _obstacle_probes
from test_registered_geometry import _maple_literal, maple
from test_wall_shift import _run


pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def _record_surface(rows: fb.InteractionRows, body: wp.array(dtype=index_t),
                    geometry: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    count = fb.interaction_count(rows, row)
    candidate = int(0)
    while candidate < count:
        contact = fb.body_surface_contact(rows, row, candidate)
        candidate = int(contact.end)
        if contact.body == body[row] and contact.active:
            geometry[row, 0] = scalar_t(1)
            geometry[row, 1] = contact.gap
            geometry[row, 2] = contact.normal[0]
            geometry[row, 3] = contact.normal[1]


@wp.kernel(enable_backward=False)
def _record_occupied_contact(rows: fb.InteractionRows, body: wp.array(dtype=index_t),
                             offsets: wp.array(dtype=vec2)):
    row = wp.tid()
    count = fb.interaction_count(rows, row)
    candidate = int(0)
    while candidate < count:
        contact = fb.body_contact(rows, row, candidate)
        candidate = int(contact.end)
        if contact.body == body[row] and contact.active:
            offsets[row] = contact.offset


def _reference(maple, records, dx):
    root = Path(__file__).resolve().parents[1]
    command = ('read "maple/63_signed_wall_contact.mpl":\nreportSurfaceImpulses('
               f'{_maple_literal(records)},{_maple_literal(dx)}):\nquit:\n')
    result = subprocess.run([maple, "-q"], input=command, cwd=root, text=True,
                            capture_output=True, timeout=90, check=True)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    rows = {}
    for line in result.stdout.splitlines():
        if line.startswith("IMPULSE "):
            _, index, *values = line.split()
            rows[int(index)] = list(map(float, values))
    assert set(rows) == set(range(len(records)))
    return torch.tensor([rows[row] for row in range(len(records))], dtype=torch.float64)


@pytest.mark.parametrize(("variant", "upper_kind"), [
    ("default", "discs"), ("circleBox", "polygons"), ("circleBox", "triangles"),
])
def test_registered_obstacle_contact_and_impulse(tensor, maple, variant, upper_kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.modules.mdbc.elementWall import elementWallImpulse
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    result, _ = _run(case, tensor, steps=2, probes=_obstacle_probes(upper_kind), params=params)
    assert result.state.elementWallImpulse.shape == result.state.state.velocities.shape
    state, config = result.state.state, result.ctx.config
    dx = config.dx
    support = state.supports[state.kinds == 0][0]
    shapes = obstacleGeometry(result.ctx)
    positions, velocity, observations, expected_bodies = [], [], [], []
    body_velocities = state.bodyVelocities.clone()

    # The controls do not enter the solver. They use its registered poses,
    # support and shape, and include pressure-contact zeros and a triangle seam.
    for body, (shape, radius, centre) in zip((-2, -1), shapes, strict=True):
        body += len(state.rigidBodies)
        cx, cy = centre
        body_velocities[body] = tensor([0.125, -0.5, 0.5])
        face = [(fraction * dx, 0., vx, 0.)
                for fraction, vx in ((0.125, -1.), (0., -1.), (-0.5, -1.),
                                     (0.25, -1.), (-0.5, 1.))]
        controls = face + [(-float(support) - dx, 0., -1., 0.)]
        if shape == "circle":
            distance = radius + dx / 8
            controls.append((0.6 * distance - radius, 0.8 * distance, -1., -1.))
        else:
            controls += [(-2 * dx, radius - 3 * dx, -1., 0.),
                         (dx / 16, radius + dx / 16, -1., -1.),
                         (0., radius, -1., -1.)]
        for x, y, vx, vy in controls:
            expected_bodies.append(body)
            positions.append([cx + radius + x, cy + y])
            velocity.append([vx, vy])
            observations.append((shape == "circle", list(centre), radius, body))

    positions, velocity = tensor(positions), tensor(velocity)
    supports = support.expand(len(positions)).clone()
    state = replace(state, positions=positions, velocities=velocity, supports=supports,
                    bodyVelocities=body_velocities,
                    kinds=torch.zeros(len(positions), device=positions.device, dtype=torch.int32))
    boundary = buildBoundaryAdjacency(state, config.domain, verletScale=config.verletScale)
    geometry = positions.new_zeros((len(positions), 4))
    ids = wp.array(expected_bodies, dtype=index_t, device=wp.device_from_torch(positions.device))
    boundary.evaluate(dict.fromkeys(boundary.lists, _record_surface), positions, supports,
                      config.domain, inputs=(ids,), outputs=(wp.from_torch(geometry),))
    offsets = positions.new_zeros(positions.shape)
    boundary.evaluate(dict.fromkeys(boundary.lists, _record_occupied_contact), positions, supports,
                      config.domain, inputs=(ids,), outputs=(wp.from_torch(offsets, dtype=vec2),))
    impulse = elementWallImpulse(boundary, state, config)

    records = [[q, u, centre, radius, state.bodyPoses[body].tolist(),
                body_velocities[body].tolist(), float(support), disc]
               for q, u, (disc, centre, radius, body) in zip(
                   positions.tolist(), velocity.tolist(), observations, strict=True)]
    expected = _reference(maple, records, dx)
    active = expected[:, 0].bool()
    assert active.any() and (~active).any()
    assert (expected[:, 4:].norm(dim=1) > 0.1).sum() >= 6
    eps = torch.finfo(positions.dtype).eps
    geometry, impulse = geometry.cpu().double(), impulse.cpu().double()
    torch.testing.assert_close(geometry[:, 0], expected[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(geometry[active, 1], expected[active, 1], rtol=0, atol=64 * eps * dx)
    torch.testing.assert_close(geometry[active, 2:4], expected[active, 2:4], rtol=0, atol=64 * eps)
    occupied = -expected[active, 1:2].clamp_min(0) * expected[active, 2:4]
    torch.testing.assert_close(offsets.cpu().double()[active], occupied, rtol=0, atol=64 * eps * dx)
    torch.testing.assert_close(impulse, expected[:, 4:], rtol=0, atol=256 * eps)


def test_triangle_impulse_requires_exposed_edges_at_setup(tensor):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params

    def probes(ctx, state):
        disc, (body, pose, source) = _obstacle_probes("triangles")(ctx, state)
        points = body.discretization.points
        triangles = points.view(scalar_t).reshape((points.shape[0], 3, 2))
        unspecified = replace(body, discretization=fb.Discretization("triangles", triangles))
        return [disc, (unspecified, pose, source)]

    with pytest.raises(NotImplementedError, match="Signed triangle contact requires authored exposed edges"):
        _run(case, tensor, steps=1, probes=probes, params=params)
