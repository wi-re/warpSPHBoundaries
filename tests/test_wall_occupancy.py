"""Qualify public C2 occupancy over the registered obstaclePair solids."""

from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb

from test_pressure_wall import _obstacle_probes
from test_registered_geometry import _maple_literal, maple
from test_wall_shift import _run

pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def _occupancies(rows: fb.InteractionRows, kernel: int, result: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    for candidate in range(fb.interaction_count(rows, row)):
        hit = fb.element_interaction(rows, row, candidate)
        if hit.active:
            result[row, int(hit.element)] = fb.kernel_occupancy(rows, row, hit, kernel)


def _reference(maple, solids, queries, supports):
    root = Path(__file__).resolve().parents[1]
    shapes = ",".join(f'["{kind}",{",".join(map(_maple_literal, geometry))}]'
                      for kind, geometry in solids)
    source = rf"""read "maple/moment_reference.mpl":
Digits := 50:
solids := [{shapes}]:
queries := {_maple_literal(queries)}:
supports := {_maple_literal(supports)}:
for i to nops(queries) do
    for j to nops(solids) do
        m := MomentReference:-Moment(solids[j], queries[i], supports[i], "Wendland2", "W", [0,0]):
        printf("MASS %d %d %.30e\n",i-1,j-1,evalf(m)):
    end do:
end do:
quit:
"""
    result = subprocess.run([maple, "-q"], input=source, cwd=root, text=True,
                            capture_output=True, check=True, timeout=180)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    expected = torch.full((len(queries), len(solids)), float("nan"), dtype=torch.float64)
    for line in result.stdout.splitlines():
        if line.startswith("MASS "):
            _, row, disc, value = line.split()
            expected[int(row), int(disc)] = float(value)
    assert expected.isfinite().all()
    return expected


@pytest.mark.parametrize("kind", ["triangles", "discs"])
def test_c2_occupancy_on_registered_solids(tensor, maple, kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    variant = "default" if kind == "discs" else "circleBox"
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes(kind))
    state, config = result.state.state, result.ctx.config
    group = result.state.boundaryAdjacency.groups[kind]
    _, radius, centre = obstacleGeometry(result.ctx)[int(kind == "triangles")]
    fluid = state.kinds == 0
    positions, support = state.positions[fluid], state.supports[fluid][0]
    origin = tensor(centre)
    local = positions - origin
    distance = (local.norm(dim=1) if kind == "discs" else local.abs().amax(dim=1)) - radius
    near = positions[(distance > 0) & (distance < support)]
    assert len(near) > 16
    # Resolve exterior fluid, exact contact, both support tangencies and
    # centred overlap. The wider support controls test R < h without changing
    # the registered simulation or its other disc term requests.
    offsets = radius + support * tensor([-1.125, -1., -0.25, 0., 0.5, 31/32, 1.])
    axis = tensor([1., 0.])
    selected = near[::len(near) // 12]
    queries = torch.cat((selected, origin + offsets[:, None] * axis,
                         origin[None, :], (origin + radius * axis)[None, :]))
    supports = support.expand(len(queries)).clone()
    if kind == "discs":
        supports[-2:] = 2 * radius
    bodies = [body for body in state.rigidBodies if body.discretization is not None
              and body.discretization.kind == kind]
    kernel = KernelFunctions.Wendland2
    request = (fb.Term.kernel_occupancy,)
    fb.require_terms(bodies, request, kernel, config.domain)
    fb.require_term_domains(result.state.boundaryAdjacency.groups, request, supports)
    with pytest.raises(NotImplementedError, match=f"No λ integral for {kind} with Wendland4"):
        fb.require_terms(bodies, request, KernelFunctions.Wendland4, config.domain)

    adjacency = fb.build_adjacency(group, queries, supports, config.domain)
    actual = queries.new_zeros((len(queries), len(group)))
    fb.evaluate({kind: adjacency}, queries, supports, config.domain, operation={kind: _occupancies},
                status=adjacency.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual),))
    points = wp.to_torch(group.world_points).tolist()
    if kind == "discs":
        radii = wp.to_torch(group.radii).tolist()
        solids = [("disc", [point[0], r]) for point, r in zip(points, radii, strict=True)]
    else:
        solids = [("triangle", [triangle]) for triangle in points]
    expected = _reference(maple, solids, queries.tolist(), supports.tolist())
    actual = actual.cpu().double()
    tolerance = 3e-6 if queries.dtype == torch.float32 else 1e-12
    assert (expected[:len(selected)] > 0.01).any()
    if kind == "discs":
        assert ((expected[-2:, 0] > 0.1) & (expected[-2:, 0] < 0.9)).all()
    else:
        torch.testing.assert_close(expected[-2:].sum(1), expected.new_tensor([1., 0.5]))
    assert (actual >= -tolerance).all() and (actual <= 1 + tolerance).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)
