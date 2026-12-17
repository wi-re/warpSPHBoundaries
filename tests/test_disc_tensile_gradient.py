"""Disc tensile gradient over the registered obstaclePair discs (inverse metres).

T = int_disc (W/W(0,h))^4 grad_x W dy is compared with the exact arc
moments of maple/73_disc_tensile_shift.mpl on the same representable
queries, supports and disc centres. The exterior of the same circles
(negative radius) checks the complement sign; no registered case uses it,
and the search rejects a cavity in a periodic domain, so that check uses
the same box without periodicity.
"""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb

from test_continuity_wall import _KERNELS
from test_pressure_wall import _obstacle_probes
from test_registered_geometry import _maple_literal, maple  # noqa: F401
from test_wall_shift import _run

pytestmark = pytest.mark.registered_case

# Degree after multiplying w^4 w'(r)/r by the four angular factors.
_DEGREE = {KernelFunctions.Wendland2: 27, KernelFunctions.Wendland4: 42}


@wp.kernel(enable_backward=False)
def _tensile(rows: fb.InteractionRows, kernel: int, result: wp.array3d(dtype=scalar_t)):
    row = wp.tid()
    for candidate in range(fb.interaction_count(rows, row)):
        hit = fb.element_interaction(rows, row, candidate)
        if hit.active:
            # Accumulate over periodic images; an image beyond reach adds zero.
            value = fb.kernel_tensile_gradient(rows, row, hit, kernel)
            column = int(hit.element)
            result[row, column, 0] += value[0]
            result[row, column, 1] += value[1]


def _evaluate(group, queries, supports, domain, kernel):
    adjacency = fb.build_adjacency(group, queries, supports, domain)
    actual = queries.new_zeros((len(queries), len(group), 2))
    fb.evaluate({"discs": adjacency}, queries, supports, domain, operation={"discs": _tensile},
                status=adjacency.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual),))
    assert wp.to_torch(adjacency.status).item() == 0
    return actual.cpu().double()


def _reference(maple, kernel, queries, supports, centres, radii):
    root = Path(__file__).resolve().parents[1]
    source = rf"""read "maple/73_disc_tensile_shift.mpl":
queries := {_maple_literal(queries)}:
supports := {_maple_literal(supports)}:
centres := {_maple_literal(centres)}:
radii := {_maple_literal(radii)}:
for i to nops(queries) do
    for j to nops(centres) do
        for s in [1,-1] do
            t := discTensile("{kernel.name}", queries[i], supports[i], centres[j], s*radii[j]):
            printf("T %d %d %d %.30e %.30e\n", i-1, j-1, s, t[1], t[2]):
        end do:
    end do:
end do:
quit:
"""
    result = subprocess.run([maple, "-q"], input=source, cwd=root, text=True,
                            capture_output=True, check=True, timeout=1800)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    assert "PASS disc tensile shift" in result.stdout
    expected = torch.full((2, len(queries), len(centres), 2), float("nan"), dtype=torch.float64)
    for line in result.stdout.splitlines():
        if line.startswith("T "):
            _, row, disc, sign, tx, ty = line.split()
            expected[int(int(sign) < 0), int(row), int(disc)] = torch.tensor([float(tx), float(ty)], dtype=torch.float64)
    assert expected.isfinite().all()
    return expected


@pytest.mark.parametrize("kernel", [KernelFunctions.Wendland2, KernelFunctions.Wendland4])
def test_disc_tensile_gradient_on_registered_discs(tensor, maple, kernel):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="default").resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes("discs"))
    state, domain = result.state.state, result.ctx.config.domain
    group = result.state.boundaryAdjacency.groups["discs"]
    _, radius, centre = obstacleGeometry(result.ctx)[0]
    fluid = state.kinds == 0
    positions, support = state.positions[fluid], state.supports[fluid][0]
    origin = tensor(centre)
    distance = (positions - origin).norm(dim=1) - radius
    near = positions[(distance > 0) & (distance < support)]
    assert len(near) > 16
    # Fluid rows within one support, the disc's inner tangency and interior,
    # contact, the outer tangency and its approach, the centre, and the
    # centre and contact with a support of twice the radius (R < h).
    offsets = radius + support * tensor([-1.125, -1., -0.25, 0., 0.5, 31/32, 1.])
    axis = tensor([1., 0.])
    selected = near[::len(near) // 12]
    queries = torch.cat((selected, origin + offsets[:, None] * axis,
                         origin[None, :], (origin + radius * axis)[None, :]))
    supports = support.expand(len(queries)).clone()
    supports[-2:] = 2 * radius

    bodies = [body for body in state.rigidBodies if body.discretization is not None
              and body.discretization.kind == "discs"]
    fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), kernel, domain)
    centres = wp.to_torch(group.world_points)[:, 0]
    radii = wp.to_torch(group.radii)
    torch.testing.assert_close(centres[0], origin, rtol=0, atol=0)
    exterior = fb.ElementGroups([SimpleNamespace(discretization=fb.Discretization(
        "discs", centres[:, None, :], -radii))], device=str(centres.device))
    exterior.update(torch.eye(3, device=centres.device, dtype=centres.dtype).unsqueeze(0))
    closed = DomainDescription(domain.min, domain.max, torch.zeros_like(domain.periodic), 2)
    actual = torch.stack((_evaluate(group, queries, supports, domain, kernel),
                          _evaluate(exterior["discs"], queries, supports, closed, kernel)))
    expected = _reference(maple, kernel, queries.tolist(), supports.tolist(),
                          centres.tolist(), radii.tolist())

    # Rounding model. The Bernstein contraction sums positive terms, so its
    # rounding is relative to T: 2n eps |T| at degree n. Rounding the
    # query's offset from the centre moves T by its slope, below C/h^2, times
    # eps |x - c|; this bounds the steep tail near both tangencies.
    normalization = _KERNELS[kernel.name][0]
    h = supports.cpu().double()[None, :, None]
    offset = (queries.cpu().double()[:, None, :] - centres.cpu().double()[None, :, :]).norm(dim=-1)
    eps = torch.finfo(queries.dtype).eps
    tolerance = eps * (2 * _DEGREE[kernel] * expected.norm(dim=-1)
                       + offset[None] / h * normalization / h)
    error = (actual - expected).abs().amax(dim=-1)
    # At the centre T and its tolerance vanish; the result must be exactly zero.
    ratio = torch.where(error == 0, 0., error / tolerance)
    worst = tuple(int(i) for i in (ratio == ratio.max()).nonzero()[0])
    assert (ratio <= 1).all(), (worst, queries[worst[1]].tolist(), supports[worst[1]].item(),
                                actual[worst].tolist(), expected[worst].tolist(),
                                tolerance[worst].item())

    # Resolved and non-vacuous: the exterior is the complement, fluid rows
    # are pulled toward the disc, and the deep interior, both tangencies and
    # the centre vanish. The fifth power decays steeply away from the
    # surface; the interior, contact, half-support and R < h rows exceed
    # 1% of C/h.
    scale = (normalization / h).squeeze()
    magnitude = expected.norm(dim=-1)
    assert (magnitude[0].amax(dim=1) / scale > 0.01).sum() >= 4
    torch.testing.assert_close(expected[1], -expected[0], rtol=0, atol=0)
    local = queries[:len(selected)].cpu().double() - origin.cpu().double()
    live = magnitude[0, :len(selected), 0] > 0
    assert ((expected[0, :len(selected), 0] * local).sum(dim=1)[live] < 0).all()
    zero = [len(selected) + k for k in (0, 1, 6, 7)]
    assert (magnitude[0, zero, 0] <= 1e-20 * scale[zero]).all()
    print(f"{kernel.name} {queries.dtype}: max error/tolerance {ratio.max():.3f}, "
          f"max error/(C/h) {(error / (normalization / h)).max():.3e}")
