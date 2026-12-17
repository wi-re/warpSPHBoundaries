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
    positions, live_supports = state.positions[fluid], state.supports[fluid]
    origin = tensor(centre)
    centres = wp.to_torch(group.world_points)[:, 0]
    radii = wp.to_torch(group.radii)
    torch.testing.assert_close(centres[0], origin, rtol=0, atol=0)
    torch.testing.assert_close(radii, torch.full_like(radii, radius), rtol=0, atol=0)
    selected = []
    for body_centre, body_radius in zip(centres, radii, strict=True):
        distance = (positions - body_centre).norm(dim=1) - body_radius
        near = ((distance > 0) & (distance < live_supports)).nonzero(as_tuple=True)[0]
        assert len(near) > 16
        closest = near[distance[near].argmin().reshape(1)]
        selected.append(torch.unique(torch.cat((closest, near[::len(near) // 6]))))
    selected = torch.cat(selected)

    # The default case has R = 1/4 m and x-centre zero. The horizontal
    # offsets use dyadic fractions of H = R/4 so contact and tangencies
    # are represented exactly in both precisions. The oblique offset has
    # length 255H/64, one sixty-fourth of a support inside the surface.
    assert radius == 1/4 and centre[0] == 0
    support = radius / 4
    gaps = [-17/16, -1, -15/16, -1/4, 0, 1/2, 15/16, 31/32, 1, 17/16]
    axis = tensor([1., 0.])
    axial = origin + (radius + support * tensor(gaps))[:, None] * axis
    oblique = origin + (51/64 * support) * tensor([[4, -3]])
    # With R < H, the circle is inside the support up to d = H - R.
    # At H = 2R this transition coincides with contact, so test both sides.
    wide_support = 2 * radius
    wide_gaps = [-1/4, -1/64, 0, 1/64, 1]
    wide = origin + (radius + wide_support * tensor(wide_gaps))[:, None] * axis
    queries = torch.cat((positions[selected], axial, oblique, origin[None, :], wide))
    supports = torch.cat((live_supports[selected], tensor([support] * (len(gaps) + 1)),
                          tensor([wide_support] * (len(wide_gaps) + 1))))

    bodies = [body for body in state.rigidBodies if body.discretization is not None
              and body.discretization.kind == "discs"]
    fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), kernel, domain)
    exterior = fb.ElementGroups([SimpleNamespace(discretization=fb.Discretization(
        "discs", centres[:, None, :], -radii))], device=str(centres.device))
    exterior.update(torch.eye(3, device=centres.device, dtype=centres.dtype).unsqueeze(0))
    closed = DomainDescription(domain.min, domain.max, torch.zeros_like(domain.periodic), 2)
    actual = torch.stack((_evaluate(group, queries, supports, domain, kernel),
                          _evaluate(exterior["discs"], queries, supports, closed, kernel)))
    expected = _reference(maple, kernel, queries.tolist(), supports.tolist(),
                          centres.tolist(), radii.tolist())

    # Allow 2n eps |T| for a polynomial of degree n and eps |x - c| C/H^2
    # for coordinate rounding at the physical slope scale C/H^2.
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

    # Use a signal-relative budget on resolved contributions and on
    # selected dyadic offsets that still produce normal values. The
    # starting radius and 1/16 margin are exact for the 15H/16 tails.
    # At 31H/32 the C4 tail is subnormal in FP32, where only the absolute
    # budget applies.
    scale = normalization / h
    magnitude = expected.norm(dim=-1)
    resolved = magnitude > 0.01 * scale
    start = len(selected)
    oblique_row = start + len(gaps)
    centre_row = oblique_row + 1
    wide_start = centre_row + 1
    resolved_probes = [start + gaps.index(0), oblique_row, wide_start + 1, wide_start + 2, wide_start + 3]
    assert resolved[:, resolved_probes, 0].all()
    assert resolved[0, :start, :].any(dim=0).all()
    tails = [start + gaps.index(gap) for gap in (-15/16, 15/16)]
    finite_gaps = tails + [start + gaps.index(gap) for gap in (-1/4, 1/2)]
    assert (magnitude[:, finite_gaps, 0] > torch.finfo(queries.dtype).tiny).all()
    resolved[:, finite_gaps, 0] = True
    relative_error = error[resolved] / magnitude[resolved]
    # Budget the same allowance for the measure and direction as for the polynomial.
    assert relative_error.max() <= 4 * _DEGREE[kernel] * eps, relative_error.max().item()

    # Both components of the oblique probe carry a resolved signal.
    assert (expected[0, oblique_row, 0].abs() > 0.01 * scale[0, oblique_row, 0]).all()
    torch.testing.assert_close(expected[1], -expected[0], rtol=0, atol=0)
    local = queries[:start].cpu().double()[:, None, :] - centres.cpu().double()[None, :, :]
    live = magnitude[0, :start, :] > 0
    assert ((expected[0, :start, :] * local).sum(dim=-1)[live] < 0).all()
    zero = [start + i for i, gap in enumerate(gaps) if abs(gap) >= 1]
    zero += [centre_row, wide_start + wide_gaps.index(1)]
    assert (expected[:, zero, 0] == 0).all()
    assert (actual[:, zero, 0] == 0).all()
    print(f"{kernel.name} {queries.dtype}: max error/tolerance {ratio.max():.3f}, "
          f"max error/(C/h) {(error / scale).max():.3e}, max relative error "
          f"{relative_error.max():.3e}, max tail relative error "
          f"{(error[:, tails, 0] / magnitude[:, tails, 0]).max():.3e}")
