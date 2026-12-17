"""Projected affine force shares at a tank element's interior and contour."""
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest
import torch
import warp as wp
from warpSPHCore import DomainDescription, KernelFunctions

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2

from test_registered_geometry import maple, _maple_literal


@wp.kernel(enable_backward=False)
def _contract(rows: fb.InteractionRows, kernel: int, value: vec2, jacobian: mat22,
              output: wp.array(dtype=vec2)):
    i = wp.tid()
    if fb.interaction_count(rows, i) != 0:
        hit = fb.element_interaction(rows, i, 0)
        if hit.active:
            output[i] = fb.projected_affine(rows, i, hit, kernel, value, jacobian)


@pytest.mark.parametrize("near_rim_only", [False, True], ids=["support-and-contact", "near-support-rim"])
def test_projected_affine_triangle_at_support_and_contact(tensor, maple, tmp_path, near_rim_only):
    root = Path(__file__).resolve().parents[1]
    from tank_fixture import tank_case, tank_system
    from warpSPH.runner.runner import prepareContext

    like = tensor(0)
    case, spec = tank_case(tmp_path)
    ctx = prepareContext(case, spec.merged(
        device=str(like.device), precision=str(like.dtype).split(".")[-1], plot=False, video=False,
        kernel="Wendland4", params={"semiPeriodic": False},
    ))
    system = tank_system(ctx, split_rectangles=True)
    # Use one real floor tile from the tank, preserving its aspect and winding.
    points = wp.to_torch(system.state.rigidBodies[0].discretization.points)[:1]
    a, b, c = points[0]
    h = 4 * ctx.config.dx
    query = torch.stack(((a+b+c)/3, (a+b)/2, a, (a+b)/2+tensor([0., h/8]),
                         (a+b)/2+tensor([0., h*7/8]), (a+c)/2-tensor([h/4, 0.])))
    if near_rim_only:
        query = query[4:5]
    domain = DomainDescription(query.amin(0) - 2*h, query.amax(0) + 2*h,
                               torch.zeros(2, dtype=torch.bool, device=query.device), 2)
    body = SimpleNamespace(discretization=fb.Discretization("triangles", points))
    groups = fb.ElementGroups([body], device=str(like.device))
    groups.update(torch.eye(3, device=like.device, dtype=like.dtype).unsqueeze(0))
    support = query.new_full((len(query),), h)
    adjacency = fb.build_adjacency(groups["triangles"], query, support, domain)
    values = tensor([.6, -.25]).tolist()
    jacobian = tensor([[.4/h, -.8/h], [.3/h, .2/h]]).tolist()
    result = torch.zeros_like(query)
    fb.evaluate({"triangles": adjacency}, query, support, domain, operation={"triangles": _contract},
                status=adjacency.status,
                inputs=(KernelFunctions.Wendland4.value, vec2(*values), mat22(*[x for row in jacobian for x in row])),
                outputs=(wp.from_torch(result, dtype=vec2),))
    source = rf'''read "{root / "maple/moment_reference.mpl"}":
Digits := 50:
tri := ["triangle",{_maple_literal(points[0].tolist())}]:
V := {_maple_literal(values)}:
J := {_maple_literal(jacobian)}:
h := {_maple_literal(h)}:
for row in {_maple_literal(query.tolist())} do
    P := (i,j) -> -MomentReference:-Moment(tri,row,h,"Wendland4","Wr/r^3",[i,j]):
    mixed := J[1][2]+J[2][1]:
    f := P(2,0)*V[1]+P(1,1)*V[2]+P(3,0)*J[1][1]+P(2,1)*mixed+P(1,2)*J[2][2]:
    g := P(1,1)*V[1]+P(0,2)*V[2]+P(2,1)*J[1][1]+P(1,2)*mixed+P(0,3)*J[2][2]:
    printf("FORCE %.28e %.28e\n",evalf(f),evalf(g)):
end do:
quit:
'''
    ref = subprocess.run([maple, "-q"], input=source, text=True, check=True, capture_output=True, timeout=120)
    expected = tensor([[float(v) for v in line.split()[1:]] for line in ref.stdout.splitlines()
                       if line.startswith("FORCE ")])
    assert not ref.stderr and expected.shape == result.shape, ref.stdout + ref.stderr
    tol = 2e-4 if like.dtype == torch.float32 else 2e-11
    scaled_result, scaled_expected = result * h**2, expected * h**2
    if near_rim_only:
        # The full-scale absolute tolerance can hide either component. Apply
        # the existing relative tolerance to the resolved Maple vector norm.
        bound = tol * scaled_expected.double().norm().item()
        assert (scaled_expected.abs() > bound).all(), scaled_expected
        torch.testing.assert_close(scaled_result, scaled_expected, atol=bound, rtol=0)
    else:
        torch.testing.assert_close(scaled_result, scaled_expected, atol=tol, rtol=tol)
        assert (result[3:5, 1] * expected[3:5, 1] > 0).all()
