"""First wall moments on both registered obstaclePair variants."""

from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

from test_continuity_wall import _KERNELS
from test_pressure_wall import _obstacle_probes
from test_registered_geometry import _maple_literal, maple
from test_wall_shift import _run

pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def _first_moments(rows: fb.InteractionRows, kernel: int, first_mass: wp.array2d(dtype=vec2),
                   first_laplacian: wp.array2d(dtype=vec2)):
    particle = wp.tid()
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            element = int(hit.element)
            first_mass[particle, element] = fb.kernel_first_moment(rows, particle, hit, kernel)
            first_laplacian[particle, element] = fb.laplacian_first_moment(rows, particle, hit, kernel)


def _reference(maple, kinds, queries, support):
    root = Path(__file__).resolve().parents[1]
    geometries = ",".join(f'["{kind}",{",".join(map(_maple_literal, data))}]'
                          for kind, *data in kinds)
    kernels = ",".join(f'"{name}"' for name in _KERNELS)
    source = rf"""read "maple/moment_reference.mpl":
Digits := 50:
solids := [{geometries}]:
queries := {_maple_literal(queries)}:
h := {_maple_literal(support)}:
kernels := [{kernels}]:
for k to nops(kernels) do
    for g to nops(solids) do
        for i to nops(queries) do
            for j to 2 do
                power := `if`(j=1,[1,0],[0,1]):
                if solids[g][1]="edge" then
                    B := MomentReference:-EdgeFirstMoments(op(solids[g][2]),queries[i],h,kernels[k]):
                    m,L := evalf(B[1][j]),evalf(B[2][j]):
                else
                    m := evalf(MomentReference:-Moment(solids[g],queries[i],h,kernels[k],"W",power)):
                    L := evalf(MomentReference:-Laplacian(solids[g],queries[i],h,kernels[k],power)):
                end if:
                printf("FIRST %d %d %d %d %.30e %.30e\n",k-1,i-1,g-1,j-1,m,L):
            end do:
        end do:
    end do:
end do:
quit:
"""
    result = subprocess.run([maple, "-q"], input=source, cwd=root, text=True,
                            capture_output=True, check=True, timeout=300)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    expected = torch.full((len(_KERNELS), len(queries), len(kinds), 2, 2),
                          float("nan"), dtype=torch.float64)
    for line in result.stdout.splitlines():
        if line.startswith("FIRST "):
            _, kernel, row, element, component, mass, laplacian = line.split()
            expected[int(kernel), int(row), int(element), int(component)] = (
                expected.new_tensor([float(mass), float(laplacian)]))
    assert expected.isfinite().all()
    return expected


@pytest.mark.parametrize("kind", ["triangles", "polygons", "discs"])
def test_first_moments_on_registered_solids(tensor, maple, kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    variant = "default" if kind == "discs" else "circleBox"
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes(kind))
    state, config = result.state.state, result.ctx.config
    group = result.state.boundaryAdjacency.groups[kind]
    _, radius, centre = obstacleGeometry(result.ctx)[1]
    dx = config.dx
    fluid = state.kinds == 0
    positions = state.positions[fluid]
    h = float(state.supports[fluid][0])
    local = (positions - positions.new_tensor(centre)).abs()
    points = wp.to_torch(group.world_points).tolist()
    if kind == "discs":
        rows = positions[(local.norm(dim=1) - radius).abs() < h / 2]
        controls = positions.new_tensor([centre, [centre[0] + radius, centre[1]],
                                         [centre[0] + radius - 2*dx, centre[1] + dx]])
        radii = wp.to_torch(group.radii).tolist()
        geometry = [["disc", element[0], r] for element, r in zip(points, radii, strict=True)]
    else:
        rows = positions[((local - radius).abs() < h / 2).all(dim=1)]
        # Exterior face and interior triangle partition controls.
        controls = positions.new_tensor([[centre[0] + radius, centre[1]],
                                         [centre[0] + radius - 2*dx, centre[1] + radius - 3*dx]])
        tag = "edge" if kind == "polygons" else "triangle"
        geometry = [[tag, vertices] for vertices in points]
    assert len(rows) >= 12
    sampled = rows[:1] if kind == "discs" else rows[::max(1, len(rows) // 16)]
    queries = torch.cat((sampled, controls))
    supports = queries.new_full((len(queries),), h)
    adjacency = fb.build_adjacency(group, queries, supports, config.domain)
    terms = (fb.Term.kernel_first_moment, fb.Term.laplacian_first_moment)
    bodies = [body for body in state.rigidBodies if body.discretization is not None
              and body.discretization.kind == kind]
    if kind == "polygons":
        with pytest.raises(NotImplementedError, match="No λ integral for polygons"):
            fb.require_terms(bodies, (fb.Term.kernel_occupancy,), KernelFunctions.Wendland2, config.domain)
    observed = []
    for name in _KERNELS:
        kernel = KernelFunctions[name]
        fb.require_terms(state.rigidBodies, terms, kernel, config.domain)
        mass = queries.new_zeros((len(queries), len(group), 2))
        laplacian = torch.zeros_like(mass)
        fb.evaluate({kind: adjacency}, queries, supports, config.domain,
                    operation={kind: _first_moments}, status=adjacency.status,
                    inputs=(kernel.value,), outputs=(wp.from_torch(mass, dtype=vec2),
                                                     wp.from_torch(laplacian, dtype=vec2)))
        observed.append(torch.stack((mass.cpu().double(), laplacian.cpu().double()), dim=-1))

    expected = _reference(maple, geometry, queries.tolist(), h)
    actual = torch.stack(observed)
    # Compare in unit-support coordinates with a physical error bound. Small
    # cancelling components use the same bound, without dividing by their signal.
    scale = actual.new_tensor([1/h, h])
    tolerance = 0.0002 if queries.dtype == torch.float32 else 2e-11
    assert ((expected[..., 0] / h).abs() > 0.02).any()
    assert ((expected[..., 1] * h).abs() > 0.02).any()
    torch.testing.assert_close(actual * scale, expected * scale, rtol=0, atol=tolerance)
    if kind == "polygons":
        loop = [["polygon", [[edge[0] for edge in points]]]]
        assembled = _reference(maple, loop, queries.tolist(), h)
        torch.testing.assert_close(actual.sum(dim=2, keepdim=True) * scale, assembled * scale,
                                   rtol=0, atol=tolerance)
