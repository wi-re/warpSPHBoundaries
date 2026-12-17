"""Check the boundary trace C - λI on registered cases against Maple.

C_jk = int_S y_j y_k K_1 dV and λ = int_S W dV over the element's solid
within the support; C - λI = -int y_j W n_k dS is what the torque of a
renormalized element pressure reaction needs (docs/discretization-interface.md,
δ⁺ pressure force). The test observes the delta+-SPH step's region 13
element call for each stage's boundary adjacency and state, evaluates
`fb.kernel_affine_trace` for every live triangle and directed-edge
interaction on those inputs, and compares it with maple/62_affine_trace.mpl.
For triangles Maple forms C - λI from the area moments I_{e_j+e_k}[K_1] and
I_0[W], not from the boundary form the Warp evaluator uses; for a directed
edge it integrates the edge's own share exactly. Discs use the same area
moments, while Warp contracts the arc form in the factored Carlson measure.
"""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from test_continuity_wall import _KERNELS, _case_params, _geometry_arguments, _probe_bodies
from test_registered_geometry import _query_rows, maple, run_observed_delta  # noqa: F401

pytestmark = pytest.mark.registered_case

_POINTS = {"discs": 1, "polygons": 2, "triangles": 3}


@wp.kernel(enable_backward=False)
def record_traces(rows: fb.InteractionRows, query_slots: wp.array(dtype=wp.int32), kernel: wp.int32,
                  offsets: wp.array(dtype=wp.int32), terms: wp.array3d(dtype=scalar_t)):
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0:
        return
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            trace = fb.kernel_affine_trace(rows, particle, hit, kernel)
            column = offsets[rows.points.shape[1]] + int(hit.element)
            terms[slot, column, 0] = trace[0, 0]
            terms[slot, column, 1] = trace[0, 1]
            terms[slot, column, 2] = trace[1, 0]
            terms[slot, column, 3] = trace[1, 1]
            terms[slot, column, 4] = scalar_t(1)


def _capture(boundary, state, domain, kernel, *, sweep):
    positions, supports = state.positions, state.supports
    extent = domain.max - domain.min
    periodic = domain.periodic.tolist()
    geometry, elements, radii, offsets = {}, [], [], {}
    for kind in boundary.lists:
        group = boundary.groups[kind]
        points = wp.to_torch(group.world_points)
        group_radii = wp.to_torch(group.radii) if kind == "discs" else points.new_zeros(len(points))
        geometry[kind] = (points.cpu(), group_radii.cpu())
        offsets[kind] = len(elements)
        elements += points.tolist()
        radii += group_radii.tolist()
    selected = _query_rows(positions.cpu(), supports.cpu(), geometry, extent.cpu(), periodic)
    slots = torch.full((len(positions),), -1, device=positions.device, dtype=torch.int32)
    slots[selected.to(slots.device)] = torch.arange(len(selected), device=slots.device, dtype=torch.int32)
    by_count = torch.zeros(4, dtype=torch.int32, device=positions.device)
    for kind, offset in offsets.items():
        by_count[_POINTS[kind]] = offset

    def terms_for(kernel):
        terms = positions.new_zeros((len(selected), len(elements), 5))
        boundary.evaluate(dict.fromkeys(boundary.lists, record_traces), positions, supports, domain,
                          inputs=(wp.from_torch(slots), int(kernel.value), wp.from_torch(by_count)),
                          outputs=(wp.from_torch(terms),))
        return terms.cpu()

    rows = selected.to(positions.device)
    return dict(
        kernel=kernel.name, queries=positions[rows].tolist(), supports=supports[rows].tolist(),
        elements=elements, radii=radii, extent=extent.tolist(), periodic=periodic,
        terms=terms_for(kernel),
        sweep={name: terms_for(KernelFunctions[name])
               for name in _KERNELS if name != kernel.name} if sweep else {},
    )


def _maple_reference(maple, record, kernels):
    root = Path(__file__).resolve().parents[1] / "maple"
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii", "extent", "periodic")
    source = [f'read "{root / "26_registered_geometry.mpl"}":', f'read "{root / "27_continuity_wall.mpl"}":',
              f'read "{root / "62_affine_trace.mpl"}":',
              *[f'checkAffineTrace("{name}",{arguments}):' for name in kernels]]
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=3600)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(kernels) + 1, result.stdout[-2000:]
    parsed = []
    for block in blocks[:-1]:
        terms = torch.zeros(record["terms"].shape, dtype=torch.float64)
        images = set()
        for line in block.splitlines():
            fields = line.split(",")
            if fields[0] == "term":
                row, element, sx, sy = map(int, fields[1:5])
                assert terms[row, element, 4] == 0, "A support overlaps two periodic images"
                terms[row, element] = torch.tensor([*map(float, fields[5:9]), 1.0], dtype=torch.float64)
                images.add((sx, sy))
        parsed.append((terms, images))
    return parsed


def trace_tolerance(kernel, record, eps):
    """Per (row, element): the rounding model of the kernel-gradient test.

    Up to three edges each run the truncated-power recurrences of the zeroth
    and first tangential traces over the kernel's degree, with moments bounded
    by 2, scaled by C (the trace is dimensionless). A disc's Carlson
    contraction runs over that degree raised by its four linear factors. The
    periodic chart shift moves the query by a few ulps of the domain.
    """
    normalization, degree, mass = _KERNELS[kernel]
    h = torch.tensor(record["supports"], dtype=torch.float64)[:, None]
    discs = torch.tensor([len(points) == 1 for points in record["elements"]])[None, :]
    steps = (degree + 1) + 4 * discs
    return eps * normalization * (12 * steps * mass + 8 * max(record["extent"]) / h)


def check_traces(observed, expected, record, kernel, eps):
    observed = observed.double()
    torch.testing.assert_close(observed[..., 4], expected[..., 4], atol=0, rtol=0)
    tolerance = trace_tolerance(kernel, record, eps)
    ratio = (observed[..., :4] - expected[..., :4]).abs().amax(dim=2) / tolerance
    worst = int(ratio.amax(dim=1).argmax())
    element = int(ratio[worst].argmax())
    assert (ratio <= 1).all(), (
        kernel, record["queries"][worst], record["supports"][worst], record["elements"][element],
        observed[worst, element].tolist(), expected[worst, element].tolist(), tolerance[worst, element].item())
    return tolerance


def observe_traces(case_name, steps, kind, tensor):
    from warpSPH.cases import importCase

    case = importCase(case_name)
    records = []

    def observe(result, inputs):
        _, _, state, boundary, *_ = result
        config = inputs["config"]
        records.append(_capture(boundary, state, config.domain, config.kernel,
                                sweep=not records))

    run_observed_delta(case, tensor, observe,
                       probes=lambda ctx, state: _probe_bodies(ctx, state, case_name, kind),
                       steps=steps, params=_case_params(case, case_name, kind))
    assert len(records) >= steps
    return records


def test_near_concentric_signed_disc_trace(tensor, maple):
    # The lower obstaclePair circle in metres, with the enlarged support
    # of the small-disc tensile check. Both solids intersect the support.
    # The offsets along x remain representable even when rho + d rounds
    # to rho. Also cross the cavity rim and leave the filled disc's support.
    radius = 1 / 4
    centre = tensor([0, -19 / 64])
    h = 2 * radius
    eps = torch.finfo(centre.dtype).eps
    positions = centre + h * tensor([
        [0, 0], [eps / 16, 0], [eps * 8, 0], [1 / 8, 0], [1, 0], [2, 0],
    ])
    state = SimpleNamespace(positions=positions, supports=centre.new_full((len(positions),), h))
    domain = DomainDescription(tensor([-1, -1]), tensor([1, 1]),
                               torch.zeros(2, device=centre.device, dtype=torch.bool), 2)
    bodies = tuple(SimpleNamespace(discretization=fb.Discretization(
        "discs", centre.reshape(1, 1, 2), tensor([r]))) for r in (radius, -radius))
    kernels = (KernelFunctions.Wendland2, KernelFunctions.B7)
    for kernel in kernels:
        fb.require_terms(bodies, (fb.Term.affine_gradient_trace,), kernel, domain)
    groups = fb.ElementGroups(bodies, device=str(centre.device))
    groups.update(torch.eye(3, device=centre.device, dtype=centre.dtype).repeat(2, 1, 1))
    adjacency = fb.build_adjacency(groups["discs"], positions, state.supports, domain)
    status = wp.to_torch(adjacency.status)
    boundary = fb.BoundaryAdjacency(bodies, groups, {"discs": adjacency}, status)
    for kernel in kernels:
        record = _capture(boundary, state, domain, kernel, sweep=False)
        assert status.item() == 0
        (expected, _), = _maple_reference(maple, record, [kernel.name])
        assert (expected[:-1, :, 4] == 1).all()
        assert expected[-1, :, 4].tolist() == [0, 1]
        assert (expected[:-1, 0, 3] < 0).all() and (expected[:-1, 1, 3] > 0).all()
        assert (expected[-1, :, :4] == 0).all()
        torch.testing.assert_close(record["terms"].double(), expected, rtol=64 * eps, atol=0)


@pytest.mark.parametrize(("case_name", "steps", "kind"), [
    ("openFlow", 1, "triangles"), ("openFlow", 1, "polygons"),
    ("movingObstacle", 2, "triangles"), ("movingObstacle", 2, "polygons"),
    ("obstaclePair", 2, "triangles"), ("obstaclePair", 2, "polygons"),
    ("movingObstacle", 2, "discs"), ("drivenSquare", 2, "discs"), ("obstaclePair", 2, "discs"),
])
def test_affine_trace_matches_maple_on_registered_bodies(tensor, maple, case_name, steps, kind):
    records = observe_traces(case_name, steps, kind, tensor)
    first = records[0]
    assert set(first["sweep"]) == set(_KERNELS) - {first["kernel"]}
    eps = torch.finfo(first["terms"].dtype).eps
    images, hits, asymmetric = set(), 0, 0.0
    for record in records:
        # At the first stage, reuse the configured kernel for the sweep. All
        # kernels in this call receive its same recorded rows and geometry.
        kernels = [record["kernel"], *record["sweep"]]
        (expected, record_images), *sweep = _maple_reference(maple, record, kernels)
        images |= record_images
        hits += int(expected[..., 4].sum())
        check_traces(record["terms"], expected, record, record["kernel"], eps)
        live = expected[..., 4] > 0
        asymmetric = max(asymmetric, float((expected[..., 1] - expected[..., 2]).abs()[live].max()))
        if record is first:
            assert expected[..., :4].abs().max() > 0
        for name, (alternate, _) in zip(record["sweep"], sweep, strict=True):
            assert alternate[..., :4].abs().max() > 0
            check_traces(record["sweep"][name], alternate, record, name, eps)

    # Non-vacuous: resolved traces, seams for the channel, and for directed
    # edges shares that are not symmetric on their own.
    assert hits > 0 and (0, 0) in images
    if case_name == "openFlow":
        assert {(-1, 0), (1, 0)} <= images
    if kind == "polygons":
        assert asymmetric > 0
