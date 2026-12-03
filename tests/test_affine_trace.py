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
edge it integrates the edge's own share exactly. Discs use the approved
tube-map model on the gradient's radius range; Maple derives the same
expansion, and a diagnostic bounds its truncation against the exact area
moments.
"""

from importlib import import_module
from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.discs.terms import TUBE_ORDER

from test_continuity_wall import _KERNELS, _case_params, _geometry_arguments, _probe_bodies
from test_registered_geometry import _query_rows, _run_probe, maple  # noqa: F401

pytestmark = pytest.mark.registered_case

_POINTS = {"discs": 1, "polygons": 2, "triangles": 3}


@wp.kernel(enable_backward=False)
def record_traces(rows: fb.InteractionRows, query_slots: wp.array(dtype=wp.int32), kernel: wp.int32,
                  offsets: wp.array(dtype=wp.int32), skip_discs: wp.int32,
                  terms: wp.array3d(dtype=scalar_t)):
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0 or (skip_discs != 0 and rows.points.shape[1] == 1):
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


def _capture(boundary, state, domain, kernel, *, sweep, with_discs):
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
                          inputs=(wp.from_torch(slots), int(kernel.value), wp.from_torch(by_count),
                                  int(not with_discs)),
                          outputs=(wp.from_torch(terms),))
        return terms.cpu()

    rows = selected.to(positions.device)
    return dict(
        kernel=kernel.name, queries=positions[rows].tolist(), supports=supports[rows].tolist(),
        elements=elements, radii=radii, extent=extent.tolist(), periodic=periodic,
        terms=terms_for(kernel),
        sweep={name: terms_for(KernelFunctions[name]) for name in (_KERNELS if sweep else ())},
    )


def _maple_reference(maple, record, kernels, with_discs):
    root = Path(__file__).resolve().parents[1] / "maple"
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii", "extent", "periodic")
    flag = "true" if with_discs else "false"
    source = [f'read "{root / "26_registered_geometry.mpl"}":', f'read "{root / "27_continuity_wall.mpl"}":',
              f'read "{root / "62_affine_trace.mpl"}":',
              *[f'checkAffineTrace("{name}",{arguments},{flag}):' for name in kernels]]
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
    by 2, scaled by C (the trace is dimensionless). A disc runs the recurrence
    over the tube order's even weights for its three weight families, scaled
    by rho^2. The periodic chart shift moves the query by a few ulps of the
    domain.
    """
    normalization, degree, mass = _KERNELS[kernel]
    h = torch.tensor(record["supports"], dtype=torch.float64)[:, None]
    radii = torch.tensor(record["radii"], dtype=torch.float64)[None, :]
    discs = torch.tensor([len(points) == 1 for points in record["elements"]])[None, :]
    rho = torch.where(discs, radii / h, torch.ones_like(radii / h))
    steps = (degree + 1) + 2 * TUBE_ORDER * discs
    return eps * normalization * rho * rho * (12 * steps * mass + 8 * max(record["extent"]) / h)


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


def observe_traces(case_name, steps, kind, tensor, monkeypatch, *, with_discs=False):
    from warpSPH.cases import importCase

    case = importCase(case_name)
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta.continuityWallRate
    records = []

    def observe(boundary, state, domain, kernel, *, out=None):
        records.append(_capture(boundary, state, domain, kernel, sweep=not records, with_discs=with_discs))
        return original(boundary, state, domain, kernel, out=out)

    monkeypatch.setattr(delta, "continuityWallRate", observe)
    _run_probe(case, tensor, monkeypatch, lambda ctx, state: _probe_bodies(ctx, state, case_name, kind),
               steps=steps, params=_case_params(case, case_name, kind))
    assert len(records) >= steps
    return records


@pytest.mark.parametrize(("case_name", "steps", "kind"), [
    ("openFlow", 1, "triangles"), ("openFlow", 1, "polygons"),
    ("movingObstacle", 2, "triangles"), ("movingObstacle", 2, "polygons"),
    ("obstaclePair", 2, "triangles"), ("obstaclePair", 2, "polygons"),
])
def test_affine_trace_matches_maple_on_registered_bodies(tensor, maple, monkeypatch, case_name, steps, kind):
    records = observe_traces(case_name, steps, kind, tensor, monkeypatch)
    eps = torch.finfo(records[0]["terms"].dtype).eps
    images, hits, asymmetric = set(), 0, 0.0
    for record in records:
        (expected, record_images), = _maple_reference(maple, record, [record["kernel"]], False)
        images |= record_images
        hits += int(expected[..., 4].sum())
        check_traces(record["terms"], expected, record, record["kernel"], eps)
        live = expected[..., 4] > 0
        asymmetric = max(asymmetric, float((expected[..., 1] - expected[..., 2]).abs()[live].max()))

    # Every simulation kernel on the first stage's rows and elements.
    first = records[0]
    assert set(first["sweep"]) == set(_KERNELS)
    references = _maple_reference(maple, first, list(first["sweep"]), False)
    for name, (expected, _) in zip(first["sweep"], references):
        assert expected[..., :4].abs().max() > 0
        check_traces(first["sweep"][name], expected, first, name, eps)

    # Non-vacuous: resolved traces, seams for the channel, and for directed
    # edges shares that are not symmetric on their own.
    assert hits > 0 and (0, 0) in images
    if case_name == "openFlow":
        assert {(-1, 0), (1, 0)} <= images
    if kind == "polygons":
        assert asymmetric > 0


def _disc_truncation(maple, record):
    root = Path(__file__).resolve().parents[1] / "maple"
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii", "extent", "periodic")
    source = [f'read "{root / "26_registered_geometry.mpl"}":', f'read "{root / "27_continuity_wall.mpl"}":',
              f'read "{root / "62_affine_trace.mpl"}":', f'checkDiscTruncation("{record["kernel"]}",{arguments}):']
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=3600)
    assert not result.stderr, result.stderr
    rows = [list(map(float, line.split(",")[3:])) for line in result.stdout.splitlines()
            if line.startswith("model,")]
    return torch.tensor(rows, dtype=torch.float64).reshape(-1, 9)


@pytest.mark.parametrize(("case_name", "steps"), [
    ("movingObstacle", 2), ("drivenSquare", 2), ("obstaclePair", 2),
])
def test_disc_affine_trace_matches_the_tube_model_and_its_bound(tensor, maple, monkeypatch, case_name, steps):
    records = observe_traces(case_name, steps, "discs", tensor, monkeypatch, with_discs=True)
    eps = torch.finfo(records[0]["terms"].dtype).eps
    hits = 0
    for record in records:
        (expected, _), = _maple_reference(maple, record, [record["kernel"]], True)
        hits += int(expected[..., 4].sum())
        check_traces(record["terms"], expected, record, record["kernel"], eps)
    first = records[0]
    references = _maple_reference(maple, first, list(first["sweep"]), True)
    for name, (expected, _) in zip(first["sweep"], references):
        check_traces(first["sweep"][name], expected, first, name, eps)
    assert hits > 0

    # Diagnostic of the model: its truncation against the exact area moments
    # stays within the coefficient bound (discs/terms.py).
    model = _disc_truncation(maple, first)
    assert len(model)
    truncation = (model[:, :4] - model[:, 4:8]).abs().amax(dim=1)
    worst = int((truncation / model[:, 8].clamp_min(1e-300)).argmax())
    assert (truncation <= model[:, 8]).all(), (worst, model[worst].tolist(), truncation[worst].item())
    assert model[:, 4:8].abs().max() > 0
