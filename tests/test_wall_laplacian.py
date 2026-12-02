"""Check the constant kernel Laplacian L_0 on registered cases against Maple.

L_0 = int_S Delta_x W dV is the wall term of the decided mirror viscosity
(docs/discretization-interface.md, wall viscosity). No solver operation
calls it yet. The test observes the delta+-SPH step's real element call in
region 13 for each stage's boundary adjacency and state, evaluates L_0 for
every live triangle and directed-edge interaction on those inputs, and
compares it with maple/54_wall_laplacian.mpl. Maple forms L_0 from the two
area moments I_0[W_rr] and I_0[K_1], not from the edge flux the Warp
evaluator uses. Discs have no L_0 evaluator and are rejected at setup.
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

from test_continuity_wall import _KERNELS, _case_params, _geometry_arguments, _probe_bodies
from test_registered_geometry import _query_rows, _run_probe, maple  # noqa: F401

pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def record_laplacians(
    rows: fb.InteractionRows,
    query_slots: wp.array(dtype=wp.int32),
    kernel: wp.int32,
    offsets: wp.array(dtype=wp.int32),
    terms: wp.array3d(dtype=scalar_t),
):
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0 or rows.points.shape[1] == 1:
        return
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            column = offsets[rows.points.shape[1]] + int(hit.element)
            terms[slot, column, 0] = fb.kernel_laplacian(rows, particle, hit, kernel)
            terms[slot, column, 1] = scalar_t(1)


def _capture(boundary, state, domain, kernel, *, sweep, extra_rows=None):
    positions, supports = state.positions, state.supports
    extent = domain.max - domain.min
    periodic = domain.periodic.tolist()
    geometry, elements, radii, offsets = {}, [], [], {}
    for kind in boundary.lists:
        group = boundary.groups[kind]
        points = wp.to_torch(group.world_points)
        group_radii = (wp.to_torch(group.radii) if kind == "discs"
                       else points.new_zeros(len(points)))
        geometry[kind] = (points.cpu(), group_radii.cpu())
        offsets[kind] = len(elements)
        elements += points.tolist()
        radii += group_radii.tolist()
    selected = _query_rows(positions.cpu(), supports.cpu(), geometry, extent.cpu(), periodic)
    if extra_rows is not None:
        selected = torch.cat((selected, extra_rows)).unique()
    slots = torch.full((len(positions),), -1, device=positions.device, dtype=torch.int32)
    slots[selected.to(slots.device)] = torch.arange(len(selected), device=slots.device,
                                                    dtype=torch.int32)
    by_count = torch.zeros(4, dtype=torch.int32, device=positions.device)
    for kind, offset in offsets.items():
        by_count[{"discs": 1, "polygons": 2, "triangles": 3}[kind]] = offset

    def terms_for(kernel):
        terms = positions.new_zeros((len(selected), len(elements), 2))
        boundary.evaluate(dict.fromkeys(boundary.lists, record_laplacians), positions, supports,
                          domain, inputs=(wp.from_torch(slots), int(kernel.value),
                                          wp.from_torch(by_count)),
                          outputs=(wp.from_torch(terms),))
        return terms.cpu()

    rows = selected.to(positions.device)
    return dict(
        kernel=kernel.name, queries=positions[rows].tolist(), supports=supports[rows].tolist(),
        elements=elements, radii=radii, extent=extent.tolist(), periodic=periodic,
        terms=terms_for(kernel),
        sweep={name: terms_for(KernelFunctions[name]) for name in (_KERNELS if sweep else ())},
    )


def _run_maple(maple, calls):
    root = Path(__file__).resolve().parents[1] / "maple"
    source = [f'read "{root / "26_registered_geometry.mpl"}":',
              f'read "{root / "54_wall_laplacian.mpl"}":', *calls]
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=3600)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(calls) + 1, result.stdout[-2000:]
    return blocks[:-1]


def _parse(block, shape):
    terms = torch.zeros(shape, dtype=torch.float64)
    images = set()
    for line in block.splitlines():
        fields = line.split(",")
        if fields[0] == "term":
            row, element, sx, sy = map(int, fields[1:5])
            assert terms[row, element, 1] == 0, "A support overlaps two periodic images"
            terms[row, element] = torch.tensor([float(fields[5]), 1.0], dtype=torch.float64)
            images.add((sx, sy))
    return terms, images


def _maple_reference(maple, record, kernels):
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii",
                                    "extent", "periodic")
    blocks = _run_maple(maple, [f'checkLaplacian("{name}",{arguments}):' for name in kernels])
    return [_parse(block, record["terms"].shape) for block in blocks]


def _laplacian_tolerance(kernel, record, eps):
    """Per (row, element): the rounding model of the kernel-gradient test.

    Up to three edges each run the truncated-power recurrence over the
    kernel's degree, with moments bounded by 2. The Laplacian flux uses the
    profile's derivative, whose coefficients |n c_n| sum to at most
    degree times those of the profile, and scales with C/h^2. The periodic
    chart shift moves the query by a few ulps of the domain.
    """
    normalization, degree, mass = _KERNELS[kernel]
    h = torch.tensor(record["supports"], dtype=torch.float64)[:, None]
    return eps * normalization / h**2 * (6 * degree * degree * mass
                                         + 8 * max(record["extent"]) / h)


def _check_terms(observed, expected, record, kernel, eps):
    observed = observed.double()
    torch.testing.assert_close(observed[..., 1], expected[..., 1], atol=0, rtol=0)
    tolerance = _laplacian_tolerance(kernel, record, eps)
    ratio = (observed[..., 0] - expected[..., 0]).abs() / tolerance
    worst = int(ratio.amax(dim=1).argmax())
    element = int(ratio[worst].argmax())
    assert (ratio <= 1).all(), (
        kernel, record["queries"][worst], record["supports"][worst], record["elements"][element],
        observed[worst, element].tolist(), expected[worst, element].tolist(),
        tolerance[worst, element].item())
    return ratio.max().item()


@pytest.mark.parametrize(("case_name", "steps", "kind"), [
    ("openFlow", 1, "triangles"), ("openFlow", 1, "polygons"),
    ("movingObstacle", 2, "triangles"), ("movingObstacle", 2, "polygons"),
    ("obstaclePair", 2, "triangles"), ("obstaclePair", 2, "polygons"),
])
def test_wall_laplacian_matches_maple_on_registered_bodies(tensor, maple, monkeypatch,
                                                           case_name, steps, kind):
    from warpSPH.cases import importCase

    case = importCase(case_name)
    gap_rows = None
    if case_name == "obstaclePair":
        from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry

        def gap_rows(ctx, state):
            # Fluid rows between the two obstacles' facing surfaces.
            _, half_size, centre = obstacleGeometry(ctx)[1]
            fluid = state.kinds == 0
            near = state.positions[:, 0].abs() < half_size / 4
            between = state.positions[:, 1].abs() < centre[1] - half_size
            return (fluid & near & between).nonzero().flatten().cpu()
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta.continuityWallRate
    current = {}
    records = []

    def on_stage(ctx, state, boundary, domain):
        current.update(extra=gap_rows(ctx, state) if gap_rows else None)

    def observe(boundary, state, domain, kernel, *, out=None):
        records.append(_capture(boundary, state, domain, kernel, sweep=not records,
                                extra_rows=current.get("extra")))
        return original(boundary, state, domain, kernel, out=out)

    monkeypatch.setattr(delta, "continuityWallRate", observe)
    _run_probe(case, tensor, monkeypatch,
               lambda ctx, state: _probe_bodies(ctx, state, case_name, kind), steps=steps,
               params=_case_params(case, case_name, kind), on_stage=on_stage)
    assert len(records) >= steps

    eps = torch.finfo(records[0]["terms"].dtype).eps
    images, hits, worst = set(), 0, 0.0
    for record in records:
        (expected, record_images), = _maple_reference(maple, record, [record["kernel"]])
        images |= record_images
        hits += int(expected[..., 1].sum())
        worst = max(worst, _check_terms(record["terms"], expected, record, record["kernel"], eps))

    # Every simulation kernel on the first stage's rows and elements.
    first = records[0]
    assert set(first["sweep"]) == set(_KERNELS)
    for name, (expected, _) in zip(first["sweep"], _maple_reference(maple, first, first["sweep"])):
        assert expected[..., 0].abs().max() > 0
        worst = max(worst, _check_terms(first["sweep"][name], expected, first, name, eps))

    # Non-vacuous: resolved terms on both signs, including the seams and rotation.
    assert hits > 0 and (0, 0) in images
    values = torch.cat([record["terms"][..., 0][record["terms"][..., 1] > 0] for record in records])
    assert (values > 0).any() and (values < 0).any()
    if case_name == "openFlow":
        assert {(-1, 0), (1, 0)} <= images
    if case_name == "movingObstacle":
        assert {(1, 0), (0, 1)} <= images
    print(f"{case_name} {kind}: {hits} hits, largest error/tolerance {worst:.3g}")


def test_kernel_laplacian_rejects_discs():
    fb.require_kernel_laplacian(("triangles", "polygons"), KernelFunctions.Wendland2, 2)
    with pytest.raises(NotImplementedError, match="discs"):
        fb.require_kernel_laplacian(("triangles", "discs"), KernelFunctions.Wendland2, 2)
    with pytest.raises(NotImplementedError, match="2D"):
        fb.require_kernel_laplacian(("triangles",), KernelFunctions.Wendland2, 3)
