"""Qualify the delta+-SPH continuity wall term on registered cases against Maple.

The element bodies are triangle area meshes, directed edges (solid on the
left) or discs, added to the cases' rigid-body rosters beside their sampled
walls. Discs use the approved tube-map model of order 5 for radii of at
least two supports, and Maple derives the same expansion. A separate
diagnostic measures the model's truncation against the exact arc.
The delta-SPH step evaluates the element rate in region 13 of every
Runge-Kutta stage and returns it read-only beside the update, without
adding it to `drhodt`. The test only observes that call and the return. Maple
(maple/27_continuity_wall.mpl) evaluates the kernel-gradient integral and
the wall rate on the same representable inputs.
"""

from importlib import import_module
import math
from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from test_registered_geometry import (_channel_bodies, _maple_literal, _obstacle_body,
                                      _query_rows, _run_probe, maple)  # noqa: F401

from warpSPHBoundaries.fluxbridge.discs.terms import RHO_MIN, TUBE_ORDER

pytestmark = pytest.mark.registered_case

# Core's simulation kernels in 2D: normalization C (W = C/h^2 k(q)), the
# highest truncated power, and the sum of |c| over their truncated powers
# c (R - q)^n, which bound the rounding of the edge integral.
_KERNELS = {
    "Wendland2": (7 / math.pi, 5, 9),
    "Wendland4": (9 / math.pi, 8, 179 / 3),
    "Wendland6": (78 / (7 * math.pi), 11, 373),
    "CubicSpline": (80 / (7 * math.pi), 3, 5),
    "QuarticSpline": (46875 / (2398 * math.pi), 4, 16),
    "QuinticSpline": (15309 / (478 * math.pi), 5, 22),
    "B7": (5764801 / (113149 * math.pi), 6, 64),
}


@wp.kernel(enable_backward=False)
def record_gradients(
    rows: fb.InteractionRows,
    query_slots: wp.array(dtype=wp.int32),
    kernel: wp.int32,
    offsets: wp.array(dtype=wp.int32),
    terms: wp.array3d(dtype=scalar_t),
):
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0:
        return
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            gradient = fb.kernel_gradient(rows, particle, hit, kernel)
            # Each discretization's columns start at its offset, keyed by
            # its points per element.
            column = offsets[rows.points.shape[1]] + int(hit.element)
            terms[slot, column, 0] = gradient[0]
            terms[slot, column, 1] = gradient[1]
            terms[slot, column, 2] = scalar_t(1)


def _capture(boundary, state, domain, kernel, rate, *, sweep, extra_rows=None):
    positions, supports = state.positions, state.supports
    extent = (domain.max - domain.min)
    periodic = domain.periodic.tolist()
    geometry, elements, radii, owners, offsets = {}, [], [], [], {}
    for kind in boundary.lists:
        group = boundary.groups[kind]
        points = wp.to_torch(group.world_points)
        group_radii = (wp.to_torch(group.radii) if kind == "discs"
                       else points.new_zeros(len(points)))
        geometry[kind] = (points.cpu(), group_radii.cpu())
        offsets[kind] = len(elements)
        elements += points.tolist()
        radii += group_radii.tolist()
        owners += wp.to_torch(group.body_rows).tolist()
    selected = _query_rows(positions.cpu(), supports.cpu(), geometry, extent.cpu(), periodic)
    if extra_rows is not None:
        selected = torch.cat((selected, extra_rows)).unique()
    slots = torch.full((len(positions),), -1, device=positions.device, dtype=torch.int32)
    slots[selected.to(slots.device)] = torch.arange(len(selected), device=slots.device,
                                                    dtype=torch.int32)

    points_per_element = {"discs": 1, "polygons": 2, "triangles": 3}
    by_count = torch.zeros(4, dtype=torch.int32, device=positions.device)
    for kind, offset in offsets.items():
        by_count[points_per_element[kind]] = offset

    def terms_for(kernel):
        terms = positions.new_zeros((len(selected), len(elements), 3))
        boundary.evaluate(dict.fromkeys(boundary.lists, record_gradients), positions, supports, domain,
                          inputs=(wp.from_torch(slots), int(kernel.value), wp.from_torch(by_count)),
                          outputs=(wp.from_torch(terms),))
        return terms.cpu()

    rows = selected.to(positions.device)
    return dict(
        kernel=kernel.name, queries=positions[rows].tolist(), supports=supports[rows].tolist(),
        elements=elements, radii=radii, owners=owners,
        centres=state.bodyPoses[:, :2].tolist(),
        extent=extent.tolist(), periodic=periodic,
        densities=state.densities[rows].tolist(), velocities=state.velocities[rows].tolist(),
        bodyVelocities=state.bodyVelocities.tolist(),
        terms=terms_for(kernel), rate=rate[rows].cpu(),
        sweep={name: terms_for(KernelFunctions[name]) for name in (_KERNELS if sweep else ())},
    )


def _run_maple(maple, calls):
    root = Path(__file__).resolve().parents[1] / "maple"
    source = [f'read "{root / "26_registered_geometry.mpl"}":',
              f'read "{root / "27_continuity_wall.mpl"}":', *calls]
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=3600)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(calls) + 1, result.stdout[-2000:]
    return blocks[:-1]


def _parse(block, shape, rows):
    terms = torch.zeros(shape, dtype=torch.float64)
    rate = torch.zeros(rows, dtype=torch.float64)
    images = set()
    for line in block.splitlines():
        fields = line.split(",")
        if fields[0] == "term":
            row, element, sx, sy = map(int, fields[1:5])
            assert terms[row, element, 2] == 0, "A support overlaps two periodic images"
            terms[row, element] = torch.tensor([float(fields[5]), float(fields[6]), 1.0],
                                                dtype=torch.float64)
            images.add((sx, sy))
        elif fields[0] == "rate":
            rate[int(fields[1])] = float(fields[2])
    return terms, rate, images


def _geometry_arguments(record, *names):
    return ",".join(map(_maple_literal, [record[name] for name in names]))


def _maple_reference(maple, records):
    calls = [f'checkContinuity("{record["kernel"]}",' + _geometry_arguments(
        record, "queries", "supports", "elements", "radii", "owners", "centres", "extent",
        "periodic", "densities", "velocities", "bodyVelocities") + "):" for record in records]
    blocks = _run_maple(maple, calls)
    return [_parse(block, record["terms"].shape, len(record["queries"]))
            for block, record in zip(blocks, records)]


def _maple_sweep(maple, record):
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii",
                                    "extent", "periodic")
    blocks = _run_maple(maple, [f'checkGradients("{name}",{arguments}):' for name in record["sweep"]])
    return {name: _parse(block, record["sweep"][name].shape, len(record["queries"]))[0]
            for name, block in zip(record["sweep"], blocks)}


def _tube_truncation(maple, record):
    """Tube model and analytic Maple reference for each live disc overlap."""
    arguments = _geometry_arguments(record, "queries", "supports", "elements", "radii",
                                    "extent", "periodic")
    block, = _run_maple(maple, [f'checkTubeModel("{record["kernel"]}",{arguments}):'])
    pairs = [list(map(float, line.split(",")[3:])) for line in block.splitlines()
             if line.startswith("model,")]
    return torch.tensor(pairs, dtype=torch.float64).reshape(-1, 4)


def _gradient_tolerance(kernel, record, eps):
    """Per (row, element): rounding of the truncated-power recurrences.

    Each of up to three edges sums the kernel's truncated powers, whose
    moments are bounded by 2 and accumulate rounding over the recurrence
    degree. A disc's recurrence also runs over the tube order's even
    weights. The periodic chart shift moves the query by a few ulps of the
    domain.
    """
    normalization, degree, mass = _KERNELS[kernel]
    h = torch.tensor(record["supports"], dtype=torch.float64)[:, None]
    discs = torch.tensor([len(points) == 1 for points in record["elements"]])[None, :]
    steps = degree + 2 * TUBE_ORDER * discs
    return eps * normalization / h * (6 * steps * mass + 8 * max(record["extent"]) / h)


def _check_terms(observed, expected, record, kernel, eps):
    observed = observed.double()
    torch.testing.assert_close(observed[..., 2], expected[..., 2], atol=0, rtol=0)
    tolerance = _gradient_tolerance(kernel, record, eps)
    error = (observed[..., :2] - expected[..., :2]).abs().amax(dim=2)
    ratio = error / tolerance
    worst = int(ratio.amax(dim=1).argmax())
    element = int(ratio[worst].argmax())
    assert (ratio <= 1).all(), (
        kernel, record["queries"][worst], record["supports"][worst], record["elements"][element],
        record["radii"][element], observed[worst, element].tolist(),
        expected[worst, element].tolist(), tolerance[worst, element].item())
    return tolerance


def _probe_bodies(ctx, state, case_name, kind):
    from warpSPH.cases.common.weaklyCompressible import shapeArgs

    if case_name == "openFlow":
        # The channel's disc obstacle has radius one support, below the
        # approved tube-model domain (RHO_MIN supports); it fails at setup
        # (test_term_requests.py).
        channel = _channel_bodies(ctx, kind)
        assert channel[-1][0].discretization.kind == "discs"
        return channel[:-1]
    if case_name == "obstaclePair":
        from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry

        probes = []
        for row, (probe_kind, (shape, half_size, centre)) in enumerate(zip(
                ("discs", kind), obstacleGeometry(ctx), strict=True)):
            size, = shapeArgs(shape, half_size)
            probes.append(_obstacle_body(state, row, probe_kind, size, centre))
        return probes
    assert len(state.rigidBodies) == 1
    size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"),
                      ctx.param("obstacleAspect"))
    return [_obstacle_body(state, 0, kind, size, ctx.param("obstacleOffset"))]


def _case_params(case, case_name, kind):
    from warpSPH.runner import RunConfiguration

    if case_name == "obstaclePair":
        variant = "default" if kind == "discs" else "circleBox"
        return RunConfiguration(case=case.name, variant=variant).resolve(case).params
    options = {}
    if case_name != "openFlow":
        options["obstacleShape"] = "circle" if kind == "discs" else "box"
    if case_name == "movingObstacle":
        # Start at the seams so the first rotation carries the body across them.
        options["obstacleOffset"] = [0.71875, 0.71875] if kind == "discs" else [0.75, 0.75]
    return options


@pytest.mark.parametrize(("case_name", "steps", "kind"), [
    ("openFlow", 1, "triangles"), ("openFlow", 1, "polygons"),
    ("movingObstacle", 2, "triangles"), ("movingObstacle", 2, "polygons"),
    ("movingObstacle", 2, "discs"),
    ("drivenSquare", 3, "triangles"), ("drivenSquare", 3, "polygons"),
    ("drivenSquare", 3, "discs"),
    ("obstaclePair", 2, "triangles"), ("obstaclePair", 2, "polygons"),
    ("obstaclePair", 2, "discs"),
])
def test_continuity_wall_matches_maple_on_registered_bodies(tensor, maple, monkeypatch,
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
    original_rhs = delta._deltaSPH_rhs
    current = {}
    records = []
    returned = []

    def on_stage(ctx, state, boundary, domain):
        current.update(boundary=boundary, extra=gap_rows(ctx, state) if gap_rows else None)

    def observe(boundary, state, domain, kernel, *, out=None):
        rate = original(boundary, state, domain, kernel, out=out)
        assert boundary is current["boundary"]
        records.append(_capture(boundary, state, domain, kernel, rate,
                                sweep=not records, extra_rows=current["extra"]))
        current["rate"] = rate
        return rate

    def rhs(system, dt, config, schemeConfig, *args, **kwargs):
        # The step returns the stage's boundary adjacency and rate beside its update.
        result = original_rhs(system, dt, config, schemeConfig, *args, **kwargs)
        update, adjacency, state, boundary, rate, _, _ = result
        assert boundary is current["boundary"] and rate is current["rate"]
        # The module path, off in the scheme, adds the same rate to the
        # particle continuity rate of the same stage.
        off = delta.computeMomentum(state, config, schemeConfig, adjacency)
        on = delta.computeMomentum(state, config, schemeConfig, adjacency, boundary)
        eps = torch.finfo(rate.dtype).eps
        assert ((on - off - rate).abs() <= 4 * eps * (off.abs() + rate.abs())).all()
        returned.append(update.drhodt)
        return result

    monkeypatch.setattr(delta, "continuityWallRate", observe)
    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    _run_probe(case, tensor, monkeypatch,
               lambda ctx, state: _probe_bodies(ctx, state, case_name, kind), steps=steps,
               params=_case_params(case, case_name, kind), on_stage=on_stage)
    assert len(records) == len(returned) >= steps

    eps = torch.finfo(records[0]["rate"].dtype).eps
    images = set()
    hits = 0
    shared_rows = 0
    for record, (terms, rate, record_images) in zip(records, _maple_reference(maple, records)):
        images |= record_images
        hits += int(terms[..., 2].sum())
        tolerance = _check_terms(record["terms"], terms, record, record["kernel"], eps)
        owners = torch.tensor(record["owners"])
        live = terms[..., 2] > 0
        shared_rows += int(sum(len(set(owners[row].tolist())) > 1 for row in live))

        # Rate tolerance: each hit's gradient tolerance times its relative speed.
        velocities = torch.tensor(record["velocities"], dtype=torch.float64)
        bodies = torch.tensor(record["bodyVelocities"], dtype=torch.float64)
        reach = torch.tensor(record["extent"], dtype=torch.float64).norm()
        wall_speed = (bodies[:, :2].norm(dim=1) + bodies[:, 2].abs() * reach).max()
        densities = torch.tensor(record["densities"], dtype=torch.float64)
        per_row = (terms[..., 2] * tolerance).sum(dim=1)
        rate_tolerance = (densities * (velocities.norm(dim=1) + wall_speed) * per_row
                          + 8 * eps * rate.abs())
        assert ((record["rate"].double() - rate).abs() <= rate_tolerance).all()

    # Every simulation kernel on the first stage's rows and elements.
    first = records[0]
    assert set(first["sweep"]) == set(_KERNELS)
    for name, expected in _maple_sweep(maple, first).items():
        assert expected[..., :2].abs().max() > 0
        _check_terms(first["sweep"][name], expected, first, name, eps)

    # Diagnostic of the approved disc model: its truncation against the exact
    # arc stays within the coefficient bound |f_6| z^6 / (1 - z), with
    # z <= 1/(4 rho (rho - 1)), relative to the largest disc term.
    if any(len(points) == 1 for points in first["elements"]):
        model = _tube_truncation(maple, first)
        assert len(model)
        rho = min(radius / max(first["supports"]) for points, radius
                  in zip(first["elements"], first["radii"]) if len(points) == 1)
        assert rho >= RHO_MIN
        z = 1 / (4 * rho * (rho - 1))
        bound = 273 / 1024 * z ** 6 / (1 - z)
        truncation = (model[:, :2] - model[:, 2:]).abs().max()
        assert truncation <= bound * model[:, 2:].abs().max()

    # Non-vacuous: resolved terms and rates, including the seams and rotation.
    assert hits > 0 and (0, 0) in images
    assert max(record["rate"].abs().max().item() for record in records) > 0
    if case_name == "openFlow":
        assert {(-1, 0), (1, 0)} <= images
    if case_name == "movingObstacle":
        assert {(1, 0), (0, 1)} <= images
        assert any(record["bodyVelocities"][0][2] != 0 for record in records)
    if case_name == "obstaclePair":
        # Gap rows in reach of both obstacles receive both contributions.
        assert shared_rows > 0
