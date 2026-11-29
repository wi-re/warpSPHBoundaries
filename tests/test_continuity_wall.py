"""Qualify the delta+-SPH continuity wall term on registered cases against Maple.

The probe bodies are triangle area meshes beside the cases' sampled walls.
At region 13 of every Runge-Kutta stage, the scheme's own computeMomentum
call is wrapped: it evaluates the element term on the stage's live fields
and returns the sampled rate unchanged, so the element term contributes
nothing to the step. Maple (maple/27_continuity_wall.mpl) evaluates the
kernel-gradient integral and the assembled wall rate on the same
representable inputs.
"""

from importlib import import_module
import math
from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore.wp_type_config import scalar_t

from test_registered_geometry import (_channel_bodies, _maple_literal, _obstacle_body,
                                      _query_rows, _run_probe, maple)  # noqa: F401

# Sum of |coefficients| of each 2D radial polynomial P(q).
_COEFFICIENT_MASS = {"Wendland2": 50, "Wendland4": 1336 / 3}


@wp.kernel(enable_backward=False)
def record_gradients(
    rows: fb.InteractionRows,
    query_slots: wp.array(dtype=wp.int32),
    kernel: wp.int32,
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
            terms[slot, hit.element, 0] = gradient[0]
            terms[slot, hit.element, 1] = gradient[1]
            terms[slot, hit.element, 2] = scalar_t(1)


def _capture(stage, owner, bodies, state, kernel, sampled, rate, assembled):
    group = owner.groups["triangles"]
    elements = wp.to_torch(group.world_points)
    positions, supports = stage.positions, stage.supports
    extent = (stage.domain.max - stage.domain.min)
    periodic = stage.domain.periodic.tolist()
    geometry = {"triangles": (elements.cpu(), positions.new_zeros(len(elements)).cpu())}
    selected = _query_rows(positions.cpu(), supports.cpu(), geometry, extent.cpu(), periodic)
    slots = torch.full((len(positions),), -1, device=positions.device, dtype=torch.int32)
    slots[selected.to(slots.device)] = torch.arange(len(selected), device=slots.device,
                                                    dtype=torch.int32)
    terms = positions.new_zeros((len(selected), len(elements), 3))
    stage.evaluate({"triangles": record_gradients}, inputs=(wp.from_torch(slots), int(kernel.value)),
                   outputs=(wp.from_torch(terms),))
    rows = selected.to(positions.device)
    return dict(
        kernel=kernel.name, queries=positions[rows].tolist(), supports=supports[rows].tolist(),
        elements=elements.tolist(), owners=wp.to_torch(group.body_rows).tolist(),
        centres=torch.stack([body.centerOfMass for body in bodies]).tolist(),
        extent=extent.tolist(), periodic=periodic,
        densities=state.densities[rows].tolist(), velocities=state.velocities[rows].tolist(),
        bodyVelocities=owner.bodyVelocities.tolist(),
        terms=terms.cpu(), rate=rate[rows].cpu(), wall=(assembled - sampled)[rows].cpu(),
        sampled=sampled[rows].cpu(),
    )


def _maple_reference(maple, records):
    root = Path(__file__).resolve().parents[1] / "maple"
    source = [f'read "{root / "26_registered_geometry.mpl"}":',
              f'read "{root / "27_continuity_wall.mpl"}":']
    for record in records:
        arguments = [record[name] for name in (
            "queries", "supports", "elements", "owners", "centres", "extent", "periodic",
            "densities", "velocities", "bodyVelocities")]
        source.append(f'checkContinuity("{record["kernel"]}",'
                      + ",".join(map(_maple_literal, arguments)) + "):")
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=600)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(records) + 1, result.stdout[-2000:]
    references = []
    for block, record in zip(blocks, records):
        terms = torch.zeros(record["terms"].shape, dtype=torch.float64)
        rate = torch.zeros(len(record["queries"]), dtype=torch.float64)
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
        references.append((terms, rate, images))
    return references


def _gradient_tolerance(kernel, supports, extent, eps):
    # Rounding in the monomial contraction is bounded by the coefficient mass
    # times |J_k| <= 2 on each of three edges; the periodic chart shift moves
    # the query by a few ulps of the domain scale.
    h = torch.tensor(supports, dtype=torch.float64)
    scale = {"Wendland2": 7, "Wendland4": 9}[kernel] / (math.pi * h)
    return eps * scale * (6 * _COEFFICIENT_MASS[kernel] + 8 * max(extent) / h)


@pytest.mark.parametrize(("case_name", "steps"), [
    ("openFlow", 1), ("movingObstacle", 2), ("drivenSquare", 3),
])
def test_continuity_wall_matches_maple_on_registered_triangles(tensor, maple, monkeypatch,
                                                               case_name, steps):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs
    from warpSPH.modules.momentum.elementWall import continuityWallRate, requireContinuityWall

    def make_bodies(ctx):
        if case_name == "openFlow":
            channel = _channel_bodies(ctx, "triangles")
            assert channel[-1].discretization.kind == "discs"
            return (), channel[:-1]
        sampled, = ctx.schemeConfig.rigidBodies
        size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"),
                          ctx.param("obstacleAspect"))
        return (sampled,), (_obstacle_body(sampled, "triangles", size, ctx.param("obstacleOffset")),)

    options = {}
    if case_name != "openFlow":
        options["obstacleShape"] = "box"
    if case_name == "movingObstacle":
        options["obstacleOffset"] = [0.75, 0.75]

    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta.computeMomentum
    current = {}
    records = []

    def on_stage(ctx, state, stage, owner, bodies):
        requireContinuityWall(owner.groups, ctx.config)
        current.update(stage=stage, owner=owner, bodies=bodies)

    def momentum(state, config, schemeConfig, adjacency, wall=None):
        assert wall is None
        sampled = original(state, config, schemeConfig, adjacency)
        stage, owner = current["stage"], current["owner"]
        rate = continuityWallRate(stage, state, owner.bodyVelocities, config.kernel)
        assembled = original(state, config, schemeConfig, adjacency, wall=rate)
        records.append(_capture(stage, owner, current["bodies"], state, config.kernel,
                                sampled, rate, assembled))
        return sampled

    monkeypatch.setattr(delta, "computeMomentum", momentum)
    _run_probe(importCase(case_name), tensor, monkeypatch, make_bodies, steps=steps,
               params=options, on_stage=on_stage)
    assert len(records) >= steps

    eps = torch.finfo(records[0]["rate"].dtype).eps
    images = set()
    hits = 0
    for record, (terms, rate, record_images) in zip(records, _maple_reference(maple, records)):
        images |= record_images
        observed = record["terms"].double()
        torch.testing.assert_close(observed[..., 2], terms[..., 2], atol=0, rtol=0)
        hits += int(terms[..., 2].sum())

        tolerance = _gradient_tolerance(record["kernel"], record["supports"], record["extent"], eps)
        error = (observed[..., :2] - terms[..., :2]).abs().amax(dim=(1, 2))
        worst = int((error / tolerance).argmax())
        element = int((observed[worst, :, :2] - terms[worst, :, :2]).abs().amax(dim=1).argmax())
        assert (error <= tolerance).all(), (
            record["queries"][worst], record["supports"][worst], record["elements"][element],
            observed[worst, element].tolist(), terms[worst, element].tolist(), tolerance[worst].item())

        # Rate tolerance: the gradient tolerance times the relative speed per hit.
        velocities = torch.tensor(record["velocities"], dtype=torch.float64)
        bodies = torch.tensor(record["bodyVelocities"], dtype=torch.float64)
        reach = torch.tensor(record["extent"], dtype=torch.float64).norm()
        wall_speed = (bodies[:, :2].norm(dim=1) + bodies[:, 2].abs() * reach).max()
        densities = torch.tensor(record["densities"], dtype=torch.float64)
        per_row = terms[..., 2].sum(dim=1)
        rate_tolerance = (densities * (velocities.norm(dim=1) + wall_speed) * per_row * tolerance
                          + 8 * eps * rate.abs())
        assert ((record["rate"].double() - rate).abs() <= rate_tolerance).all()
        # The scheme's entry point adds the same rate in density-rate units.
        entry_tolerance = rate_tolerance + 4 * eps * record["sampled"].double().abs()
        assert ((record["wall"].double() - rate).abs() <= entry_tolerance).all()

    # Non-vacuous: resolved terms and rates, including the seams and rotation.
    assert hits > 0 and (0, 0) in images
    assert max(record["rate"].abs().max().item() for record in records) > 0
    if case_name == "openFlow":
        assert {(-1, 0), (1, 0)} <= images
    if case_name == "movingObstacle":
        assert {(1, 0), (0, 1)} <= images
        assert any(record["bodyVelocities"][0][2] != 0 for record in records)
