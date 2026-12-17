"""Check the boundary adjacency on the particle rows of registered cases."""

from dataclasses import MISSING, fields, replace
from fractions import Fraction
import sys
from itertools import product
import math
import os
from pathlib import Path
from shutil import which
import subprocess
from typing import NamedTuple

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore.wp_type_config import scalar_t

pytestmark = pytest.mark.registered_case


class ReferenceInputs(NamedTuple):
    queries: list
    supports: list
    elements: list
    radii: list
    owners: list
    centres: list
    extent: list
    periodic: list
    rest: list
    angles: list


@wp.kernel(enable_backward=False)
def record_overlaps(
    rows: fb.InteractionRows,
    query_slots: wp.array(dtype=wp.int32),
    hits: wp.array4d(dtype=scalar_t),
    counts: wp.array(dtype=wp.int32),
):
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0:
        return
    kind = rows.points.shape[1] - 1
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            counts[slot] += 1
            lever = hit.query - hit.centre
            hits[kind, slot, hit.element, 0] += scalar_t(1)
            hits[kind, slot, hit.element, 1] = scalar_t(hit.body)
            hits[kind, slot, hit.element, 2] = lever[0]
            hits[kind, slot, hit.element, 3] = lever[1]


def _fixed_body(descriptor):
    from warpSPH.configurations.rigidBody import RigidBody

    required = {field.name: None for field in fields(RigidBody)
                if field.default is MISSING and field.default_factory is MISSING}
    return RigidBody(**required, discretization=descriptor)


def _at_rest(centre):
    return torch.cat((centre, centre.new_zeros(1)))


def _channel_bodies(ctx, kind):
    """Element bodies `(body, pose, None)` along the channel walls and obstacle."""
    interior = ctx.scratch["interiorDomain"]
    outer = ctx.config.domain
    x = torch.linspace(outer.min[0], outer.max[0], 5, dtype=outer.min.dtype,
                       device=outer.min.device)
    bodies = []
    for bounds in ("min", "max"):
        wall = getattr(interior, bounds)[1]
        outside = getattr(outer, bounds)[1]
        centre = torch.stack((x[2], wall))
        inner_line = torch.stack((x, wall.expand_as(x)), dim=1)
        exposed = None
        if kind == "polygons":
            points = torch.stack((inner_line[:-1], inner_line[1:]), dim=1)
            # Directed edges keep the solid on their left.
            if bounds == "min":
                points = points.flip(1)
        else:
            outer_line = torch.stack((x, outside.expand_as(x)), dim=1)
            first = torch.stack((inner_line[:-1], inner_line[1:], outer_line[:-1]), dim=1)
            second = torch.stack((inner_line[1:], outer_line[1:], outer_line[:-1]), dim=1)
            points = torch.cat((first, second))
            # The strip is periodic along x. AB of each first triangle is
            # the inner face and BC of each second triangle is the outer face.
            exposed = torch.tensor([1] * len(first) + [2] * len(second),
                                   dtype=torch.uint8, device=points.device)
        descriptor = fb.Discretization(kind, points - centre, exposed_edges=exposed)
        bodies.append((_fixed_body(descriptor), _at_rest(centre), None))

    obstacle = ctx.scratch["obstacle"]
    assert obstacle["obstacleType"] == "circle"
    assert obstacle["aspectRatio"] == 1 and obstacle["aoa"] == 0
    centre = outer.min.new_tensor([obstacle["offsetX"], obstacle["offsetY"]])
    descriptor = fb.Discretization("discs", centre.new_zeros((1, 1, 2)),
                                    centre.new_tensor([obstacle["maxExtent"]]))
    return [*bodies, (_fixed_body(descriptor), _at_rest(centre), None)]


def _obstacle_body(state, row, kind, size, centre):
    """An element body `(body, pose, row)` at the pose of sampled body `row`.

    It follows that body's prescribed velocity.
    """
    pose = state.bodyPoses[row].clone()
    assert float(pose[2]) == 0
    offset = pose.new_tensor(centre) - pose[:2]
    if kind == "discs":
        descriptor = fb.Discretization(kind, offset.reshape(1, 1, 2), offset.new_tensor([size]))
    else:
        hx, hy = size
        corners = offset.new_tensor([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        indices = ([[0, 1], [1, 2], [2, 3], [3, 0]] if kind == "polygons"
                   else [[0, 1, 2], [0, 2, 3]])
        rows = torch.tensor(indices, device=corners.device)
        exposed = None
        if kind == "triangles":
            # AB/BC on the first triangle, BC/CA on the second.
            exposed = torch.tensor([0b011, 0b110], dtype=torch.uint8, device=corners.device)
        descriptor = fb.Discretization(kind, corners[rows] + offset, exposed_edges=exposed)
    return _fixed_body(descriptor), pose, row


def _query_rows(positions, supports, geometry, extent, periodic):
    # Stratify actual particles independently of the CSR. Include the domain
    # interior and the support neighbourhood of each element in each chart.
    selected = [torch.arange(0, len(positions), math.ceil(len(positions) / 48))]
    margin = supports[:, None] * 1.25
    for image in product(*[(-1, 0, 1) if axis else (0,) for axis in periodic]):
        query = positions + positions.new_tensor(image) * extent
        for elements, radii, *_ in geometry.values():
            for element, radius in zip(elements, radii):
                lower = element.amin(dim=0) - radius
                upper = element.amax(dim=0) + radius
                # Select candidates on both sides of the live support boundary.
                near = ((lower - margin <= query) & (query <= upper + margin)).all(dim=1)
                rows = near.nonzero().flatten()
                if len(rows):
                    selected.append(rows[::math.ceil(len(rows) / 16)])
    return torch.cat(selected).unique()


def _snapshot(boundary, state, domain, extra_rows):
    positions, supports = state.positions.cpu(), state.supports.cpu()
    geometry = {}
    for kind in boundary.groups:
        group = boundary.groups[kind]
        authors = [(row, body.discretization) for row, body in enumerate(state.rigidBodies)
                   if body.discretization is not None and body.discretization.kind == kind]
        rest = torch.cat([wp.to_torch(descriptor.points).cpu() for _, descriptor in authors])
        owners = [row for row, descriptor in authors for _ in range(descriptor.points.shape[0])]
        radii = (torch.cat([wp.to_torch(descriptor.radii).cpu() for _, descriptor in authors])
                 if kind == "discs" else positions.new_zeros(len(rest)))
        geometry[kind] = (wp.to_torch(group.world_points).cpu(), radii, owners, rest)
    centres = state.bodyPoses[:, :2].tolist()
    angles = state.bodyPoses[:, 2].tolist()
    extent = (domain.max - domain.min).cpu()
    periodic = domain.periodic.tolist()
    selected = _query_rows(positions, supports, geometry, extent, periodic)
    if extra_rows is not None:
        selected = torch.cat((selected, extra_rows)).unique()
    slots = torch.full((len(positions),), -1, device=state.positions.device, dtype=torch.int32)
    slots[selected.to(device=slots.device)] = torch.arange(len(selected), device=slots.device,
                                                            dtype=slots.dtype)
    max_elements = max(len(elements) for elements, *_ in geometry.values())
    observed = state.positions.new_zeros((3, len(selected), max_elements, 4))
    counts = torch.zeros(len(selected), dtype=torch.int32, device=slots.device)
    boundary.evaluate(dict.fromkeys(geometry, record_overlaps), state.positions, state.supports, domain,
                      inputs=(wp.from_torch(slots),),
                      outputs=(wp.from_torch(observed), wp.from_torch(counts)))
    observed = observed.cpu()
    data = {}
    for kind, (elements, radii, owners, rest) in geometry.items():
        inputs = ReferenceInputs(
            positions[selected].tolist(), supports[selected].tolist(), elements.tolist(),
            radii.tolist(), owners, centres, extent.tolist(), periodic, rest.tolist(), angles,
        )
        data[kind] = (inputs, observed[elements.shape[1] - 1, :, :len(elements)], selected)
    return data, counts.cpu()


def _maple_literal(value):
    if isinstance(value, list):
        return "[" + ",".join(map(_maple_literal, value)) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(Fraction(value))


def _compare(maple, snapshots):
    oracle = Path(__file__).resolve().parents[1] / "maple" / "26_registered_geometry.mpl"
    source = [f'read "{oracle}":']
    for inputs, _, _ in snapshots:
        source.append("checkStage(" + ",".join(map(_maple_literal, inputs)) + "):")
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=90)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(snapshots) + 1, result.stdout
    images = set()
    bodies = set()
    coverage = []
    for block, (inputs, observed, selected) in zip(blocks, snapshots):
        expected = observed.new_zeros(observed.shape)
        world = observed.new_tensor(inputs.elements)
        placed = torch.full_like(world, float("nan"))
        body_rows = {}
        for line in block.splitlines():
            if line.startswith("point,"):
                _, element, vertex, x, y = line.split(",")
                placed[int(element), int(vertex)] = world.new_tensor([float(x), float(y)])
            if not line.startswith("hit,"):
                continue
            _, row, element, body, sx, sy, lx, ly = line.split(",")
            row, element, body = int(row), int(element), int(body)
            assert expected[row, element, 0] == 0, "A support overlaps two periodic images"
            expected[row, element] = observed.new_tensor([1, body, float(Fraction(lx)),
                                                          float(Fraction(ly))])
            images.add((int(sx), int(sy)))
            bodies.add(body)
            body_rows.setdefault(body, set()).add(int(selected[row]))
        mismatches = (observed[..., 0] != expected[..., 0]).nonzero().tolist()
        assert not mismatches, [
            (int(selected[row]), element, inputs.queries[row], inputs.supports[row],
             inputs.elements[element], observed[row, element, 0].item(), expected[row, element, 0].item())
            for row, element in mismatches[:12]
        ]
        torch.testing.assert_close(observed[..., 1], expected[..., 1], atol=0, rtol=0)
        # The lever is in simulation length units. Subtraction in a shifted
        # chart can lose a few ulps of the domain scale even for a small lever.
        tolerance = 4 * torch.finfo(observed.dtype).eps * max(inputs.extent)
        torch.testing.assert_close(world, placed, atol=tolerance, rtol=0)
        torch.testing.assert_close(observed[..., 2:], expected[..., 2:], atol=tolerance, rtol=0)
        coverage.append((expected[..., 0].sum(dim=1, dtype=torch.int32), body_rows))
    return images, bodies, coverage


@pytest.fixture
def maple():
    pytest.importorskip("warpSPH")
    maple = os.environ.get("MAPLE_BIN") or which("maple")
    if maple is None:
        pytest.skip("Maple is required for independent registered-case references")
    return maple


def _attach_probes(state, probes, regions):
    """`state` with element bodies `(body, pose, source)` appended to its roster.

    Returns the new state and the `(source, row)` pairs of bodies that
    follow a sampled body's velocity.
    """
    from warpSPH.rigidBody import attachRigidBodies, withRoster

    if not state.rigidBodies:
        state = attachRigidBodies(state, regions)
    roster = len(state.rigidBodies)
    bodies, poses, velocities, pairs = [], [], [], []
    for row, (body, pose, source) in enumerate(probes, start=roster):
        body.bodyID = row
        bodies.append(body)
        poses.append(pose)
        velocities.append(pose.new_zeros(3) if source is None else state.bodyVelocities[source].clone())
        if source is not None:
            pairs.append((source, row))
    poses, velocities = torch.stack(poses), torch.stack(velocities)
    if roster:
        poses = torch.cat((state.bodyPoses, poses))
        velocities = torch.cat((state.bodyVelocities, velocities))
    return withRoster(state, (*state.rigidBodies, *bodies), bodyPoses=poses, bodyVelocities=velocities,
                      bodyAccelerations=torch.zeros_like(poses)), pairs


def _fluid_snapshot(state):
    """Freeze the fluid rows and element bodies for a sampled-stencil comparison."""
    from warpSPH.rigidBody import withRoster

    fluid = state.kinds == 0
    element_rows = [i for i, body in enumerate(state.rigidBodies) if body.discretization is not None]
    snapshot = type(state)(
        **{name: getattr(state, name)[fluid] for name in (
            "positions", "supports", "masses", "densities", "velocities", "kinds", "materials", "UIDs")},
        UIDcounter=state.UIDcounter,
    )
    return withRoster(snapshot, (state.rigidBodies[i] for i in element_rows),
                      bodyPoses=state.bodyPoses[element_rows],
                      bodyVelocities=state.bodyVelocities[element_rows],
                      bodyAccelerations=state.bodyAccelerations[element_rows])


def run_observed_delta(case, tensor, observe, *, probes, steps, params, graph=False,
                       observe_search=None):
    """Observe the stage search and returned outputs without replacing solver calls."""
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.runner import run
    from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs, deltaSPH_step
    from warpSPH.utils.cudaGraph import GraphedIntegratorStep

    like = tensor(0)
    code = GraphedIntegratorStep.finish.__code__ if graph else _deltaSPH_rhs.__code__
    previous = sys.getprofile()
    last_completed_replays = 0

    def trace(frame, event, result):
        nonlocal last_completed_replays
        if event != "return" or result is None:
            return
        if (observe_search is not None and frame.f_code is buildBoundaryAdjacency.__code__
                and frame.f_back.f_code is deltaSPH_step.__code__):
            # Finalization also places elements but does not own a force stage.
            observe_search(result, frame.f_locals)
        if observe is None or frame.f_code is not code:
            return
        if graph:
            step_graph = frame.f_locals["self"]
            # An eager fallback increments both counters before finish returns.
            completed_replays = step_graph.replays - step_graph.fallbacks
            replayed = step_graph.disabled is None and completed_replays > last_completed_replays
            last_completed_replays = completed_replays
            for stage in result.stages:
                observe((stage.update, *stage.aux), {"replayed": replayed})
        else:
            observe(result, frame.f_locals)

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        if probes is not None:
            system.state, _ = _attach_probes(system.state, probes(ctx, system.state), ctx.schemeConfig.regions)

    sys.setprofile(trace)
    try:
        result = run(replace(case, initialConditions=initial_conditions), device=str(like.device),
                     precision=str(like.dtype).rsplit(".", 1)[-1], nSteps=steps, cudaGraph=graph,
                     plot=False, video=False, store=False, show=False, progress=False, quiet=True,
                     params=params)
    finally:
        sys.setprofile(previous)
    assert result.nSteps == steps and not result.diverged
    return result


def _run_probe(case, tensor, make_bodies, *, steps, params, select_rows=None, observe_stage=None):
    """Run `case` with element bodies added to its rigid-body roster.

    `make_bodies(ctx, state)` returns element bodies `(body, pose, source)`.
    A body with a source row follows that sampled body's prescribed
    velocity. The roster is the case's own state, so the delta-SPH step
    runs its boundary search on it. Select the rows when search returns,
    then record either those overlaps or the corresponding stage outputs.
    """
    snapshots = {}
    shared_results = []
    accepted_steps = []
    context = {}

    def observe_search(boundary, inputs):
        state, domain = inputs["state"], inputs["domain"]
        extra_rows = select_rows(context["ctx"], state) if select_rows is not None else None
        if observe_stage is None:
            data, counts = _snapshot(boundary, state, domain, extra_rows)
            for geometry, snapshot in data.items():
                snapshots.setdefault(geometry, []).append(snapshot)
            shared_results.append((counts, extra_rows))
        else:
            context["extra_rows"] = extra_rows

    def observe_rhs(result, inputs):
        observe_stage(result, inputs, context.pop("extra_rows"))

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        system.state, pairs = _attach_probes(system.state, make_bodies(ctx, system.state), ctx.schemeConfig.regions)
        context.update(ctx=ctx, pairs=pairs)

    def post_step(ctx, state, step):
        if case.postStep is not None:
            case.postStep(ctx, state, step)
        # The element bodies keep the prescribed velocities of the sampled ones.
        for source, row in context["pairs"]:
            state.state.bodyVelocities[row] = state.state.bodyVelocities[source]

    def accepted(ctx, state, step):
        if case.acceptedStep is not None:
            case.acceptedStep(ctx, state, step)
        accepted_steps.append(step)

    run_case = replace(case, initialConditions=initial_conditions, postStep=post_step,
                       acceptedStep=accepted)
    result = run_observed_delta(run_case, tensor, observe_rhs if observe_stage is not None else None,
                                probes=None, steps=steps, params=params, observe_search=observe_search)
    assert not result.diverged and accepted_steps == list(range(1, steps + 1))
    if observe_stage is None:
        assert len(shared_results) == 2 * steps
    particles = result.state.state
    for field in ("positions", "velocities", "densities", "supports"):
        assert torch.isfinite(getattr(particles, field)).all(), field
    return snapshots, shared_results, result.state


@pytest.mark.parametrize(("case_name", "kind"), [
    ("openFlow", "triangles"), ("openFlow", "polygons"),
    ("movingObstacle", "triangles"), ("movingObstacle", "polygons"),
    ("movingObstacle", "discs"), ("drivenSquare", "discs"),
])
def test_registered_geometry_matches_exact_world_overlaps(tensor, maple, case_name, kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs

    def make_bodies(ctx, state):
        if case_name == "openFlow":
            # Isolate the two straight channel walls. The one-support disc
            # is covered by the registered continuity test.
            return _channel_bodies(ctx, kind)[:-1]
        assert len(state.rigidBodies) == 1
        size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"),
                          ctx.param("obstacleAspect"))
        return [_obstacle_body(state, 0, kind, size, ctx.param("obstacleOffset"))]

    options = {}
    if case_name != "openFlow":
        options["obstacleShape"] = "circle" if kind == "discs" else "box"
    if case_name == "movingObstacle":
        # Start the box at the seams so the first rotation carries vertices
        # across them. The circle is in reach of supports across both seams.
        offset = 0.71875 if kind == "discs" else 0.75
        options["obstacleOffset"] = [offset, offset]
    steps = {"openFlow": 1, "movingObstacle": 2, "drivenSquare": 3}[case_name]
    snapshots, _, _ = _run_probe(importCase(case_name), tensor, make_bodies,
                              steps=steps, params=options)
    series = snapshots[kind]
    images, bodies, _ = _compare(maple, series)
    assert (0, 0) in images
    first, last = series[0][0], series[-1][0]
    if case_name == "openFlow":
        # The sampled channel and obstacle share boundary region 0.
        # The lower and upper wall probes follow at roster rows 1 and 2.
        assert bodies == {1, 2}
        assert {(-1, 0), (1, 0)} <= images
    elif case_name == "movingObstacle":
        assert first.angles != last.angles and bodies == {1}
        assert {(1, 0), (0, 1)} <= images
        if kind != "discs":
            assert (1, 1) in images
            for axis, extent in enumerate(last.extent):
                assert max(point[axis] for element in first.elements for point in element) == extent / 2
                assert max(point[axis] for element in last.elements for point in element) > extent / 2
    else:
        assert first.elements != last.elements and bodies == {1}


@pytest.mark.parametrize("upper_kind", ["discs", "polygons", "triangles"])
def test_obstacle_pair_gap_action_receives_both_bodies(tensor, maple, upper_kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.common.weaklyCompressible import shapeArgs
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry

    kinds = ("discs", upper_kind)

    def make_bodies(ctx, state):
        assert [body.bodyID for body in state.rigidBodies] == [0, 1]
        probes = []
        for row, (kind, (shape, half_size, centre)) in enumerate(zip(kinds, obstacleGeometry(ctx), strict=True)):
            size, = shapeArgs(shape, half_size)
            probes.append(_obstacle_body(state, row, kind, size, centre))
        return probes

    def gap_rows(ctx, state):
        _, half_size, centre = obstacleGeometry(ctx)[1]
        gap_half = centre[1] - half_size
        fluid = state.kinds == 0
        near_centres = state.positions[:, 0].abs() < half_size / 4
        between_faces = state.positions[:, 1].abs() < gap_half
        return (fluid & near_centres & between_faces).nonzero().flatten().cpu()

    variant = "default" if upper_kind == "discs" else "circleBox"
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    snapshots, shared, _ = _run_probe(case, tensor, make_bodies,
                                   steps=2, params=params, select_rows=gap_rows)
    assert set(snapshots) == set(kinds)
    coverage = [_compare(maple, series)[2] for series in snapshots.values()]
    for (counts, gap), *group_results in zip(shared, *coverage, strict=True):
        expected = torch.zeros_like(counts)
        rows_by_body = {}
        for group_counts, group_rows in group_results:
            expected += group_counts
            for body, rows in group_rows.items():
                rows_by_body.setdefault(body, set()).update(rows)
        torch.testing.assert_close(counts, expected, atol=0, rtol=0)
        assert set(rows_by_body) == {2, 3}
        assert rows_by_body[2].intersection(rows_by_body[3], gap.tolist())
