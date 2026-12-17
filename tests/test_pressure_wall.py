"""Qualify the delta+-SPH element pressure wall on registered cases against Maple.

Element bodies (triangle area meshes, directed edges with the solid on the
left, or discs) are added to the cases' rosters beside their sampled walls.
In region 14 of every Runge-Kutta stage the step evaluates, for each fluid
row, the element-wall pressure acceleration with the per-body contact
pressure `P^c = P_i + grad P_i . (x^c - x_i)` and adds each element's
reaction to the element load section of the stage loads. The default case
runs use their configured pressure form. A separate OpenFlow run exercises
the opt-in renormalized acceleration, whose pressure reaction is unmeasured.
Both mixed-roster paths return the acceleration beside the sampled update.

The test observes that call and the step's return. Maple
(maple/61_pressure_wall.mpl) evaluates on the same representable inputs (the
stage's positions, supports, densities, masses, pressures, the pressure
gradient the step passed and its pair form):
- the closest point of each body overlapping the support, in closed form;
- each element's kernel-gradient integral `G`;
- the acceleration `-(1/rho_i) sum p_iE G_iE`;
- on the last stage (the fluid starts at rest), over every fluid row in
  reach of an element, each element's reaction and each body's opposite
  fluid force and torque.
"""

from dataclasses import replace
import math
from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.wp_type_config import scalar_t

from test_continuity_wall import (_case_params, _check_terms, _gradient_tolerance, _probe_bodies,
                                  record_gradients)
from test_registered_geometry import (_fluid_snapshot, _maple_literal, _obstacle_body, _query_rows,
                                      maple, run_observed_delta)  # noqa: F401

pytestmark = pytest.mark.registered_case

PRESSURE = 0
_POINTS = {"discs": 1, "polygons": 2, "triangles": 3}


@wp.kernel(enable_backward=False)
def record_contacts(rows: fb.InteractionRows, query_slots: wp.array(dtype=wp.int32),
                    contacts: wp.array3d(dtype=scalar_t)):
    """The offset to each body's closest point, for bodies with an active element."""
    particle = wp.tid()
    slot = query_slots[particle]
    if slot < 0:
        return
    candidate = int(0)
    count = fb.interaction_count(rows, particle)
    while candidate < count:
        contact = fb.body_contact(rows, particle, candidate)
        if contact.active:
            body = int(contact.body)
            contacts[slot, body, 0] = contact.offset[0]
            contacts[slot, body, 1] = contact.offset[1]
            contacts[slot, body, 2] = scalar_t(1)
        candidate = int(contact.end)


@wp.kernel(enable_backward=False)
def record_load_scales(rows: fb.InteractionRows, kinds: wp.array(dtype=wp.int32),
                       masses: wp.array(dtype=scalar_t), densities: wp.array(dtype=scalar_t),
                       pressures: wp.array(dtype=scalar_t), gradients: wp.array(dtype=vec2),
                       kernel: wp.int32, scales: wp.array2d(dtype=scalar_t)):
    """Per element: sum of |F_iE| bounds, of |lever| |F_iE| and the contribution count.

    `|p_iE| <= |P_i| + |P^c_ib|` for every pair form. Only the error scale of
    the atomic sums uses these; no expected value does.
    """
    particle = wp.tid()
    if kinds[particle] != 0:
        return
    pressure = pressures[particle]
    volume = masses[particle] / densities[particle]
    candidate = int(0)
    count = fb.interaction_count(rows, particle)
    while candidate < count:
        contact = fb.body_contact(rows, particle, candidate)
        bound = wp.abs(pressure) + wp.abs(pressure + wp.dot(gradients[particle], contact.offset))
        for neighbor in range(candidate, int(contact.end)):
            hit = fb.element_interaction(rows, particle, neighbor)
            if hit.active:
                size = volume * bound * wp.length(fb.kernel_gradient(rows, particle, hit, kernel))
                element = int(hit.element)
                wp.atomic_add(scales, element, 0, size)
                wp.atomic_add(scales, element, 1, size * wp.length(hit.query - hit.centre))
                wp.atomic_add(scales, element, 2, scalar_t(1))
        candidate = int(contact.end)


def _geometry(boundary):
    """Elements of every discretization in the step's order, with offsets by points per element."""
    elements, radii, owners, offsets = [], [], [], {}
    for kind in boundary.lists:
        group = boundary.groups[kind]
        points = wp.to_torch(group.world_points)
        offsets[kind] = len(elements)
        elements += points.tolist()
        radii += (wp.to_torch(group.radii).tolist() if kind == "discs" else [0.0] * len(points))
        owners += wp.to_torch(group.body_rows).tolist()
    return elements, radii, owners, offsets


def _near_rows(state, elements, radii, extent, periodic):
    """Every fluid row whose support may reach an element in some periodic image."""
    positions, supports = state.positions.cpu().double(), state.supports.cpu().double()
    near = torch.zeros(len(positions), dtype=torch.bool)
    images = torch.tensor([[sx, sy] for sx in ((-1, 0, 1) if periodic[0] else (0,))
                           for sy in ((-1, 0, 1) if periodic[1] else (0,))], dtype=torch.float64)
    margin = 1.25 * supports[:, None]
    for points, radius in zip(elements, radii):
        points = torch.tensor(points, dtype=torch.float64)
        lower, upper = points.amin(0) - radius, points.amax(0) + radius
        for image in images:
            query = positions + image * torch.tensor(extent, dtype=torch.float64)
            near |= ((lower - margin <= query) & (query <= upper + margin)).all(dim=1)
    return (near & (state.kinds.cpu() == 0)).nonzero().flatten()


def _capture(boundary, state, config, schemeConfig, gradients, acceleration, *, full, matrices=None):
    domain, kernel = config.domain, config.kernel
    elements, radii, owners, offsets = _geometry(boundary)
    extent = (domain.max - domain.min).tolist()
    periodic = domain.periodic.tolist()
    fluid = state.kinds.cpu() == 0
    if full or matrices is not None:
        selected = _near_rows(state, elements, radii, extent, periodic)
    else:
        geometry = {kind: (wp.to_torch(boundary.groups[kind].world_points).cpu(),
                           (wp.to_torch(boundary.groups[kind].radii).cpu() if kind == "discs"
                            else state.positions.new_zeros(len(boundary.groups[kind])).cpu()))
                    for kind in boundary.lists}
        selected = _query_rows(state.positions.cpu(), state.supports.cpu(), geometry,
                               torch.tensor(extent), periodic)
        selected = selected[fluid[selected]]
    device = state.positions.device
    slots = torch.full((len(state.positions),), -1, device=device, dtype=torch.int32)
    slots[selected.to(device)] = torch.arange(len(selected), device=device, dtype=torch.int32)
    by_count = torch.zeros(4, dtype=torch.int32, device=device)
    for kind, offset in offsets.items():
        by_count[_POINTS[kind]] = offset
    terms = state.positions.new_zeros((len(selected), len(elements), 3))
    boundary.evaluate(dict.fromkeys(boundary.lists, record_gradients), state.positions, state.supports, domain,
                      inputs=(wp.from_torch(slots), int(kernel.value), wp.from_torch(by_count)),
                      outputs=(wp.from_torch(terms),))
    contacts = state.positions.new_zeros((len(selected), len(state.rigidBodies), 3))
    boundary.evaluate(dict.fromkeys(boundary.lists, record_contacts), state.positions, state.supports, domain,
                      inputs=(wp.from_torch(slots),), outputs=(wp.from_torch(contacts),))
    rows = selected.to(device)
    surface = state.surfaceIndicators
    return dict(
        kernel=kernel.name, form=schemeConfig.pressureForceTerm.name, full=full, selected=selected,
        restDensity=float(schemeConfig.fluid.restDensity),
        queries=state.positions[rows].tolist(), supports=state.supports[rows].tolist(),
        elements=elements, radii=radii, owners=owners, offsets=offsets,
        centres=state.bodyPoses[:, :2].tolist(), extent=extent, periodic=periodic,
        densities=state.densities[rows].tolist(), masses=state.masses[rows].tolist(),
        pressures=state.pressures[rows].tolist(), gradients=gradients[rows].tolist(),
        surface=(surface[rows].tolist() if surface is not None else [0] * len(selected)),
        matrices=matrices[rows].tolist() if matrices is not None else [],
        terms=terms.cpu(), contacts=contacts.cpu(), acceleration=acceleration[rows].cpu(),
        nonfluid=acceleration[~fluid.to(device)].cpu(),
        live_rows=(acceleration.abs().sum(dim=1) > 0).nonzero().flatten().cpu(),
        fluid_force=(state.masses[:, None] * acceleration).double().sum(0).cpu(),
        fluid_scale=float((state.masses[:, None] * acceleration).double().norm(dim=1).sum()),
    )


def _run_maple(maple, records):
    root = Path(__file__).resolve().parents[1] / "maple"
    source = [f'read "{root / name}":' for name in
              ("26_registered_geometry.mpl", "27_continuity_wall.mpl", "62_affine_trace.mpl",
               "61_pressure_wall.mpl")]
    for record in records:
        arguments = ",".join(map(_maple_literal, [record[name] for name in (
            "queries", "supports", "elements", "radii", "owners", "centres", "extent", "periodic",
            "densities", "masses", "pressures", "gradients", "surface", "matrices")]))
        source.append(f'checkPressure("{record["kernel"]}","{record["form"]}",{arguments},'
                      f'{_maple_literal(record["restDensity"])},{_maple_literal(record["full"])}):')
    result = subprocess.run([maple, "-q"], input="\n".join(source) + "\nquit:\n",
                            text=True, capture_output=True, check=True, timeout=3600)
    assert not result.stderr, result.stderr
    blocks = result.stdout.split("stage-complete\n")
    assert len(blocks) == len(records) + 1, result.stdout[-2000:]
    return [_parse(block, record) for block, record in zip(blocks, records)]


def _parse(block, record):
    rows, elements, bodies = len(record["queries"]), len(record["elements"]), len(record["centres"])
    terms = torch.zeros((rows, elements, 3), dtype=torch.float64)
    images = torch.zeros((rows, elements, 2), dtype=torch.float64)
    contacts = torch.zeros((rows, bodies, 3), dtype=torch.float64)
    acceleration = torch.zeros((rows, 2), dtype=torch.float64)
    loads = torch.zeros((elements, 4), dtype=torch.float64)
    fluid = torch.zeros((bodies, 3), dtype=torch.float64)
    for line in block.splitlines():
        fields = line.split(",")
        if fields[0] == "term":
            row, element, sx, sy = map(int, fields[1:5])
            assert terms[row, element, 2] == 0, "A support overlaps two periodic images"
            terms[row, element] = torch.tensor([float(fields[5]), float(fields[6]), 1.0], dtype=torch.float64)
            images[row, element] = torch.tensor([sx, sy], dtype=torch.float64)
        elif fields[0] == "contact":
            row, body = map(int, fields[1:3])
            contacts[row, body] = torch.tensor([float(fields[3]), float(fields[4]), 1.0], dtype=torch.float64)
        elif fields[0] == "accel":
            acceleration[int(fields[1])] = torch.tensor([float(fields[2]), float(fields[3])], dtype=torch.float64)
        elif fields[0] == "element":
            loads[int(fields[1])] = torch.tensor(list(map(float, fields[2:6])), dtype=torch.float64)
        elif fields[0] == "fluid":
            fluid[int(fields[1])] = torch.tensor(list(map(float, fields[2:5])), dtype=torch.float64)
    return dict(terms=terms, images=images, contacts=contacts, acceleration=acceleration,
                loads=loads, fluid=fluid)


def _pair_pressure(form, pressure, contact, surface):
    if form == "conservative":
        return contact - pressure
    if form == "nonConservative":
        return contact + pressure
    if form == "Antuono":
        return torch.where((pressure >= 0) | (surface == 1), contact + pressure, contact - pressure)
    if form == "i":
        return pressure.expand_as(contact)
    assert form == "j"
    return contact


def _check_record(record, expected, eps):
    """Contacts, G and the acceleration of one stage; returns the per-interaction terms."""
    length = max(record["extent"])
    # Contact points: chart shifts and the disc's square root lose a few
    # ulps of the domain scale.
    observed = record["contacts"].double()
    torch.testing.assert_close(observed[..., 2], expected["contacts"][..., 2], atol=0, rtol=0)
    contact_tolerance = 16 * eps * length
    error = (observed[..., :2] - expected["contacts"][..., :2]).abs().amax()
    if error > contact_tolerance:
        flat = (observed[..., :2] - expected["contacts"][..., :2]).abs().amax(-1)
        row, body = divmod(int(flat.argmax()), flat.shape[1])
        owners = record["owners"]
        raise AssertionError((error, contact_tolerance, row, body, record["queries"][row], record["supports"][row],
                              observed[row, body].tolist(), expected["contacts"][row, body].tolist(),
                              [(e, r) for e, r, o in zip(record["elements"], record["radii"], owners) if o == body]))

    gradient_tolerance = _check_terms(record["terms"], expected["terms"], record, record["kernel"], eps)

    # The step's contribution is G contracted with its own pair pressure.
    owners = torch.tensor(record["owners"])
    live = expected["terms"][..., 2] > 0
    G = expected["terms"][..., :2]
    offset = expected["contacts"][:, owners, :2]
    pressure = torch.tensor(record["pressures"], dtype=torch.float64)[:, None]
    gradient = torch.tensor(record["gradients"], dtype=torch.float64)[:, None, :]
    surface = torch.tensor(record["surface"])[:, None]
    contact = pressure + (gradient * offset).sum(-1)
    density = torch.tensor(record["densities"], dtype=torch.float64)
    pair = _pair_pressure(record["form"], pressure, contact, surface) * live
    magnitude = (pressure.abs() + contact.abs()) * live
    G_norm = G.norm(dim=-1)
    term_tolerance = (magnitude * gradient_tolerance
                      + gradient.norm(dim=-1) * contact_tolerance * G_norm
                      + 8 * eps * (magnitude + gradient.norm(dim=-1) * offset.norm(dim=-1)) * G_norm
                      ) * live
    term = pair[..., None] * G
    if record["matrices"]:
        unrenormalized = -term.sum(1) / density[:, None]
        unrenormalized_tolerance = (term_tolerance.sum(1) + 8 * eps * term.norm(dim=-1).sum(1)) / density
        matrices = torch.tensor(record["matrices"], dtype=torch.float64)
        matrix_norm = matrices.abs().sum(dim=-1).amax(dim=-1)
        # Propagate the existing componentwise bound through L_i. The
        # absolute matrix–vector product bounds rounding in its dot products.
        bound = (matrices.abs()[:, None] @ G.abs()[..., None]).squeeze(-1).amax(dim=-1)
        term_tolerance = matrix_norm[:, None] * term_tolerance + 8 * eps * magnitude * bound
        term = (matrices[:, None] @ term[..., None]).squeeze(-1)
    acceleration_tolerance = (term_tolerance.sum(1) + 8 * eps * term.norm(dim=-1).sum(1)) / density
    matrix_separation = None
    if record["matrices"]:
        difference = (unrenormalized - expected["acceleration"]).abs().amax(dim=1)
        matrix_separation = (difference - unrenormalized_tolerance - acceleration_tolerance).max().item()
    resolved = int((expected["acceleration"].abs().amax(dim=1) > 100 * acceleration_tolerance).sum())
    error = (record["acceleration"].double() - expected["acceleration"]).abs().amax(dim=1)
    worst = int((error / acceleration_tolerance.clamp_min(1e-300)).argmax())
    assert (error <= acceleration_tolerance).all(), (
        worst, record["queries"][worst], record["acceleration"][worst].tolist(),
        expected["acceleration"][worst].tolist(), acceleration_tolerance[worst].item())
    return term, term_tolerance, live, resolved, matrix_separation


def _check_loads(record, expected, loads, bodies, term, term_tolerance, live, eps):
    """Element reactions and body loads of a full stage against Maple."""
    length = max(record["extent"])
    selected = set(record["selected"].tolist())
    assert set(record["live_rows"].tolist()) <= selected, "A fluid row in reach of an element was not checked"
    volume = (torch.tensor(record["masses"], dtype=torch.float64)
              / torch.tensor(record["densities"], dtype=torch.float64))[:, None]
    owners = torch.tensor(record["owners"])
    queries = torch.tensor(record["queries"], dtype=torch.float64)[:, None, :]
    images = expected["images"] * torch.tensor(record["extent"], dtype=torch.float64)
    centres = torch.tensor(record["centres"], dtype=torch.float64)[owners][None]
    lever = (queries + images - centres) * live[..., None]
    force = volume[..., None] * term
    force_norm = force.norm(dim=-1)
    count = live.sum(0)
    force_tolerance = (volume * term_tolerance).sum(0) + 4 * count * eps * force_norm.sum(0)
    torque_tolerance = (volume * term_tolerance * lever.norm(dim=-1)).sum(0) + 8 * eps * length * force_norm.sum(0) \
        + 4 * count * eps * (force_norm * lever.norm(dim=-1)).sum(0)
    error = (loads - expected["loads"][:, :3]).abs()
    assert (error[:, :2].amax(1) <= force_tolerance).all(), (error, force_tolerance)
    assert (error[:, 2] <= torque_tolerance).all(), (error, torque_tolerance)
    # Each element's reaction sums row contributions that can cancel (pressures
    # of both signs); the rows are resolved in _check_record. Here the Maple
    # load exceeds its tolerance on some element, so a missing or zero element
    # load cannot pass.
    loaded = force_tolerance > 0
    ratio = expected["loads"][loaded, :2].abs().amax(1) / force_tolerance[loaded]
    print(f"element resolution: max {float(ratio.max()):.3e}, median {float(ratio.median()):.3e}")
    resolved = float(ratio.max())

    for body in owners.unique().tolist():
        mine = owners == body
        segment = 2 * int(mine.sum()) * eps
        body_force = force_tolerance[mine].sum() + segment * expected["loads"][mine, :2].norm(dim=1).sum()
        body_torque = torque_tolerance[mine].sum() + segment * expected["loads"][mine, 2].abs().sum()
        measured = bodies[body, PRESSURE]
        # The reaction is the opposite of the force and torque the fluid receives.
        fluid = expected["fluid"][body]
        assert ((measured[:2] + fluid[:2]).abs() <= body_force).all(), (body, measured, fluid, body_force)
        assert abs(measured[2] + fluid[2]) <= body_torque, (body, measured, fluid, body_torque)
        # A balanced torque (a disc's central load) is the absolute residual
        # above, reported against the body's physical torque scale.
        torque_scale = float((force_norm * lever.norm(dim=-1))[:, mine].sum())
        print(f"body {body}: torque {float(measured[2]):.3e}, residual "
              f"{float(abs(measured[2] + fluid[2])):.3e}, scale {torque_scale:.3e}")
        print(f"body {body}: force {fluid[:2].tolist()}, residual "
              f"{float((measured[:2] + fluid[:2]).abs().max()):.3e}, tolerance {float(body_force):.3e}, "
              f"scale {float(force_norm[:, mine].sum()):.3e}")
    return resolved


def _observe(case, case_name, kind, tensor, steps):
    records = []

    def observe(result, inputs):
        _, _, state, boundary, _, acceleration, *_, loads = result
        assert inputs["pressureRenormalizationState"] is None
        record = _capture(boundary, state, inputs["config"], inputs["schemeConfig"],
                          inputs["pressureGradients"], acceleration, full=len(records) == 2 * steps - 1)
        record.update(
            bodies=loads.bodies.detach().cpu().double(), measured=loads.measured.detach().cpu(),
            element_loads={key: value.detach().cpu().double() for key, value in loads.elements[PRESSURE].items()},
            element_bodies=[row for row, body in enumerate(state.rigidBodies) if body.discretization is not None])
        records.append(record)

    run_observed_delta(case, tensor, observe,
                       probes=lambda ctx, state: _probe_bodies(ctx, state, case_name, kind),
                       steps=steps, params=_case_params(case, case_name, kind))
    assert len(records) == 2 * steps
    return records


@pytest.mark.parametrize(("case_name", "steps", "kind"), [
    ("openFlow", 1, "triangles"), ("openFlow", 1, "polygons"),
    ("movingObstacle", 2, "triangles"), ("movingObstacle", 2, "polygons"),
    ("movingObstacle", 2, "discs"),
    ("drivenSquare", 2, "polygons"),
    ("obstaclePair", 2, "triangles"), ("obstaclePair", 2, "polygons"),
    ("obstaclePair", 2, "discs"),
])
def test_pressure_wall_matches_maple_on_registered_bodies(tensor, maple, case_name, steps, kind):
    from warpSPH.cases import importCase

    case = importCase(case_name)
    records = _observe(case, case_name, kind, tensor, steps)
    # The cases' configured form; none runs symmetric or renormalized.
    assert all(record["form"] == "Antuono" for record in records)
    eps = torch.finfo(records[0]["acceleration"].dtype).eps
    references = _run_maple(maple, records)

    resolved_rows, resolved = 0, 0.0
    for record, expected in zip(records, references):
        assert (record["nonfluid"] == 0).all(), "Only fluid rows take the element pressure"
        assert record["measured"][record["element_bodies"], PRESSURE].all()
        term, term_tolerance, live, rows, _ = _check_record(record, expected, eps)
        resolved_rows += rows
        if case_name == "openFlow":
            # Resolve the obstacle separately from the two channel walls.
            disc = record["offsets"]["discs"]
            radius = record["radii"][disc]
            assert radius > 0
            one_support = torch.tensor(record["supports"], dtype=torch.float64) == radius
            gradient = expected["terms"][:, disc, :2].abs().amax(1)
            tolerance = _gradient_tolerance(record["kernel"], record, eps)[:, disc]
            resolved_disc = live[:, disc] & one_support & (gradient > 100 * tolerance)
            assert resolved_disc.count_nonzero() >= 2, (radius, gradient, tolerance)
        loads = torch.cat([record["element_loads"][kind] for kind in record["offsets"]])
        bodies = record["bodies"]
        # Newton's third law in the step's own outputs: the fluid's total
        # element-wall force and the element bodies' total reaction cancel.
        total = bodies[record["element_bodies"], PRESSURE, :2].sum(0)
        # Both sides round with the magnitude of the forces they add.
        scale = record["fluid_scale"] + float(loads[:, :2].norm(dim=1).sum())
        residual = (record["fluid_force"] + total).abs().max()
        assert residual <= 8 * len(record["live_rows"]) * eps * scale, (residual, scale)
        if record["full"]:
            resolved = max(resolved, _check_loads(record, expected, loads, bodies, term, term_tolerance, live, eps))
    # Non-vacuous: per-row accelerations (each row's own contribution) resolved
    # 100 times above their tolerance, and element reactions above theirs.
    assert resolved_rows > 0
    assert any((reference["contacts"][..., 2] > 0).any() for reference in references)
    assert resolved > 1, resolved


@pytest.mark.parametrize("kind", ["triangles", "polygons", "discs"])
def test_obstacle_pair_recovers_wall_pressure_from_fluid_stencil(tensor, maple, kind):
    from warpSPH.cases import importCase
    from warpSPH.modules.density.gradRhoL import computeGradRhoL
    from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPHCore import SupportScheme, buildVerletList

    case = importCase("obstaclePair")
    gradient = tensor([1., 2.])
    records = []

    def observe(result, inputs):
        if records:
            return
        state = result[2]
        config, scheme = inputs["config"], inputs["schemeConfig"]
        assert not scheme.surfaceDetectionConfig.active
        assert inputs["renormalizationState_"] is None
        # Freeze the registered lattice and body poses. Remove the sampled
        # references for this operator check and prescribe a known pressure
        # field on the remaining fluid. The registered step stays read-only.
        frozen = _fluid_snapshot(state)
        frozen.pressures = frozen.positions @ gradient + 0.125
        adjacency = buildVerletList(frozen, config.domain, supportMode=SupportScheme.SuperSymmetric)
        inferred = computeGradRhoL(frozen, config, scheme, adjacency, L=None, field=frozen.pressures)
        boundary = buildBoundaryAdjacency(frozen, config.domain, verletScale=config.verletScale)
        acceleration = pressureWallAcceleration(boundary, frozen, config, scheme, inferred)
        record = _capture(boundary, frozen, config, scheme, gradient.expand_as(inferred), acceleration, full=False)
        selected = record["selected"]
        pressure = frozen.pressures[selected].double()
        h = frozen.supports[selected].double()
        # The prescribed affine field is local to the obstacles. A linear
        # field across the periodic seam is discontinuous, so only use rows
        # whose support reaches a body and lies inside the fundamental box.
        contact = (record["contacts"][..., 2] > 0).any(dim=1)
        query = frozen.positions[selected][contact]
        assert ((query - h[contact, None] > config.domain.min)
                & (query + h[contact, None] < config.domain.max)).all()
        assert (pressure[contact] > 0).any() and (pressure[contact] < 0).any()
        error = (inferred[selected][contact].double() - gradient.double()).norm(dim=1)
        tolerance = 64 * torch.finfo(gradient.dtype).eps * (
            pressure[contact].abs() / h[contact] + gradient.double().norm())
        assert (error <= tolerance).all(), (error.max(), tolerance.max())
        print(f"{kind} max wall-stencil gradient error {float(error.max()):.3e}")
        records.append(record)

    run_observed_delta(case, tensor, observe, probes=_obstacle_probes(kind), steps=1,
                       params=_case_params(case, case.name, kind))
    record, = records
    expected, = _run_maple(maple, records)
    _, _, _, resolved, _ = _check_record(record, expected, torch.finfo(gradient.dtype).eps)
    assert resolved > 0


def _run_rhs(case, tensor, *, probes, steps, params, graph=False, observe_stage=None):
    stages = []

    def observe(result, inputs):
        update, loads = result[0], result[-1]
        viscosity = result[6] if result[3] is not None else None
        stages.append(dict(update={name: value.clone() for name, value in vars(update).items()
                                   if isinstance(value, torch.Tensor)},
                           loads=loads.clone(), rate=None if result[4] is None else result[4].clone(),
                           pressure=None if result[5] is None else result[5].clone(),
                           viscosity=None if viscosity is None else viscosity.clone(),
                           replayed=inputs.get("replayed", False)))
        if observe_stage is not None:
            observe_stage(result, inputs)

    result = run_observed_delta(case, tensor, observe, probes=probes,
                                steps=steps, params=params, graph=graph)
    return stages, result


def _bitwise(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_renormalized_element_pressure_requires_surface_matrices_at_setup(tensor):
    from warpSPH.cases import importCase

    case = importCase("obstaclePair")

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        ctx.schemeConfig.pressureForceRenormalized = True
        assert not ctx.schemeConfig.surfaceDetectionConfig.active

    with pytest.raises(NotImplementedError, match="Renormalized element pressure requires active surface detection"):
        run_observed_delta(replace(case, initialConditions=initial_conditions), tensor,
                           lambda *_: pytest.fail("Unsupported element pressure reached the RHS"),
                           probes=_obstacle_probes("polygons"), steps=1,
                           params=_case_params(case, case.name, "polygons"))


def test_renormalized_element_pressure_returns_acceleration_only(tensor, maple):
    from warpSPH.cases import importCase
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import NormalSource

    case = importCase("openFlow")
    records = []

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        ctx.schemeConfig.pressureForceRenormalized = True
        surface = ctx.schemeConfig.surfaceDetectionConfig
        assert surface.active
        surface.normalSource = NormalSource.LambdaGrad

    def observe(result, inputs):
        _, _, state, boundary, _, acceleration, *_, loads = result
        renormalization = inputs["pressureRenormalizationState"]
        assert renormalization is not None
        assert PRESSURE not in loads.elements
        element_rows = [row for row, body in enumerate(state.rigidBodies) if body.discretization is not None]
        assert not loads.measured[element_rows, PRESSURE].any()
        records.append(_capture(boundary, state, inputs["config"], inputs["schemeConfig"],
                                inputs["pressureGradients"], acceleration, full=False,
                                matrices=renormalization.renormalizationMatrices))

    run_observed_delta(replace(case, initialConditions=initial_conditions), tensor, observe,
                       probes=lambda ctx, state: _probe_bodies(ctx, state, case.name, "polygons"),
                       steps=1, params={})
    assert len(records) == 2
    expected = _run_maple(maple, records)
    separations = []
    for record, reference in zip(records, expected, strict=True):
        assert (record["nonfluid"] == 0).all()
        assert set(record["live_rows"].tolist()) <= set(record["selected"].tolist())
        eps = torch.finfo(record["acceleration"].dtype).eps
        _, _, _, resolved, separation = _check_record(record, reference, eps)
        assert resolved > 0
        separations.append(separation)
    # Require a live row that distinguishes the two predictions at their error bounds.
    assert max(separations) > 0, separations


def _obstacle_probes(kind):
    def probes(ctx, state):
        from warpSPH.cases.common.weaklyCompressible import shapeArgs
        from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry

        return [_obstacle_body(state, row, row_kind, *shapeArgs(shape, half_size), centre)
                for row, (row_kind, (shape, half_size, centre)) in enumerate(zip(
                    ("discs", kind), obstacleGeometry(ctx), strict=True))]
    return probes


def test_element_pressure_leaves_sampled_results_bitwise_unchanged(tensor):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params
    baseline, base_result = _run_rhs(case, tensor, probes=None, steps=2, params=params)
    probed, probe_result = _run_rhs(case, tensor, probes=_obstacle_probes("polygons"),
                                    steps=2, params=params)
    assert len(baseline) == len(probed) == 4
    sampled = baseline[0]["loads"].bodies.shape[0]
    # The fluid starts at rest: the wall pressure is resolved after the first stage.
    assert any(stage["pressure"].abs().max() > 0 for stage in probed)
    for expected, observed in zip(baseline, probed):
        assert expected["pressure"] is None and observed["loads"].elements[PRESSURE]
        for name, value in expected["update"].items():
            other = observed["update"][name]
            if name.startswith("dBody"):
                other = other[:sampled]
            assert _bitwise(value, other), name
        assert _bitwise(expected["loads"].bodies, observed["loads"].bodies[:sampled])
        assert _bitwise(expected["loads"].measured, observed["loads"].measured[:sampled])
        assert expected["loads"].walls.keys() == observed["loads"].walls.keys()
        for channel, forces in expected["loads"].walls.items():
            assert _bitwise(forces, observed["loads"].walls[channel])
    for field in ("positions", "velocities", "densities"):
        assert _bitwise(getattr(base_result.state.state, field), getattr(probe_result.state.state, field)), field


def test_driven_square_replay_matches_eager_element_loads(tensor):
    from warpSPH.rigidBody.loads import BodyLoadChannel
    from warpSPH.cases import importCase

    like = tensor(0)
    if not like.is_cuda:
        pytest.skip("CUDA replay")
    case = importCase("drivenSquare")

    def probes(ctx, state):
        from warpSPH.cases.common.weaklyCompressible import shapeArgs

        size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"), ctx.param("obstacleAspect"))
        return [_obstacle_body(state, 0, "polygons", size, ctx.param("obstacleOffset"))]

    scales, viscosity_scales = [], []

    def observe(result, inputs):
        _, _, state, boundary, *_ = result
        config, gradients = inputs["config"], inputs["pressureGradients"]
        viscosity = result[6].double()
        fluid_forces = state.masses[:, None].double() * viscosity
        viscosity_scales.append((fluid_forces.norm(dim=1).sum(),
                                 viscosity.abs().amax(1).count_nonzero()))
        sections = {}
        for kind in boundary.lists:
            values = state.positions.new_zeros((len(boundary.groups[kind]), 3))
            boundary.evaluate({kind: record_load_scales}, state.positions, state.supports, config.domain, inputs=(
                wp.from_torch(state.kinds), wp.from_torch(state.masses), wp.from_torch(state.densities),
                wp.from_torch(state.pressures), wp.from_torch(gradients.contiguous(), dtype=vec2),
                int(config.kernel.value)), outputs=(wp.from_torch(values),))
            sections[kind] = values.cpu().double()
        scales.append(sections)

    eager, eager_result = _run_rhs(case, tensor, probes=probes, steps=8, params={}, observe_stage=observe)
    graph, graph_result = _run_rhs(case, tensor, probes=probes, steps=8, params={}, graph=True)
    step_graph = graph_result.ctx.scratch["stepGraph"]
    assert step_graph.disabled is None, step_graph.disabled
    assert len(eager) == len(graph) == len(scales) == 16
    eps = torch.finfo(like.dtype).eps
    for field in ("bodyPoses", "positions", "velocities", "densities"):
        assert _bitwise(getattr(eager_result.state.state, field), getattr(graph_result.state.state, field)), field
    assert _bitwise(eager_result.state.elementWallImpulse, graph_result.state.elementWallImpulse)
    replayed_pressure = replayed_viscosity = False
    for expected, replayed, scale, (viscosity_scale, viscosity_rows) in zip(
            eager, graph, scales, viscosity_scales, strict=True):
        for name, value in expected["update"].items():
            assert _bitwise(value, replayed["update"][name]), name
        assert _bitwise(expected["rate"], replayed["rate"]) and _bitwise(expected["pressure"], replayed["pressure"])
        assert _bitwise(expected["viscosity"], replayed["viscosity"])
        a, b = expected["loads"], replayed["loads"]
        assert _bitwise(a.measured, b.measured)
        for channel in a.walls:
            assert _bitwise(a.walls[channel], b.walls[channel])
        # Row 0 is the sampled square, row 1 the element probe.
        assert _bitwise(a.bodies[:1], b.bodies[:1])
        # Element loads are atomic sums: equal within their summation order.
        from_replay = replayed["replayed"]
        body_tolerance = torch.zeros(3, dtype=torch.float64)
        for kind, values in a.elements[PRESSURE].items():
            other = b.elements[PRESSURE][kind]
            force, torque, count = scale[kind].unbind(1)
            tolerance = 2 * count * eps
            error = (values - other).double().abs().cpu()
            assert (error[:, :2].amax(1) <= tolerance * force).all()
            assert (error[:, 2] <= tolerance * torque).all()
            replayed_pressure |= from_replay and bool(
                (other[:, :2].abs().amax(1).double().cpu() > tolerance * force).any())
            physical_scale = torch.stack((force, force, torque), dim=1)
            body_tolerance += ((tolerance + 2 * len(values) * eps)[:, None] * physical_scale).sum(0)
        assert ((a.bodies[1:, PRESSURE] - b.bodies[1:, PRESSURE]).double().abs().cpu()
                <= body_tolerance).all()
        viscous = BodyLoadChannel.viscous
        viscosity_tolerance = 4 * eps * viscosity_rows * viscosity_scale
        viscosity_force = b.elements[viscous]["polygons"]
        assert ((a.elements[viscous]["polygons"] - viscosity_force).abs() <= viscosity_tolerance).all()
        assert ((a.bodies[1:, viscous, :2] - b.bodies[1:, viscous, :2]).abs()
                <= viscosity_tolerance).all()
        replayed_viscosity |= from_replay and bool(viscosity_force.abs().max() > viscosity_tolerance)
    assert replayed_pressure and replayed_viscosity
