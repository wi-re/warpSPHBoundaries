"""Qualify the delta+-SPH element pressure wall on registered cases against Maple.

Element bodies (triangle area meshes, directed edges with the solid on the
left, or discs) are added to the cases' rosters beside their sampled walls.
In region 14 of every Runge-Kutta stage the step evaluates, for each fluid
row, the element-wall pressure acceleration with the per-body contact
pressure `P^c = P_i + grad P_i . (x^c - x_i)` and adds each element's
reaction to the element load section of the stage loads. Besides the
default Antuono form, cases run the `symmetric` form (rest density as wall
density) and the renormalized force, whose reaction torque adds the
non-central part from C - λI; the renormalized cases switch on the case's
surface detection (`freeSurface`), which supplies L_i. Both are read-only:
the acceleration is returned beside the update and only the element bodies'
loads change.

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
from importlib import import_module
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
from test_affine_trace import trace_tolerance
from test_registered_geometry import (_attach_probes, _maple_literal, _obstacle_body, _query_rows,
                                      _run_probe, maple)  # noqa: F401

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
        active = int(0)
        for neighbor in range(candidate, int(contact.end)):
            if fb.element_interaction(rows, particle, neighbor).active:
                active = int(1)
        if active != 0:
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


def _capture(boundary, state, config, schemeConfig, gradients, acceleration, renormalization, *, full):
    domain, kernel = config.domain, config.kernel
    elements, radii, owners, offsets = _geometry(boundary)
    extent = (domain.max - domain.min).tolist()
    periodic = domain.periodic.tolist()
    fluid = state.kinds.cpu() == 0
    if full:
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
    matrices = [] if renormalization is None else renormalization.renormalizationMatrices[rows].tolist()
    return dict(
        kernel=kernel.name, form=schemeConfig.pressureForceTerm.name, full=full, selected=selected,
        restDensity=float(schemeConfig.fluid.restDensity),
        queries=state.positions[rows].tolist(), supports=state.supports[rows].tolist(),
        elements=elements, radii=radii, owners=owners, offsets=offsets,
        centres=state.bodyPoses[:, :2].tolist(), extent=extent, periodic=periodic,
        densities=state.densities[rows].tolist(), masses=state.masses[rows].tolist(),
        pressures=state.pressures[rows].tolist(), gradients=gradients[rows].tolist(),
        surface=(surface[rows].tolist() if surface is not None else [0] * len(selected)),
        matrices=matrices,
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


def _pair_pressure(form, pressure, contact, surface, density, rest):
    if form == "symmetric":
        return (contact / rest ** 2 + pressure / density ** 2) * rest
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

    # The step's contribution is G, times the renormalization matrix L_i of a
    # renormalized force, contracted with its own pair pressure.
    owners = torch.tensor(record["owners"])
    live = expected["terms"][..., 2] > 0
    matrices = _matrices(record)
    G = torch.einsum("rab,rkb->rka", matrices, expected["terms"][..., :2])
    gradient_tolerance = gradient_tolerance * torch.linalg.matrix_norm(matrices)[:, None]
    offset = expected["contacts"][:, owners, :2]
    pressure = torch.tensor(record["pressures"], dtype=torch.float64)[:, None]
    gradient = torch.tensor(record["gradients"], dtype=torch.float64)[:, None, :]
    surface = torch.tensor(record["surface"])[:, None]
    contact = pressure + (gradient * offset).sum(-1)
    density = torch.tensor(record["densities"], dtype=torch.float64)
    rest = record["restDensity"]
    pair = _pair_pressure(record["form"], pressure, contact, surface, density[:, None], rest) * live
    # |p| bound and the pair pressure's sensitivity to the contact pressure.
    if record["form"] == "symmetric":
        magnitude = (contact.abs() / rest + pressure.abs() * rest / density[:, None] ** 2) * live
        sensitivity = 1 / rest
    else:
        magnitude = (pressure.abs() + contact.abs()) * live
        sensitivity = 1
    G_norm = G.norm(dim=-1)
    term_tolerance = (magnitude * gradient_tolerance
                      + sensitivity * gradient.norm(dim=-1) * contact_tolerance * G_norm
                      + 8 * eps * (magnitude + sensitivity * gradient.norm(dim=-1) * offset.norm(dim=-1)) * G_norm
                      ) * live
    term = pair[..., None] * G
    acceleration_tolerance = (term_tolerance.sum(1) + 8 * eps * term.norm(dim=-1).sum(1)) / density
    resolved = int((expected["acceleration"].abs().amax(dim=1) > 100 * acceleration_tolerance).sum())
    error = (record["acceleration"].double() - expected["acceleration"]).abs().amax(dim=1)
    worst = int((error / acceleration_tolerance.clamp_min(1e-300)).argmax())
    assert (error <= acceleration_tolerance).all(), (
        worst, record["queries"][worst], record["acceleration"][worst].tolist(),
        expected["acceleration"][worst].tolist(), acceleration_tolerance[worst].item())
    return term, term_tolerance, live, resolved, pair


def _matrices(record):
    """The rows' renormalization matrices, the identity without renormalization."""
    rows = len(record["queries"])
    if not record["matrices"]:
        return torch.eye(2, dtype=torch.float64).expand(rows, 2, 2)
    matrices = torch.tensor(record["matrices"], dtype=torch.float64)
    # The torque drops the occupancy term because L_i is symmetric.
    asymmetry = (matrices[:, 0, 1] - matrices[:, 1, 0]).abs()
    eps = torch.finfo(record["acceleration"].dtype).eps
    assert (asymmetry <= 8 * eps * torch.linalg.matrix_norm(matrices)).all(), asymmetry.max()
    return matrices


def _check_loads(record, expected, loads, bodies, term, term_tolerance, live, pair, eps):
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
    if record["matrices"]:
        # The non-central torque: |p| ||L|| times the C - λI tolerance and its
        # rounding, and the occupancy term λ (L_yx - L_xy) Maple keeps for a
        # triangle (λ <= 1).
        matrices = _matrices(record)
        norm = torch.linalg.matrix_norm(matrices)[:, None]
        trace = trace_tolerance(record["kernel"], record, eps)
        skew = (matrices[:, 0, 1] - matrices[:, 1, 0]).abs()[:, None]
        torque_tolerance = torque_tolerance + (volume * pair.abs() * live * (norm * (trace + 8 * eps) + skew)).sum(0)
    error = (loads - expected["loads"][:, :3]).abs()
    assert (error[:, :2].amax(1) <= force_tolerance).all(), (error, force_tolerance)
    assert (error[:, 2] <= torque_tolerance).all(), (error, torque_tolerance)
    # The renormalized reaction's non-central torque against the torque
    # tolerance: above 1, a reaction that left it out would fail.
    noncentral = float((expected["loads"][:, 3].abs() / torque_tolerance.clamp_min(1e-300)).max())
    if record["matrices"]:
        print(f"non-central torque resolution: max {noncentral:.3e}")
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
    return resolved, noncentral


def _observe(case, case_name, kind, tensor, monkeypatch, steps, form=None):
    params = dict(_case_params(case, case_name, kind))
    if form is not None:
        registered = case.initialConditions

        def initial_conditions(ctx, system):
            from warpSPH.enumTypes import PressureForceScheme

            registered(ctx, system)
            if form == "renormalized":
                ctx.schemeConfig.pressureForceRenormalized = True
            else:
                ctx.schemeConfig.pressureForceTerm = PressureForceScheme[form]
        case = replace(case, initialConditions=initial_conditions)
        if form == "renormalized":
            # The renormalization matrices come from the case's surface detection.
            params["freeSurface"] = True
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta.pressureWallAcceleration
    original_rhs = delta._deltaSPH_rhs
    records, returned = [], []

    def observe(boundary, state, config, schemeConfig, pressureGradients, stageLoads=None,
                renormalizationState=None):
        acceleration = original(boundary, state, config, schemeConfig, pressureGradients, stageLoads,
                                renormalizationState=renormalizationState)
        assert (renormalizationState is not None) == (form == "renormalized")
        # The fluid starts at rest: the last stage carries resolved pressures.
        records.append(_capture(boundary, state, config, schemeConfig, pressureGradients,
                                acceleration, renormalizationState, full=len(records) == 2 * steps - 1))
        records[-1]["result"] = acceleration
        return acceleration

    def rhs(system, dt, config, schemeConfig, *args, **kwargs):
        result = original_rhs(system, dt, config, schemeConfig, *args, **kwargs)
        update, adjacency, state, boundary, rate, pressure, loads = result
        assert pressure is records[-1]["result"]
        records[-1].update(
            bodies=loads.bodies.detach().cpu().double(), measured=loads.measured.detach().cpu(),
            element_loads={key: value.detach().cpu().double() for key, value in loads.elements[PRESSURE].items()},
            element_bodies=[row for row, body in enumerate(state.rigidBodies) if body.discretization is not None])
        returned.append(update)
        return result

    monkeypatch.setattr(delta, "pressureWallAcceleration", observe)
    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    _run_probe(case, tensor, monkeypatch, lambda ctx, state: _probe_bodies(ctx, state, case_name, kind),
               steps=steps, params=params)
    assert len(records) == len(returned) == 2 * steps
    return records


@pytest.mark.parametrize(("case_name", "steps", "kind", "form"), [
    ("openFlow", 1, "triangles", None), ("openFlow", 1, "polygons", None),
    ("movingObstacle", 2, "triangles", None), ("movingObstacle", 2, "polygons", None),
    ("movingObstacle", 2, "discs", None),
    ("drivenSquare", 2, "polygons", None),
    ("obstaclePair", 2, "triangles", None), ("obstaclePair", 2, "polygons", None),
    ("obstaclePair", 2, "discs", None),
    # The symmetric pair with the rest density as the wall density.
    ("movingObstacle", 2, "triangles", "symmetric"), ("obstaclePair", 2, "discs", "symmetric"),
    # The renormalized force, with the case's surface detection supplying L_i.
    ("movingObstacle", 2, "triangles", "renormalized"), ("movingObstacle", 2, "polygons", "renormalized"),
    ("obstaclePair", 2, "discs", "renormalized"),
])
def test_pressure_wall_matches_maple_on_registered_bodies(tensor, maple, monkeypatch, case_name, steps, kind,
                                                          form):
    from warpSPH.cases import importCase

    case = importCase(case_name)
    records = _observe(case, case_name, kind, tensor, monkeypatch, steps, form)
    assert all(record["form"] == ("symmetric" if form == "symmetric" else "Antuono") for record in records)
    assert all(bool(record["matrices"]) == (form == "renormalized") for record in records)
    eps = torch.finfo(records[0]["acceleration"].dtype).eps
    references = _run_maple(maple, records)

    resolved_rows, resolved, noncentral = 0, 0.0, 0.0
    for record, expected in zip(records, references):
        assert (record["nonfluid"] == 0).all(), "Only fluid rows take the element pressure"
        assert record["measured"][record["element_bodies"], PRESSURE].all()
        term, term_tolerance, live, rows, pair = _check_record(record, expected, eps)
        resolved_rows += rows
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
            element, central = _check_loads(record, expected, loads, bodies, term, term_tolerance, live, pair, eps)
            resolved, noncentral = max(resolved, element), max(noncentral, central)
    # Non-vacuous: per-row accelerations (each row's own contribution) resolved
    # 100 times above their tolerance, and element reactions above theirs.
    assert resolved_rows > 0
    assert any((reference["contacts"][..., 2] > 0).any() for reference in references)
    assert resolved > 1, resolved
    if form == "renormalized" and eps < 1e-10 and kind != "discs":
        # The non-central torque is resolved for the straight-sided bodies in
        # FP64. In FP32 it lies below the torque's rounding tolerance at these
        # pressures, and a disc's C - λI is nearly isotropic where L_i departs
        # from the identity; both are reported, and the disc's C - λI is
        # qualified on its own in test_affine_trace.py.
        assert noncentral > 1, noncentral


def _run_rhs(case, tensor, monkeypatch, *, probes, steps, params, graph=False, configure=None):
    """Observe every delta-SPH stage of a registered run, with optional element probes."""
    from warpSPH.runner import run

    like = tensor(0)
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    rhs = delta._deltaSPH_rhs
    stages = []

    def snapshot(result):
        update, loads = result[0], result[-1]
        return dict(update={name: value.clone() for name, value in vars(update).items()
                            if isinstance(value, torch.Tensor)},
                    loads=loads.clone(), rate=None if result[4] is None else result[4].clone(),
                    pressure=None if result[5] is None else result[5].clone())

    def observe_rhs(*args, **kwargs):
        result = rhs(*args, **kwargs)
        stages.append(snapshot(result))
        return result

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        if configure is not None:
            configure(ctx.schemeConfig)
        if probes is not None:
            system.state, _ = _attach_probes(system.state, probes(ctx, system.state))

    with monkeypatch.context() as patch:
        if graph:
            from warpSPH.utils.cudaGraph import GraphedIntegratorStep
            finish = GraphedIntegratorStep.finish

            def observe_finish(self, handle):
                result = finish(self, handle)
                for stage in result.stages:
                    stages.append(snapshot((stage.update, *stage.aux)))
                return result
            patch.setattr(GraphedIntegratorStep, "finish", observe_finish)
        else:
            patch.setattr(delta, "_deltaSPH_rhs", observe_rhs)
        result = run(replace(case, initialConditions=initial_conditions), device=str(like.device),
                     precision=str(like.dtype).rsplit(".", 1)[-1], nSteps=steps, cudaGraph=graph,
                     plot=False, video=False, store=False, show=False, progress=False, quiet=True,
                     params=params)
    assert not result.diverged
    return stages, result


def _bitwise(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _obstacle_probes(kind):
    def probes(ctx, state):
        from warpSPH.cases.common.weaklyCompressible import shapeArgs
        from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry

        return [_obstacle_body(state, row, row_kind, *shapeArgs(shape, half_size), centre)
                for row, (row_kind, (shape, half_size, centre)) in enumerate(zip(
                    ("discs", kind), obstacleGeometry(ctx), strict=True))]
    return probes


def test_element_pressure_leaves_sampled_results_bitwise_unchanged(tensor, monkeypatch):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params
    baseline, base_result = _run_rhs(case, tensor, monkeypatch, probes=None, steps=2, params=params)
    probed, probe_result = _run_rhs(case, tensor, monkeypatch, probes=_obstacle_probes("polygons"),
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


def test_driven_square_replay_matches_eager_element_loads(tensor, monkeypatch):
    from warpSPH.cases import importCase

    like = tensor(0)
    if not like.is_cuda:
        pytest.skip("CUDA replay")
    case = importCase("drivenSquare")

    def probes(ctx, state):
        from warpSPH.cases.common.weaklyCompressible import shapeArgs

        size, = shapeArgs(ctx.param("obstacleShape"), ctx.param("obstacleSize"), ctx.param("obstacleAspect"))
        return [_obstacle_body(state, 0, "polygons", size, ctx.param("obstacleOffset"))]

    scales = []
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta.pressureWallAcceleration

    def observe(boundary, state, config, schemeConfig, pressureGradients, stageLoads=None,
                renormalizationState=None):
        acceleration = original(boundary, state, config, schemeConfig, pressureGradients, stageLoads,
                                renormalizationState=renormalizationState)
        domain, kernel = config.domain, config.kernel
        sections = {}
        for kind in boundary.lists:
            values = state.positions.new_zeros((len(boundary.groups[kind]), 3))
            boundary.evaluate({kind: record_load_scales}, state.positions, state.supports, domain, inputs=(
                wp.from_torch(state.kinds), wp.from_torch(state.masses), wp.from_torch(state.densities),
                wp.from_torch(state.pressures), wp.from_torch(pressureGradients.contiguous(), dtype=vec2),
                int(kernel.value)), outputs=(wp.from_torch(values),))
            sections[kind] = values.cpu().double()
        scales.append(sections)
        return acceleration

    with monkeypatch.context() as patch:
        patch.setattr(delta, "pressureWallAcceleration", observe)
        eager, eager_result = _run_rhs(case, tensor, monkeypatch, probes=probes, steps=8, params={})
    graph, graph_result = _run_rhs(case, tensor, monkeypatch, probes=probes, steps=8, params={}, graph=True)
    assert graph_result.ctx.scratch["stepGraph"].replays > 0
    assert len(eager) == len(graph) == len(scales) == 16
    eps = torch.finfo(like.dtype).eps
    for field in ("bodyPoses", "positions", "velocities", "densities"):
        assert _bitwise(getattr(eager_result.state.state, field), getattr(graph_result.state.state, field)), field
    for expected, replayed, scale in zip(eager, graph, scales):
        for name, value in expected["update"].items():
            assert _bitwise(value, replayed["update"][name]), name
        assert _bitwise(expected["rate"], replayed["rate"]) and _bitwise(expected["pressure"], replayed["pressure"])
        a, b = expected["loads"], replayed["loads"]
        assert _bitwise(a.measured, b.measured)
        for channel in a.walls:
            assert _bitwise(a.walls[channel], b.walls[channel])
        # Row 0 is the sampled square, row 1 the element probe.
        assert _bitwise(a.bodies[:1], b.bodies[:1])
        # Element loads are atomic sums: equal within their summation order.
        body_tolerance = 0
        for kind, values in a.elements[PRESSURE].items():
            other = b.elements[PRESSURE][kind]
            force, torque, count = scale[kind].unbind(1)
            tolerance = 2 * count * eps
            error = (values - other).double().abs().cpu()
            assert (error[:, :2].amax(1) <= tolerance * force).all()
            assert (error[:, 2] <= tolerance * torque).all()
            body_tolerance = body_tolerance + (tolerance * force).sum() + 2 * len(values) * eps * force.sum()
        assert ((a.bodies[1:, PRESSURE, :2] - b.bodies[1:, PRESSURE, :2]).double().abs().cpu()
                <= body_tolerance).all()
    assert any(stage["loads"].elements[PRESSURE]["polygons"].abs().max() > 0 for stage in eager)
