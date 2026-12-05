"""Check the read-only artificial mirror and its reaction on obstaclePair."""

import pytest
import torch

from warpSPHCore.kernels.host_properties import sphKernel_xi

from test_continuity_wall import _case_params, _probe_bodies
from test_pressure_wall import _bitwise, _geometry, _near_rows, _run_rhs
from test_registered_geometry import _obstacle_body, maple, run_observed_delta  # noqa: F401
from test_wall_laplacian import _laplacian_tolerance, _maple_reference


pytestmark = pytest.mark.registered_case


def test_physical_viscosity_with_element_bodies_fails_at_setup(tensor):
    from warpSPH.cases import importCase

    case = importCase("obstaclePair")
    params = dict(_case_params(case, case.name, "discs"), inviscid=False, nu=0.01)
    with pytest.raises(NotImplementedError, match="Physical viscosity has no element wall evaluator"):
        run_observed_delta(case, tensor, lambda *_: pytest.fail("The case reached the RHS"),
                           probes=lambda ctx, state: _probe_bodies(ctx, state, case.name, "discs"),
                           steps=1, params=params)


@pytest.mark.parametrize("kind", ["discs", "polygons", "triangles"])
def test_obstacle_pair_mirror_viscosity_matches_maple(tensor, maple, kind):
    from warpSPH.cases import importCase
    from warpSPH.rigidBody.loads import BodyLoadChannel

    case = importCase("obstaclePair")
    params = _case_params(case, case.name, kind)
    sampled, probed = [], []
    capture = {}

    def store_stage(result, inputs, records):
        update, _, state, *_ = result
        records.append((update.dvdt.clone(), state.velocities.clone()))

    sampled_run = run_observed_delta(case, tensor, lambda r, i: store_stage(r, i, sampled),
                                     probes=None, steps=2, params=params)

    def observe(result, inputs):
        store_stage(result, inputs, probed)
        if len(probed) != 4:
            return
        _, _, state, boundary, _, _, acceleration, loads = result
        config, scheme = inputs["config"], inputs["schemeConfig"]
        dp = scheme.diffusionParams
        assert dp.inviscid and dp.inviscidAlpha == 0.01
        body_rows = [i for i, body in enumerate(state.rigidBodies) if body.discretization is not None]
        assert not state.bodyVelocities[body_rows].any(), "The registered obstacles are stationary"
        elements, radii, owners, offsets = _geometry(boundary)
        extent = (config.domain.max - config.domain.min).tolist()
        periodic = config.domain.periodic.tolist()
        rows = _near_rows(state, elements, radii, extent, periodic)
        nonzero = acceleration.abs().amax(1).nonzero().flatten().cpu()
        assert torch.isin(nonzero, rows).all(), "Only fluid rows in reach of the wall receive viscosity"
        channel = BodyLoadChannel.viscous
        assert loads.measured[body_rows, channel].all()
        reactions = torch.cat([loads.elements[channel][shape].cpu().double() for shape in offsets])
        assert reactions.shape == (len(elements), 2), "The element reaction measures force"
        capture.update(kernel=config.kernel.name, queries=state.positions[rows].tolist(),
                       supports=state.supports[rows].tolist(), elements=elements,
                       radii=radii, extent=extent, periodic=periodic,
                       terms=torch.empty((len(rows), len(elements), 2)),
                       masses=state.masses[rows].cpu().double(),
                       densities=state.densities[rows].cpu().double(),
                       velocities=state.velocities[rows].cpu().double(),
                       acceleration=acceleration[rows].cpu().double(),
                       reactions=reactions, owners=torch.tensor(owners), body_rows=body_rows,
                       bodies=loads.bodies[:, channel, :2].cpu().double(),
                       alpha=dp.inviscidAlpha, rho0=scheme.fluid.restDensity,
                       sound=scheme.fluid.fixedSoundSpeed, xi=float(sphKernel_xi(config.kernel.value, 2)))

    probed_run = run_observed_delta(case, tensor, observe,
                                    probes=lambda ctx, state: _probe_bodies(ctx, state, case.name, kind),
                                    steps=2, params=params)
    assert sampled_run.ctx.spec.nx == probed_run.ctx.spec.nx == 128
    for baseline, trial in zip(sampled, probed, strict=True):
        assert all(_bitwise(a, b) for a, b in zip(baseline, trial, strict=True))
    for name in ("positions", "velocities", "densities"):
        assert _bitwise(getattr(sampled_run.state.state, name), getattr(probed_run.state.state, name))

    (terms, _), = _maple_reference(maple, capture, [capture["kernel"]])
    laplacian, active = terms.unbind(2)
    h = torch.tensor(capture["supports"], dtype=torch.float64)
    # Mirror of the relative velocity at the query, on the Maple L_0 for
    # each individual element. The walls of this case are stationary.
    nu = capture["alpha"] * capture["sound"] * h / (8 * capture["xi"])
    factor = -2 * capture["rho0"] * nu / capture["densities"]
    relative = capture["velocities"]
    term = laplacian[..., None] * (factor[:, None] * relative)[:, None, :]
    eps = torch.finfo(tensor(0).dtype).eps
    lap_error = _laplacian_tolerance(capture["kernel"], capture, eps)
    term_scale = term.norm(dim=-1)
    term_error = ((factor.abs() * relative.norm(dim=-1))[:, None] * lap_error
                  + 16 * eps * term_scale) * active
    error = (capture["acceleration"] - term.sum(1)).abs().amax(1)
    assert (error <= term_error.sum(1)).all()

    mass = capture["masses"]
    force_by_pair = -mass[:, None, None] * term
    force_by_element = force_by_pair.sum(0)
    force_scale = force_by_pair.norm(dim=-1).sum(0)
    force_error = (mass[:, None] * term_error).sum(0) + 4 * eps * active.sum(0) * force_scale
    assert ((capture["reactions"] - force_by_element).abs().amax(1) <= force_error).all()
    for body in capture["body_rows"]:
        mine = capture["owners"] == body
        body_force = force_by_element[mine].sum(0)
        tolerance = force_error[mine].sum() + 2 * eps * mine.sum() * force_scale[mine].sum()
        assert body_force.norm() > 16 * tolerance, (body_force, tolerance)
        assert (capture["bodies"][body] - body_force).abs().max() <= tolerance

    # Global physical action-reaction on the observed stage, including any
    # cancellation between bodies or between the faces of a body.
    live_force = (mass[:, None] * capture["acceleration"]).sum(0)
    wall_force = capture["bodies"][capture["body_rows"]].sum(0)
    residual = (live_force + wall_force).abs().max()
    assert residual <= 8 * eps * active.sum() * force_scale.sum()


def test_driven_circle_mirror_viscosity_replays(tensor):
    from warpSPH.cases import importCase
    from warpSPH.rigidBody.loads import BodyLoadChannel

    like = tensor(0)
    if not like.is_cuda:
        pytest.skip("CUDA replay")
    # obstaclePair's mean-flow forcing is eager in the existing graph route.
    # The driven body case also authorises the circle shape and is graphable.
    case = importCase("drivenSquare")
    params = dict(obstacleShape="circle")

    def probes(ctx, state):
        return [_obstacle_body(state, 0, "discs", ctx.param("obstacleSize"),
                               ctx.param("obstacleOffset"))]

    scales = []

    def observe(result, inputs):
        state = result[2]
        force = state.masses[:, None].double() * result[6].double()
        scales.append((force.norm(dim=1).sum(), force.abs().amax(1).count_nonzero()))

    eager, _ = _run_rhs(case, tensor, probes=probes, steps=8, params=params, observe_stage=observe)
    replayed, run = _run_rhs(case, tensor, probes=probes, steps=8, params=params, graph=True)
    graph = run.ctx.scratch["stepGraph"]
    assert graph.disabled is None, graph.disabled
    assert graph.replays > graph.fallbacks
    assert len(eager) == len(replayed) == len(scales) == 16
    eps = torch.finfo(like.dtype).eps
    channel = BodyLoadChannel.viscous
    for a, b, (scale, count) in zip(eager, replayed, scales, strict=True):
        assert _bitwise(a["viscosity"], b["viscosity"])
        assert _bitwise(a["loads"].measured, b["loads"].measured)
        bound = 4 * eps * count * scale
        for geometry, forces in a["loads"].elements[channel].items():
            other = b["loads"].elements[channel][geometry]
            assert ((forces - other).abs() <= bound).all()
        assert ((a["loads"].bodies[:, channel, :2] - b["loads"].bodies[:, channel, :2]).abs()
                <= bound).all()
    assert any(stage["loads"].elements[channel]["discs"].abs().max() > 0 for stage in eager)
