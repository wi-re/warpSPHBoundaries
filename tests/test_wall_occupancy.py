"""Qualify public kernel occupancy over the registered obstaclePair solids."""

from pathlib import Path
import subprocess
import sys

import pytest
import torch
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

from test_pressure_wall import _obstacle_probes
from test_registered_geometry import _maple_literal, maple
from test_wall_shift import _run

pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def _occupancies(rows: fb.InteractionRows, kernel: int, result: wp.array3d(dtype=scalar_t)):
    row = wp.tid()
    for candidate in range(fb.interaction_count(rows, row)):
        hit = fb.element_interaction(rows, row, candidate)
        if hit.active:
            result[0, row, int(hit.element)] = fb.kernel_occupancy(rows, row, hit, kernel)
            mass, direction, area, _ = fb.support_integrals(rows, row, hit, kernel)
            result[1, row, int(hit.element)] = mass


def _reference(maple, solids, queries, supports, kernel):
    root = Path(__file__).resolve().parents[1]
    shapes = ",".join(f'["{kind}",{",".join(map(_maple_literal, geometry))}]'
                      for kind, geometry in solids)
    source = rf"""read "maple/moment_reference.mpl":
Digits := 50:
solids := [{shapes}]:
queries := {_maple_literal(queries)}:
supports := {_maple_literal(supports)}:
for i to nops(queries) do
    for j to nops(solids) do
        m := MomentReference:-Moment(solids[j], queries[i], supports[i], "{kernel.name}", "W", [0,0]):
        printf("MASS %d %d %.30e\n",i-1,j-1,evalf(m)):
    end do:
end do:
quit:
"""
    result = subprocess.run([maple, "-q"], input=source, cwd=root, text=True,
                            capture_output=True, check=True, timeout=180)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    expected = torch.full((len(queries), len(solids)), float("nan"), dtype=torch.float64)
    for line in result.stdout.splitlines():
        if line.startswith("MASS "):
            _, row, disc, value = line.split()
            expected[int(row), int(disc)] = float(value)
    assert expected.isfinite().all()
    return expected


@pytest.mark.parametrize(("kind", "kernel"), [("discs", KernelFunctions.Wendland2),
    ("discs", KernelFunctions.Wendland4),
    ("polygons", KernelFunctions.Wendland2), ("polygons", KernelFunctions.Wendland4),
    ("triangles", KernelFunctions.Wendland2), ("triangles", KernelFunctions.Wendland4)])
def test_occupancy_on_registered_solids(tensor, maple, kind, kernel):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    variant = "default" if kind == "discs" else "circleBox"
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes(kind))
    state, config = result.state.state, result.ctx.config
    group = result.state.boundaryAdjacency.groups[kind]
    _, radius, centre = obstacleGeometry(result.ctx)[int(kind != "discs")]
    fluid = state.kinds == 0
    positions, support = state.positions[fluid], state.supports[fluid][0]
    origin = tensor(centre)
    local = positions - origin
    distance = (local.norm(dim=1) if kind == "discs" else local.abs().amax(dim=1)) - radius
    near = positions[(distance > 0) & (distance < support)]
    assert len(near) > 16
    # Resolve exterior fluid, exact contact, both support tangencies and
    # centred overlap. The wider support controls test R < h without changing
    # the registered simulation or its other disc term requests.
    offsets = radius + support * tensor([-1.125, -1., -0.25, 0., 0.5, 31/32, 1.])
    axis = tensor([1., 0.])
    selected = near[::len(near) // 12]
    queries = torch.cat((selected, origin + offsets[:, None] * axis,
                         origin[None, :], (origin + radius * axis)[None, :]))
    supports = support.expand(len(queries)).clone()
    if kind == "discs":
        supports[-2:] = 2 * radius
    elif kind == "polygons":
        # A directed contour supplies an occupied angle within reach of
        # its edges. Include exact contact and the two-edge corner stencil.
        corner = wp.to_torch(group.world_points)[2, 0]
        queries[-2:] = torch.stack((corner, corner - support * tensor([.25, .5])))
        queries[-9:-7] = origin + (radius - support * tensor([[.75], [.625]])) * axis
    bodies = [body for body in state.rigidBodies if body.discretization is not None
              and body.discretization.kind == kind]
    request = (fb.Term.kernel_occupancy,)
    fb.require_terms(bodies, request, kernel, config.domain)
    adjacency = fb.build_adjacency(group, queries, supports, config.domain)
    actual = queries.new_zeros((2, len(queries), len(group)))
    fb.evaluate({kind: adjacency}, queries, supports, config.domain, operation={kind: _occupancies},
                status=adjacency.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual),))
    points = wp.to_torch(group.world_points).tolist()
    if kind == "discs":
        radii = wp.to_torch(group.radii).tolist()
        solids = [("disc", [point[0], r]) for point, r in zip(points, radii, strict=True)]
    elif kind == "polygons":
        solids = [("polygon", [[[edge[0] for edge in points]]])]
        actual = actual.sum(2, keepdim=True)
    else:
        solids = [("triangle", [triangle]) for triangle in points]
    expected = _reference(maple, solids, queries.tolist(), supports.tolist(), kernel)
    actual = actual.cpu().double()
    tolerance = 3e-6 if queries.dtype == torch.float32 else 1e-12
    assert (expected[:len(selected)] > 0.01).any()
    if kind == "discs":
        assert 0.1 < expected[-1, 0] < expected[-2, 0] < 0.95
    elif kind == "polygons":
        assert expected[-2, 0] == .25 and expected[-1, 0] > .25
    else:
        torch.testing.assert_close(expected[-2:].sum(1), expected.new_tensor([1., 0.5]))
    assert (actual >= -tolerance).all() and (actual <= 1 + tolerance).all()
    for integral in actual:
        torch.testing.assert_close(integral, expected, rtol=0, atol=tolerance)


@wp.kernel(enable_backward=False)
def _surface_support(rows: fb.InteractionRows, out: wp.array2d(dtype=scalar_t)):
    from_axis = vec2(scalar_t(1), scalar_t(0))
    i = wp.tid()
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        # The wider supports can also intersect the second obstacle. The
        # Cartesian reference resolves the first body of this group.
        if hit.active and hit.body == rows.body_rows[0]:
            cover = fb.cover_vector(rows, i, hit)
            out[i, 0] += cover[0]
            out[i, 1] += cover[1]
            out[i, 2] += fb.sector_area(rows, i, hit, vec2(scalar_t(0)), scalar_t(0), scalar_t(1))
            out[i, 3] += fb.sector_area(rows, i, hit, -from_axis, scalar_t(.6), scalar_t(.8))
            out[i, 4] += fb.sector_area(rows, i, hit, from_axis, scalar_t(.6), scalar_t(-.8))
            diagonal = wp.sqrt(scalar_t(.5))
            out[i, 5] += fb.sector_area(rows, i, hit, vec2(-diagonal, diagonal), diagonal, diagonal)
            mass, direction, occupied, trace = fb.support_integrals(rows, i, hit, wp.static(KernelFunctions.Wendland4.value))
            out[i, 6] += direction[0]
            out[i, 7] += direction[1]
            out[i, 8] += occupied
            if rows.points.shape[1] == 1:
                out[i, 9] += mass + trace[0, 0]
                out[i, 10] += mass + trace[1, 1]
                out[i, 11] += trace[0, 1]


@pytest.mark.parametrize("kind", ["triangles", "polygons"])
def test_barecasco_coverage_at_box_face(tensor, maple, kind):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes(kind))
    state, config = result.state.state, result.ctx.config
    _, radius, centre = obstacleGeometry(result.ctx)[1]
    h = state.supports[0]
    face = tensor(centre) + tensor([radius, 0])
    queries = face + h * tensor([[.125, 0], [.375, 0], [.75, 0], [.9375, 0]])
    group = result.state.boundaryAdjacency.groups[kind]
    corner = tensor(centre) + radius * tensor([1, 1])
    queries = torch.cat((queries, face[None, :], corner[None, :]))
    supports = h.expand(len(queries)).clone()
    adj = fb.build_adjacency(group, queries, supports, config.domain)
    actual = queries.new_zeros((len(queries), 9))
    fb.evaluate({kind: adj}, queries, supports, config.domain,
                operation={kind: _surface_support}, status=adj.status,
                outputs=(wp.from_torch(actual),))

    # Polar area elements at the query. A ray at angle a to the inward normal
    # enters the face at d/cos(a) and terminates at the circular support h.
    # Integrate in the original coordinates, independently of the edge flux.
    depths = (queries[:-2, 0] - face[0]).tolist()
    source = rf"""
Digits := 50:
dvals := {_maple_literal(depths)}: h := {_maple_literal(float(h))}:
area := unapply(int(r,r=d/cos(a)..h), a,d):
for d in dvals do
    cap := arccos(d/h): half := min(cap, arctan(3/4)):
    disk := 2*int(area(a,d), a=0..cap):
    wedge := 2*int(area(a,d), a=0..half):
    cover := 2*int(cos(a)*area(a,d), a=0..cap):
    printf("FACE %.25e %.25e %.25e %.25e %.25e\n",evalf(cover),0.,evalf(disk),evalf(wedge),evalf(disk-wedge)):
end do:
for span in [Pi/2, Pi/4] do
    scale := h^2 * 2*span/Pi:
    printf("FACE %.25e %.25e %.25e %.25e %.25e\n",evalf(scale),evalf(h^2-scale),
        evalf(scale*Pi/2),evalf(scale*arctan(3/4)),evalf(scale*(Pi/2-arctan(3/4)))):
end do:
quit:
"""
    proc = subprocess.run([maple, "-q"], input=source, text=True, capture_output=True, check=True, timeout=90)
    expected = tensor([[float(x) for x in line.split()[1:]] for line in proc.stdout.splitlines()
                       if line.startswith("FACE ")])
    quadrant = expected[:, 2:3] / 2
    quadrant[-1] = 0  # The top right corner only covers the opposite quadrant.
    expected = torch.cat((expected, quadrant, expected[:, :3]), dim=1)
    assert expected.shape == actual.shape, proc.stdout + proc.stderr
    assert (expected[:, 0] > 0).all() and (expected[:, 3] > 0).all()
    tol = 3e-6 if actual.dtype == torch.float32 else 2e-13
    torch.testing.assert_close(actual / h.square(), expected / h.square(), atol=tol, rtol=tol)


def test_barecasco_coverage_at_disc(tensor, maple):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name).resolve(case).params
    result, _ = _run(case, tensor, steps=1, params=params, probes=_obstacle_probes("discs"))
    config = result.ctx.config
    group = result.state.boundaryAdjacency.groups["discs"]
    centre = wp.to_torch(group.world_points)[0, 0]
    radius = wp.to_torch(group.radii)[0]
    h = result.state.state.supports[0]
    offsets = radius + h * tensor([-.75, -.125, 0, .125, .375, .75, .9375])
    queries = centre + offsets[:, None] * tensor([1, 0])
    queries = torch.cat((queries, centre[None, :], (centre + radius * tensor([1, 0]))[None, :]))
    supports = h.expand(len(queries)).clone()
    supports[-2:] = 2 * radius
    adj = fb.build_adjacency(group, queries, supports, config.domain)
    actual = queries.new_zeros((len(queries), 12))
    fb.evaluate({"discs": adj}, queries, supports, config.domain,
                operation={"discs": _surface_support}, status=adj.status, outputs=(wp.from_torch(actual),))

    # Cartesian slices perpendicular to the inward axis cut the wedge at
    # y=3x/4. Split where it crosses each circle and at the common chord.
    source = rf"""read "maple/moment_reference.mpl":
Digits := 100:
R := {_maple_literal(float(radius))}:
c := {_maple_literal(centre.tolist())}:
positions := {_maple_literal(queries.tolist())}:
supports := {_maple_literal(supports.tolist())}:
primitive := (a,x) -> (x*sqrt(a^2-x^2)+a^2*arcsin(x/a))/2:
for j to nops(positions) do
    q := positions[j]: d := q[1]-c[1]: h := supports[j]:
    m := (profile,alpha) -> MomentReference:-Moment(["disc",c,R],q,h,"Wendland2",profile,alpha):
    cov := alpha -> MomentReference:-Moment(["disc",c,R],q,h,"Wendland4","K1",alpha):
    printf("COV %.25e %.25e %.25e\n",evalf(cov([2,0])),evalf(cov([0,2])),evalf(cov([1,1]))):
    disk := m("unit",[0,0]):
    cover := -Pi*h^3/3*m("coneK1",[1,0]):
    lo := max(0,d-R): hi := min(h,d+R):
    cuts := [lo,hi,4*h/5]:
    if d>0 then cuts := [op(cuts),(d^2+h^2-R^2)/(2*d)] end if:
    if 25*R^2>=9*d^2 then
        cuts := [op(cuts),seq((16*d+s*4*sqrt(25*R^2-9*d^2))/25,s in [-1,1])] end if:
    cuts := sort(cuts,(u,v)->is(u<v)):
    wedge := 0: quadrant := 0:
    for k to nops(cuts)-1 do
        a := cuts[k]: b := cuts[k+1]:
        if is(a<lo) or is(b>hi) or is(a=b) then next end if:
        x := (a+b)/2:
        if is(h^2-x^2 <= R^2-(x-d)^2) then
            slice := primitive(h,b)-primitive(h,a):
        else
            slice := primitive(R,b-d)-primitive(R,a-d):
        end if:
        quadrant := quadrant + slice:
        if is(9*x^2/16 <= min(h^2-x^2,R^2-(x-d)^2)) then
            wedge := wedge + 3*(b^2-a^2)/4:
        else
            wedge := wedge + 2*slice:
        end if:
    end do:
    printf("DISC %.25e %.25e %.25e %.25e %.25e %.25e\n",evalf(cover),0.,evalf(disk),evalf(wedge),
        evalf(disk-wedge),evalf(quadrant)):
end do:
quit:
"""
    proc = subprocess.run([maple, "-q"], input=source, cwd=Path(__file__).resolve().parents[1],
                          text=True, capture_output=True, check=True, timeout=90)
    assert wp.to_torch(adj.status).item() == 0
    assert not proc.stderr and "Error" not in proc.stdout, proc.stdout + proc.stderr
    covariance = tensor([[float(x) for x in line.split()[1:]] for line in proc.stdout.splitlines()
                         if line.startswith("COV ")])
    assert covariance.shape == actual[:, 9:].shape, proc.stdout + proc.stderr
    assert (covariance[:, :2] > .1).any(dim=0).all()
    expected = tensor([[float(x) for x in line.split()[1:]] for line in proc.stdout.splitlines()
                       if line.startswith("DISC ")])
    expected = torch.cat((expected, expected[:, :3]), dim=1)
    assert expected.shape == actual[:, :9].shape, proc.stdout + proc.stderr
    assert (expected[:-2, 0] > 0).all() and (expected[:, 3] > 0).all()
    tol = 3e-6 if actual.dtype == torch.float32 else 2e-13
    scale = supports[:, None].square()
    torch.testing.assert_close(actual[:, 9:], covariance, atol=tol, rtol=tol)
    torch.testing.assert_close(actual[:, :9] / scale, expected / scale, atol=tol, rtol=tol)


def test_live_barecasco_disc_covariance(tensor, maple):
    from warpSPH.cases import importCase
    from warpSPH.modules.surfaceDetection.elementWall import detectElementSurface
    from warpSPH.runner import RunConfiguration, run
    from warpSPHCore import warpOperation

    like = tensor(0)
    case = importCase("obstaclePair")
    spec = RunConfiguration(
        case=case.name, variant="elementCircleBox", params={"freeSurface": True},
        simulation={"device": str(like.device), "precision": str(like.dtype).split(".")[-1],
                    "nSteps": 1, "plot": False, "video": False, "store": False,
                    "show": False, "progress": False, "quiet": True},
    ).resolve(case)
    detector = detectElementSurface.__code__
    core_operation = warpOperation.__code__
    before = None
    observed = None

    def observe(frame, event, result):
        nonlocal before, observed
        if observed is not None or event != "return" or result is None:
            return
        if frame.f_code is core_operation and frame.f_back.f_code is detector:
            before = result[0].detach().cpu().clone()
        elif frame.f_code is detector:
            state = frame.f_locals["state"]
            config = frame.f_locals["config"]
            groups = frame.f_locals["boundary"].groups
            disc = groups["discs"]
            centre = wp.to_torch(disc.world_points)[0, 0].cpu().clone()
            radius = wp.to_torch(disc.radii)[0].item()
            box = wp.to_torch(groups["polygons"].world_points).cpu().clone()
            after = frame.f_locals["covariance"].detach().cpu().clone()
            observed = (state.positions.detach().cpu().clone(), state.supports.detach().cpu().clone(),
                        state.kinds.detach().cpu().clone(), config.domain.min.cpu(), config.domain.max.cpu(),
                        config.kernel.name, centre, radius, box, after)

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        result = run(case, spec)
    finally:
        sys.setprofile(previous)
    assert result.nSteps == 1 and not result.diverged
    assert before is not None and observed is not None
    positions, supports, kinds, lo, hi, kernel, centre, radius, box, after = observed

    # Each selected support meets only the disc, avoids periodic images and
    # samples an oblique normal. Both signs of the mixed component are resolved.
    offset = positions.double() - centre.double()
    h = supports.double()
    gap = offset.norm(dim=1) - radius
    interior = ((positions.double() - h[:, None] > lo) &
                (positions.double() + h[:, None] < hi)).all(dim=1)
    disc_only = positions[:, 1].double() + h < box[..., 1].min()
    resolved = ((kinds == 0) & interior & disc_only & (gap >= 0) & (gap < h / 4)
                & (offset.abs().amin(dim=1) > radius / 4))
    selected = []
    for sign_x, sign_y in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        rows = torch.where(resolved & (sign_x * offset[:, 0] > 0) & (sign_y * offset[:, 1] > 0))[0]
        assert len(rows) > 0
        selected.append(rows[gap[rows].argmin()].item())

    source = rf"""read "maple/moment_reference.mpl":
Digits := 60:
solid := ["disc",{_maple_literal(centre.tolist())},{_maple_literal(radius)}]:
queries := {_maple_literal(positions[selected].tolist())}:
supports := {_maple_literal(supports[selected].tolist())}:
for j to nops(queries) do
    moment := a -> MomentReference:-Moment(solid,queries[j],supports[j],"{kernel}","K1",a):
    printf("COV %.25e %.25e %.25e\n",evalf(moment([2,0])),evalf(moment([1,1])),evalf(moment([0,2]))):
end do:
quit:
"""
    root = Path(__file__).resolve().parents[1]
    reference = subprocess.run([maple, "-q"], input=source, cwd=root, text=True,
                               capture_output=True, check=True, timeout=90)
    assert not reference.stderr and "Error" not in reference.stdout, reference.stdout + reference.stderr
    expected = torch.tensor([[float(x) for x in line.split()[1:]]
                             for line in reference.stdout.splitlines() if line.startswith("COV ")],
                            dtype=torch.float64)
    assert expected.shape == (len(selected), 3)
    assert (expected[:, (0, 2)] > .02).all()
    assert expected[:, 1].min() < -.005 and expected[:, 1].max() > .005
    expected = expected[:, [0, 1, 1, 2]].reshape(len(selected), 2, 2)
    increment = after[selected].double() - before[selected].double()
    tolerance = 3e-6 if positions.dtype == torch.float32 else 2e-13
    torch.testing.assert_close(increment, expected, atol=tolerance, rtol=tolerance)
