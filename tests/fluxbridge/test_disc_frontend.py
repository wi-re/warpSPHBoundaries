"""Public disc mass and support area with independent geometry and lifecycle controls."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

from test_disc_scalar_derivation import CASES, circle_mass
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceAdjacency, DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


DENSITY = Request((0, 0))


@pytest.fixture
def oracle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))
    from fluxbridge_disc_scalar import oracle
    return oracle


def inputs(centers, radii, queries, supports, precision, device, *, capacity=32768, solid='inside'):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    centers = np.asarray(centers, dtype=precision).reshape(-1, 2)
    radii = np.asarray(radii, dtype=precision)
    queries = np.asarray(queries, dtype=precision).reshape(-1, 2)
    supports = np.asarray(supports, dtype=precision)
    bounds = np.concatenate((queries, centers))
    lo = np.floor(bounds.min(axis=0)) - 4 if bounds.size else np.array([-4, -4])
    hi = np.ceil(bounds.max(axis=0)) + 4 if bounds.size else np.array([4, 4])
    grid = ParticleHashFixture(queries, supports, precision=precision, device=device,
                               qmin=lo, cells=hi-lo, bound=max(2., float(supports.max(initial=0))))
    c = wp.array(centers, dtype=real, device=device)
    r = wp.array(radii, dtype=real, device=device)
    q = wp.array(np.pad(queries, ((0, 0), (0, 1))), dtype=vec, device=device)
    h = wp.array(supports, dtype=real, device=device)
    geometry = Geometry.discs(c, r, solid=solid)
    search = DeviceSearch(geometry, particle_grid=grid, cell_width=grid.width,
                          support_bound=grid.bound, cell_capacity=capacity, device=device)
    return geometry, search, grid, c, r, q, h


def reference(centers, radii, queries, supports, oracle):
    centers, radii, queries, supports = (np.asarray(x, dtype=float) for x in (centers, radii, queries, supports))
    distances = np.linalg.norm(queries[:, None, :] - centers[None, :, :], axis=-1)
    qi, ei = np.where(distances < supports[:, None] + radii[None, :])
    result = np.zeros(len(queries))
    for i, e in zip(qi, ei):
        result[i] += oracle(radii[e] / supports[i], distances[i, e] / supports[i], 256)
    return qi, ei, result


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_additive_overlap_and_exact_candidate_rows(device, precision, budget, oracle, monkeypatch):
    centers = np.array([[0, 0], [.5, 0], [32, 0], [0, 6]], dtype=precision)
    radii = np.array([2, 1.75, 20, .25], dtype=precision)
    queries = np.array([[.25, 0], [-3, 0], [2.75, 0], [.5, 2.75], [30, 0], [57, 0],
                        [0, 6], [.875, 6], [1.25, 6]], dtype=precision)
    supports = np.array([1, 1, 1, 1, .5, .5, 1, 1, 1], dtype=precision)
    qi, ei, truth = reference(centers, radii, queries, supports, oracle)
    geo, search, _, _, _, q, h = inputs(centers, radii, queries, supports, precision, device)
    geo.check()
    search.check()
    evaluator = Evaluator(geo, [DENSITY, DENSITY], precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(q, h, pair_capacity=len(qi))
    batch.launch()
    batch.check()
    assert batch.neighbors.check() == len(qi)
    np.testing.assert_array_equal(batch.pq.numpy()[:len(qi)], qi)
    np.testing.assert_array_equal(batch.pe.numpy()[:len(qi)], ei)
    np.testing.assert_allclose(batch.numpy()[:, 0], truth, rtol=budget, atol=budget)
    np.testing.assert_array_equal(batch.numpy()[:, 0], batch.numpy()[:, 1])
    np.testing.assert_array_equal(batch.numpy()[[0, 1, 4, 5, 8], 0], [2., 0., 1., 0., 0.])
    assert not batch.pairs.size and not batch.work.size and not batch.neighbors.build_reverse

    adjacency = DeviceAdjacency(search, len(q), len(qi), precision=precision, build_reverse=False)
    adjacency.update(q, h)
    bound = evaluator.bind_device(adjacency)
    out = wp.empty_like(batch.values)
    status = wp.zeros(1, dtype=int, device=device)
    bound.launch(out=out, status=status)
    assert int(status.numpy()[0]) == 0
    np.testing.assert_array_equal(out.numpy(), batch.numpy())

    stream = evaluator.prepare_streamed_device(q, h, query_capacity=3, pair_capacity=4)
    stream.launch()
    stream.check()
    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        batch.launch()
        bound.launch(out=out, status=status)
        stream.launch()
    stream.check()
    np.testing.assert_array_equal(stream.values.numpy(), batch.numpy())
    np.testing.assert_array_equal(out.numpy(), batch.numpy())

    too_small = evaluator.prepare_device(q, h, pair_capacity=len(qi)-1)
    too_small.launch()
    with pytest.raises(OverflowError):
        too_small.check()
    assert np.isnan(too_small.numpy()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_frozen_and_exterior_offsets_use_public_search(device, precision, budget, oracle):
    fixture = [(case["radius"], case["distance"]) for case in CASES
               if .125 <= float(case["radius"]) <= 16.]
    radii = np.array(sorted({.125, .25, .5, .75, 1., 1.5, 2., 4., 8., 16.,
                             *(float(r) for r, _ in fixture)}), dtype=precision)
    centers = np.column_stack((np.zeros(len(radii)), np.arange(len(radii))*36)).astype(precision)
    queries = []
    truth = []
    exterior = []
    for radius, (_, y) in zip(radii, centers):
        offsets = list(np.linspace(0., 1., 201))
        offsets.extend(float(gap) for r, gap in fixture if radius == radii.dtype.type(r))
        for offset in offsets:
            d = radii.dtype.type(radius) + radii.dtype.type(offset)
            if d < 0:
                continue
            queries.append((d, y))
            truth.append(oracle(float(radius), float(d), 256))
            exterior.append(d >= radius)
    queries = np.asarray(queries, dtype=precision)
    truth = np.asarray(truth)
    geo, search, _, _, _, q, h = inputs(centers, radii, queries, np.ones(len(queries), dtype=precision),
                                        precision, device)
    evaluator = Evaluator(geo, [DENSITY], precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(q, h, pair_capacity=len(queries))
    batch.launch()
    batch.check()
    actual = batch.numpy()[:, 0]
    assert np.all((actual >= 0) & (actual <= 1))
    assert np.max(abs(actual-truth)/(1+abs(truth))) <= budget
    np.testing.assert_allclose(actual[exterior], truth[exterior], rtol=budget, atol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_graph_refresh_and_device_guards(device, precision, budget, oracle, monkeypatch):
    centers = np.array([[0., 0.], [8., 0.]], dtype=precision)
    radii = np.array([1., .75], dtype=precision)
    queries = np.array([[.25, 0.], [8.125, 0.], [4., 2.], [2., 0.]], dtype=precision)
    supports = np.ones(len(queries), dtype=precision)
    geo, search, grid, c, r, q, h = inputs(centers, radii, queries, supports, precision, device)
    ev = Evaluator(geo, [DENSITY], precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=8)
    stream = ev.prepare_streamed_device(q, h, query_capacity=3, pair_capacity=6)
    bound = ev.bind_device(batch.neighbors)
    bound_out = wp.empty_like(batch.values)
    bound_status = wp.zeros(1, dtype=int, device=device)
    batch.launch()
    stream.launch()
    batch.check()
    stream.check()
    first = batch.numpy().copy()
    pointers = [a.ptr for a in (geo.centers, geo.radii, batch.q, batch.h, batch.values, batch.pe, stream.values)]

    def cycle():
        geo.update_device(c, r)
        search.rebuild_device()
        batch.update_device(q, h)
        batch.launch()
        stream.launch()

    # Write the caller buffer first. The owned geometry stays unchanged.
    centers[1, 0] = 7.
    c.assign(centers)
    batch.launch()
    batch.check()
    np.testing.assert_array_equal(batch.numpy(), first)
    geo.update_device(c, r)
    batch.launch()
    with pytest.raises(ValueError):
        batch.check()
    assert np.isnan(batch.numpy()).all()
    cycle()
    batch.check()
    stream.check()
    if geo.device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            cycle()
        def run():
            wp.capture_launch(capture.graph)
    else:
        run = cycle

    radii[:] = [1.75, 1.25]
    queries[1, 0] = 7.625
    supports[0] = .75
    r.assign(radii)
    q.assign(np.pad(queries, ((0, 0), (0, 1))))
    h.assign(supports)
    grid.update(queries, supports)
    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        run()
    batch.check()
    stream.check()
    _, _, truth = reference(centers, radii, queries, supports, oracle)
    np.testing.assert_allclose(batch.numpy()[:, 0], truth, rtol=budget, atol=budget)
    np.testing.assert_array_equal(stream.values.numpy(), batch.numpy())
    assert pointers == [a.ptr for a in (geo.centers, geo.radii, batch.q, batch.h, batch.values, batch.pe, stream.values)]

    r.fill_(-1.)
    run()
    with pytest.raises(ValueError):
        geo.check()
    with pytest.raises(ValueError):
        batch.check()
    with pytest.raises(ValueError):
        stream.check()
    assert np.isnan(batch.numpy()).all()
    assert np.isnan(stream.values.numpy()).all()

    # An unsupported positive partial lens must invalidate every output.
    r.assign(np.array([.0625, 1.25], dtype=precision))
    run()
    geo.check()
    with pytest.raises(ValueError, match="radius/support"):
        batch.check()
    with pytest.raises(ValueError, match="radius/support"):
        stream.check()
    bound.launch(out=bound_out, status=bound_status)
    with pytest.raises(ValueError, match="radius/support"):
        bound.check()
    assert batch.neighbors.check() > 0
    assert np.isnan(batch.numpy()).all()
    assert np.isnan(stream.values.numpy()).all()
    assert np.isnan(bound_out.numpy()).all()
    r.assign(radii)
    run()
    batch.check()
    stream.check()
    bound.launch(out=bound_out, status=bound_status)
    bound.check()
    np.testing.assert_allclose(batch.numpy()[:, 0], truth, rtol=budget, atol=budget)
    np.testing.assert_array_equal(bound_out.numpy(), batch.numpy())

    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        for request, kernel in ((Request((7, 0)), "w2"),
                                (Request((4, 0), (0, 0)), "w2"),
                                (Request((2, 0), profile="kernel_power5"), "w4")):
            with pytest.raises(NotImplementedError, match="unsupported disc kernel/request combination"):
                Evaluator(geo, [request], kernel=kernel, precision=precision, device=device, search=search)
        with pytest.raises(NotImplementedError):
            ev.prepare_device(q, h, pair_capacity=8, transpose=True)
        with pytest.raises(NotImplementedError):
            ev.prepare_streamed_device(q, h, query_capacity=3, pair_capacity=6, transpose=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_exhaustive_random_overlaps(device, precision, budget, oracle):
    rng = np.random.default_rng(3289)
    centers = rng.uniform(-4., 4., (17, 2)).astype(precision)
    radii = rng.uniform(.25, 2., len(centers)).astype(precision)
    queries = rng.uniform(-5., 5., (127, 2)).astype(precision)
    supports = rng.uniform(.75, 1.25, len(queries)).astype(precision)
    qi, ei, expected = reference(centers, radii, queries, supports, oracle)
    geo, search, _, _, _, q, h = inputs(centers, radii, queries, supports, precision, device)
    evaluator = Evaluator(geo, [DENSITY], precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(q, h, pair_capacity=len(qi)+1)
    batch.launch()
    batch.check()
    assert batch.neighbors.check() == len(qi)
    np.testing.assert_array_equal(batch.pq.numpy()[:len(qi)], qi)
    np.testing.assert_array_equal(batch.pe.numpy()[:len(qi)], ei)
    np.testing.assert_allclose(batch.numpy()[:, 0], expected, atol=budget, rtol=budget)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
@pytest.mark.parametrize("discs,particles", [(0, 3), (1, 0), (0, 0)])
def test_empty_disc_and_particle_batches(device, precision, budget, discs, particles):
    geo, search, _, _, _, q, h = inputs(np.zeros((discs, 2)), np.ones(discs),
                                        np.zeros((particles, 2)), np.ones(particles),
                                        precision, device)
    evaluator = Evaluator(geo, [DENSITY], precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(q, h, pair_capacity=0)
    batch.launch()
    batch.check()
    assert batch.neighbors.check() == 0
    np.testing.assert_array_equal(batch.numpy(), np.zeros((particles, 1)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_oblique_tangency_and_positive_depth(device, precision, budget):
    import mpmath as mp

    def evaluate(centers, radii, points, supports, capacity):
        geometry, search, _, _, _, q, h = inputs(centers, radii, points, supports, precision, device)
        evaluator = Evaluator(geometry, [DENSITY], precision=precision, device=device, search=search)
        batch = evaluator.prepare_device(q, h, pair_capacity=capacity)
        batch.launch()
        return batch

    # A (3,4,5) triangle with support 3 and solid radius 2 is exactly
    # tangent. Adjacent points on either side exercise the physical depth
    # before normalizing the support.
    delta = 2.**-10
    queries = np.array([[3, 4+delta], [3, 4], [3, 4-delta], [4-delta, 3]], dtype=precision)
    support = np.full(len(queries), 3., dtype=precision)
    batch = evaluate([[0, 0]], [2], queries, support, 2)
    batch.check()
    assert batch.neighbors.check() == 2
    np.testing.assert_array_equal(batch.pq.numpy()[:2], [2, 3])
    actual = batch.numpy()[:, 0]
    np.testing.assert_array_equal(actual[:2], 0.)
    with mp.workdps(70):
        distance = mp.sqrt(mp.mpf(3)**2 + mp.mpf(float(queries[2, 1]))**2)
        expected = float(circle_mass(mp.mpf(2)/3, (distance-2)/3))
    assert expected > 0
    np.testing.assert_allclose(actual[2:], expected, rtol=budget, atol=0.)

    center = np.array([.125, -.25], dtype=precision)
    point = np.array([12.00867748260498, 4.359240531921387], dtype=precision)
    batch = evaluate([center], [12.], [point], [.75], 1)
    batch.check()
    assert batch.neighbors.check() == 1
    with mp.workdps(70):
        radius, support = mp.mpf(12), mp.mpf(3)/4
        distance = mp.sqrt(sum((mp.mpf(float(x))-mp.mpf(float(c)))**2 for x, c in zip(point, center)))
        expected = float(circle_mass(radius/support, (distance-radius)/support))
    assert expected > 0
    np.testing.assert_allclose(batch.numpy()[0, 0], expected, rtol=budget, atol=0.)

    # The rounded norm can misclassify this live grazing lens as disjoint.
    # A partial overlap outside the ratio gate must still be rejected.
    radius = np.dtype(precision).type(.1)
    point = np.array([1.099988341331482, .005062118638306856], dtype=precision)
    assert np.hypot(*point.astype(float)) < 1 + float(radius)
    batch = evaluate([[0, 0]], [radius], [point], [1.], 1)
    assert batch.neighbors.check() == 1
    with pytest.raises(ValueError, match="radius/support"):
        batch.check()
    assert np.isnan(batch.numpy()).all()

    # Internal tangency encloses the support exactly. An off-axis movement
    # exposes a positive cap even when the rounded norm stays at 19 in FP32.
    batch = evaluate([[0, 0]], [20.], [[19., 0.]], [1.], 1)
    batch.check()
    assert batch.neighbors.check() == 1
    np.testing.assert_array_equal(batch.numpy(), [[1.]])
    point = np.array([19., .001], dtype=precision)
    assert 19. < np.hypot(*point.astype(float)) < 21.
    batch = evaluate([[0, 0]], [20.], [point], [1.], 1)
    assert batch.neighbors.check() == 1
    with pytest.raises(ValueError, match="radius/support"):
        batch.check()
    assert np.isnan(batch.numpy()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_physical_support_area(device, precision, budget, oracle, monkeypatch):
    # Two overlapping solids, an enclosing disc, an oblique shallow lens
    # and a disjoint row. Uniform changes of length change area by scale².
    centers = np.array([[0, 0], [.5, 0], [32, 0], [.125, 20]], dtype=precision)
    radii = np.array([.375, .75, 20, 12], dtype=precision)
    points = np.array([[0, 0], [.6, -.1], [-.5, .5], [32, 0], [52, 0],
                       [12.00867748260498, 24.609240531921387], [64, 8]], dtype=precision)
    supports = np.array([.75, .625, .75, .5, 1.5, .75, 1], dtype=precision)
    area = Request((0, 0), profile="support")
    profiles = (area, DENSITY, area)
    geo, search, grid, c, r, q, h = inputs(centers, radii, points, supports, precision, device)
    ev = Evaluator(geo, profiles, precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=32)
    bound = ev.bind_device(batch.neighbors)
    out = wp.empty_like(batch.values)
    status = wp.zeros(1, dtype=int, device=device)
    stream = ev.prepare_streamed_device(q, h, query_capacity=3, pair_capacity=16)
    for scale in (1., .5):
        cq, rr, xy, hs = centers*scale, radii*scale, points*scale, supports*scale
        c.assign(cq)
        r.assign(rr)
        q.assign(np.pad(xy, ((0,0),(0,1))))
        h.assign(hs)
        grid.update(xy, hs)
        with monkeypatch.context() as patch:
            if scale != 1.:
                block(patch, geo.device, True)
            geo.update_device(c, r)
            search.rebuild_device()
            batch.update_device(q, h)
            batch.launch()
            bound.launch(out=out, status=status)
            stream.launch()
        batch.check()
        bound.check()
        stream.check()
        actual = batch.numpy()
        expected = np.zeros_like(actual, dtype=float)
        for i, (point, support) in enumerate(zip(xy.astype(float), hs.astype(float))):
            for center, radius in zip(cq.astype(float), rr.astype(float)):
                d = np.linalg.norm(point-center)/support
                args = radius/support, d, 256
                expected[i, 0] += support**2*oracle(*args, profile="support")
                expected[i, 1] += oracle(*args)
        expected[:, 2] = expected[:, 0]
        np.testing.assert_allclose(actual, expected, rtol=budget, atol=0.)
        np.testing.assert_array_equal(actual, out.numpy())
        np.testing.assert_array_equal(actual, stream.values.numpy())

    # Support is the unweighted physical area for any selected radial kernel.
    simple = Evaluator(geo, [area], kernel="cubic", precision=precision, device=device, search=search)
    np.testing.assert_array_equal(simple.prepare_device(q, h, pair_capacity=32).launch().numpy()[:, 0],
                                  actual[:, 0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_area_containment_and_grazing(device, precision, budget, oracle):
    # The support-only closure also admits a tiny completely contained
    # solid. The C2 mass request retains its separate ratio restriction.
    area = Request((0, 0), profile="support")
    supports = np.full(5, .75, dtype=precision)
    centers = np.array([[0., 0.]], dtype=precision)
    radii = np.array([.046875], dtype=precision)
    points = np.array([[0, 0], [.703125, 0], [.375, 0], [.125, .5], [1, 0]], dtype=precision)
    geo, search, grid, c, r, q, h = inputs(centers, radii, points, supports, precision, device)
    ev = Evaluator(geo, [area], precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=len(points))
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.numpy()[:,0], [np.pi*radii[0]**2]*4+[0], atol=0., rtol=budget)
    # A small solid centred on the support circle is only partially contained.
    points[0] = [.75, 0.]
    grid.update(points, supports)
    q.assign(np.pad(points, ((0, 0), (0, 1))))
    batch.update_device(q, h)
    batch.launch()
    with pytest.raises(ValueError, match="radius/support"):
        batch.check()
    assert np.isnan(batch.numpy()).all()

    radii[:] = 9.
    r.assign(radii)
    for angle in (.37, 1.1):
        offsets = (.05, .45, .75, .975, .995)
        distances = radii.astype(float) + supports.astype(float)*offsets
        points[:] = distances[:,None]*[np.cos(angle), np.sin(angle)]
        grid.update(points, supports)
        q.assign(np.pad(points, ((0,0),(0,1))))
        geo.update_device(c, r)
        search.rebuild_device()
        batch.update_device(q, h)
        batch.launch()
        batch.check()
        truth = [float(hh)**2*oracle(float(radii[0])/float(hh),
                 np.linalg.norm(x.astype(float))/float(hh), 256, profile="support")
                 for x,hh in zip(points,supports)]
        np.testing.assert_allclose(batch.numpy()[:,0], truth, atol=0., rtol=budget)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_support_area_matches_inscribed_polygon_limit(device, precision, budget):
    """Mesh error is bounded by the area between the actual and polygonal disc."""
    request = Request((0, 0), profile="support")
    points = np.array([[1., 0.], [0., 0.]], dtype=precision)
    geometry, search, grid, _, _, q, h = inputs(
        [[0., 0.]], [1.], points, [1., 1.], precision, device
    )

    def evaluate(shape, adjacency_search, capacity):
        owner = Evaluator(shape, [request], precision=precision, device=device, search=adjacency_search)
        batch = owner.prepare_device(q, h, pair_capacity=capacity)
        batch.launch()
        batch.check()
        return batch.numpy()[:, 0].astype(float)

    disc = evaluate(geometry, search, 2)
    exact = np.array([2 * np.pi / 3 - np.sqrt(3) / 2, np.pi])
    np.testing.assert_allclose(disc, exact, rtol=budget, atol=0.)
    previous = np.full(2, np.inf)
    for count in (16, 64, 256):
        angle = 2 * np.pi * np.arange(count) / count
        vertices = np.column_stack((np.cos(angle), np.sin(angle))).astype(precision)
        edges = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1)
        polygon = Geometry.polygon(wp.array(edges, dtype=h.dtype, device=device))
        polygon_search = DeviceSearch(
            polygon, particle_grid=grid, cell_width=grid.width, support_bound=grid.bound,
            cell_capacity=64 * count, device=device,
        )
        difference = disc - evaluate(polygon, polygon_search, 2 * count)
        lost_area = np.pi - .5 * count * np.sin(2 * np.pi / count)
        assert np.all(difference >= -budget)
        assert np.all(difference <= lost_area + budget * (1 + exact))
        assert np.all(difference < previous)
        previous = difference
