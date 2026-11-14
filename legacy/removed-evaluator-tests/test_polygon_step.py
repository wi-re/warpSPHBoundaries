"""Compact edge CSR agrees with Scene and unpruned solid-volume flux."""
import numpy as np
import pytest
import torch
import warp as wp

from warpSPHBoundaries.fluxbridge.backends.warp import PolygonEvaluator, SolidEvaluator
from warpSPHBoundaries.edge import warpbc
from warpSPHBoundaries.scene.scene import SurfaceRep
from test_device_adjacency import inputs

DEVICES = ['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
RECT = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
CONCAVE = np.array([[0., 0.], [2., 0.], [2., 1.], [1., 1.], [1., 2.], [0., 2.]])
HOLE = np.array([[.5, .5], [1.5, .5], [1.5, 1.5], [.5, 1.5]])


def reference(e, q, h):
    vertices = np.concatenate(e.loops)
    edges = [];offset = 0
    for loop in e.loops:
        edges.extend([(offset+i, offset+(i+1)%len(loop)) for i in range(len(loop))]);offset += len(loop)
    rep = SurfaceRep(vertices, edges, background=e.background, conditioned=False).to(str(e.device))
    x = torch.tensor(q, dtype=torch.float64, device=str(e.device))
    r = torch.tensor(h, dtype=torch.float64, device=str(e.device))
    topo = rep.topology(x, r)
    ind = rep.indicator(x, r)
    edge = warpbc.edge_channels(topo.qi, topo.e, x, r, rep.vertices, rep.edges, e.kernel, device=str(e.device), stable=False)
    result = torch.zeros((len(q), 9), dtype=torch.float64, device=str(e.device))
    result.index_add_(0, topo.qi.long(), edge)
    result[:, 0] += ind;result[:, 5] += ind;result[:, 8] += ind
    result[:, 3:5] /= r[:, None]
    result = result.cpu().numpy()
    return np.stack([result[:, 0], result[:, 3], result[:, 4], result[:, 5], .5*(result[:, 6]+result[:, 7]), result[:, 8]]), ind.cpu().numpy()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,tol', [('float64', 1e-9), ('float32', 2e-5)])
@pytest.mark.parametrize('kernel', ['w2', 'w4'])
@pytest.mark.parametrize('solid', ['inside', 'outside'])
@pytest.mark.parametrize('shape', ['rectangle', 'concave', 'hole'])
def test_scene_reference_after_motion_and_support_changes(device, precision, tol, kernel, solid, shape):
    points = CONCAVE if shape == 'concave' else RECT
    holes = [HOLE] if shape == 'hole' else ()
    e = PolygonEvaluator(points[::-1], holes=holes, solid=solid, precision=precision, kernel=kernel, device=device)
    rng = np.random.default_rng(517)
    q = rng.uniform(-.7, 2.7, (79, 2))
    s = e.simulation(len(q), len(q)*len(e.geometry.elements))
    pointers = [a.ptr for a in (s.pairs, s.aggregate, s.adjacency.offsets, s.adjacency.element)]
    for motion in (0., .17):
        h = rng.uniform(.15, .9, len(q))
        x, r = inputs(q[::-1]+motion, h, device, precision)
        s.update(x, r);s.check()
        target, ind = reference(e, x.numpy(), r.numpy())
        np.testing.assert_allclose(s.adjacency.indicator.numpy(), ind, atol=1e-14)
        np.testing.assert_allclose(s.aggregate.numpy(), target, atol=tol, rtol=tol)
        assert pointers == [a.ptr for a in (s.pairs, s.aggregate, s.adjacency.offsets, s.adjacency.element)]
        coefficient = wp.ones(len(q), dtype=e.api.real, device=device)
        gradient = wp.ones(len(q), dtype=s.vector, device=device)
        out = s.contract(coefficient, gradient).numpy()
        expected = np.stack([target[1]+target[3]+target[4], target[2]+target[4]+target[5]], axis=1)
        np.testing.assert_allclose(out, expected, atol=3*tol, rtol=3*tol)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,tol', [('float64', 1e-9), ('float32', 2e-5)])
@pytest.mark.parametrize('kernel', ['w2', 'w4'])
@pytest.mark.parametrize('bundle', ['density', 'pressure', 'lean', 'wcsph', 'wcsph_extended'])
def test_all_bundles_against_unpruned_rectangle_triangles(device, precision, tol, kernel, bundle):
    triangles = RECT[[[0, 1, 2], [0, 2, 3]]]
    e = PolygonEvaluator(RECT, device=device, precision=precision, kernel=kernel, bundle=bundle)
    rng = np.random.default_rng(899)
    q = np.vstack([rng.uniform(-.7, 2.7, (31, 2)), RECT, (RECT+np.roll(RECT, -1, axis=0))/2, [[1., 1.]]])
    h = np.full(len(q), .7)
    x, r = inputs(q, h, device, precision)
    s = e.simulation(len(q), len(q)*4).update(x, r);s.check()
    target = SolidEvaluator(triangles, device=device, precision=precision, kernel=kernel, bundle=bundle).prepare(x.numpy(), r.numpy()).evaluate().aggregate.numpy()
    np.testing.assert_allclose(s.aggregate.numpy(), target, atol=tol, rtol=tol)
    outside = PolygonEvaluator(RECT, solid='outside', device=device, precision=precision, kernel=kernel, bundle=bundle)
    other = outside.simulation(len(q), len(q)*4).update(x, r)
    whole = np.zeros_like(target);whole[0] = 1
    if bundle not in ('density', 'pressure'):whole[[3, 5]] = 1
    np.testing.assert_allclose(s.aggregate.numpy()+other.aggregate.numpy(), whole, atol=tol, rtol=tol)


@pytest.mark.parametrize('device', DEVICES)
def test_boundary_fractions_and_zero_edge_rows(device):
    e = PolygonEvaluator(CONCAVE, device=device)
    q = np.vstack([CONCAVE, (CONCAVE+np.roll(CONCAVE, -1, axis=0))/2, [[.5, .5], [4., 4.]]])
    x, h = inputs(q, np.full(len(q), .05), device)
    s = e.simulation(len(q), 40).update(x, h)
    s.check()
    fractions = np.array([.25, .25, .25, .75, .25, .25]+[.5]*6+[1., 0.])
    np.testing.assert_allclose(s.adjacency.indicator.numpy(), fractions)
    np.testing.assert_allclose(s.aggregate.numpy()[0], fractions, atol=1e-12)
    offsets = s.adjacency.offsets.numpy()
    assert offsets[-1] == offsets[-2] == offsets[-3]
    hole = PolygonEvaluator(RECT, holes=[HOLE], device=device)
    a = hole.adjacency(4, 16).update(*inputs(HOLE, np.full(4, .1), device))
    a.check();np.testing.assert_allclose(a.indicator.numpy(), .75)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,tol', [('float64', 2e-9), ('float32', 3e-5)])
def test_translated_rotated_boundary_and_nearby_queries(device, precision, tol):
    angle = .3998629299902229
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for shift in (0., 1024.):
        points = CONCAVE@rotation+shift
        e = PolygonEvaluator(points, device=device, precision=precision, kernel='w4')
        p = e.loops[0]
        mid = (p+np.roll(p, -1, axis=0))/2
        q = np.vstack([p, mid, mid+[1e-9, -1e-9], mid-[1e-9, -1e-9]])
        x, h = inputs(q, np.resize([.37, .7, 1., 1.3], len(q)), device, precision)
        s = e.simulation(len(q), len(q)*len(p)).update(x, h);s.check()
        target, ind = reference(e, x.numpy(), h.numpy())
        np.testing.assert_allclose(s.adjacency.indicator.numpy(), ind, atol=2e-14)
        np.testing.assert_allclose(s.aggregate.numpy(), target, atol=tol, rtol=tol)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_contained_tiny_polygon_uses_unsplit_flux_without_indicator_cancellation(device, precision):
    for size in (1e-2, 1e-4, 1e-6):
        points = (RECT-1)*size
        e = PolygonEvaluator(points, device=device, precision=precision)
        x, h = inputs(np.zeros((1, 2)), np.ones(1), device, precision)
        s = e.simulation(1, 4).update(x, h);s.check()
        assert s.adjacency.contained.numpy()[0] == 1
        actual_points = e.loops[0]
        target = SolidEvaluator(actual_points[[[0, 1, 2], [0, 2, 3]]], device=device, precision='float64', bundle='lean').prepare([[0., 0.]], 1).evaluate().aggregate.numpy()
        # Cov can approach zero faster than lambda; require an absolute roundoff
        # bound relative to mass rather than relative accuracy of that zero.
        tol = 2e-6 if precision == 'float32' else 1e-10
        np.testing.assert_allclose(s.aggregate.numpy(), target, atol=target[0, 0]*tol, rtol=tol)
        assert s.aggregate.numpy()[0, 0] > 0


@pytest.mark.parametrize('device', DEVICES)
def test_large_polygon_sparse_exact_segments_and_cell_boundary_classification(device):
    angle = np.arange(2048)*2*np.pi/2048
    points = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    e = PolygonEvaluator(points, device=device)
    rng = np.random.default_rng(237)
    # Exercise cell boundaries as well as the center, exterior and local strips.
    grid = np.linspace(-1, 1, e.cells+1)
    q = np.vstack([rng.uniform(-1.2, 1.2, (100, 2)), np.stack([grid, grid], axis=1), [[0., 0.], [2., 2.]]])
    h = rng.uniform(.005, .04, len(q))
    a = e.adjacency(len(q), 6000).update(*inputs(q, h, device))
    count = a.check()
    ends = e.geometry.elements
    delta = ends[:, 1]-ends[:, 0]
    t = np.clip(np.einsum('nei,ei->ne', q[:, None]-ends[None, :, 0], delta)/(delta*delta).sum(axis=1), 0, 1)
    distance = np.linalg.norm(q[:, None]-(ends[None, :, 0]+t[:, :, None]*delta[None]), axis=2)
    offsets = a.offsets.numpy();edges = a.element.numpy()
    for i in range(len(q)):
        np.testing.assert_array_equal(edges[offsets[i]:offsets[i+1]], np.flatnonzero(distance[i] <= h[i]))
    assert count < len(q)*len(points)//100
    _, expected = reference(e, q, h)
    np.testing.assert_allclose(a.indicator.numpy(), expected, atol=1e-14)


@pytest.mark.parametrize('device', DEVICES)
def test_long_segments_retain_uncertain_tangencies(device):
    angle = .73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.array([[0., 0.], [1e6, 0.], [1e6, 2.], [0., 2.]])@rotation
    e = PolygonEvaluator(points, device=device)
    h = np.full(4, 1e-3)
    q = np.array([[5e5, -1e-3], [5e5, -1e-3*(1-1e-7)], [5e5, -1e-3*(1+1e-7)], [5e5, -1e-2]])@rotation
    a = e.adjacency(4, 16).update(*inputs(q, h, device));a.check()
    counts = np.diff(a.offsets.numpy())
    assert counts[0] == counts[1] == 1
    assert counts[-1] == 0


@pytest.mark.parametrize('device', DEVICES)
def test_supplied_indicators_overflow_failure_recovery_empty_and_hot_path(device, monkeypatch):
    e = PolygonEvaluator(RECT, device=device)
    q = np.array([[1., 1.], [.1, .1], [3., 3.]])
    x, h = inputs(q, np.full(3, .3), device)
    s = e.simulation(3, 4).update(x, h);s.check()
    expected = s.aggregate.numpy().copy()
    ind = wp.array(s.adjacency.indicator.numpy(), dtype=wp.float64, device=device)
    s.update(x, h, indicator=ind)
    np.testing.assert_array_equal(s.aggregate.numpy(), expected)
    # Supplied classification bypasses the internal result, rather than being ignored.
    ind.zero_();s.update(x, h, indicator=ind)
    np.testing.assert_allclose(s.aggregate.numpy()[[0, 3, 5]], expected[[0, 3, 5]]-np.array([1., 1., 0.]))
    ind.fill_(np.nan);s.update(x, h, indicator=ind)
    with pytest.raises(ValueError):s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    h.fill_(4.);s.update(x, h)
    with pytest.raises(OverflowError, match='needs 12 pairs'):s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    c = wp.ones(3, dtype=wp.float64, device=device)
    np.testing.assert_array_equal(s.contract(c).numpy(), 0)
    h.fill_(.3);s.update(x, h);s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), expected)
    def forbidden(*args, **kwargs):raise AssertionError('hot-path allocation/readback')
    s.contract(c)
    with monkeypatch.context() as m:
        m.setattr(wp.array, 'numpy', forbidden);m.setattr(wp, 'empty', forbidden);m.setattr(wp, 'zeros', forbidden)
        s.update(x, h);s.contract(c)
    np.testing.assert_array_equal(s.aggregate.numpy(), expected)
    empty = e.simulation(0, 0).update(*inputs(np.empty((0, 2)), np.empty(0), device))
    assert empty.check() == 0
    with pytest.raises(ValueError):PolygonEvaluator(RECT, solid='wrong')
    with pytest.raises(ValueError):PolygonEvaluator([[0, 0], [1, 1], [2, 2]])
    with pytest.raises(ValueError):PolygonEvaluator([[0, 0], [0, 0], [0, 1]])
    with pytest.raises(ValueError):PolygonEvaluator(RECT, cells=0)
    with pytest.raises(ValueError):PolygonEvaluator.box((0, 0), (0, 1))
    rectangle = PolygonEvaluator.box((0, 0), (2, 2), solid='outside', device=device)
    assert rectangle.background == 1
    np.testing.assert_array_equal(rectangle.geometry.bounds.min(axis=(0, 1)), [0, 0])


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA graph replay needs CUDA')
def test_cuda_capture_and_moving_classification():
    s = PolygonEvaluator(RECT, device='cuda:0').simulation(1, 4)
    x, h = inputs(np.array([[1., 1.]]), np.array([.1]), 'cuda:0')
    c = wp.ones(1, dtype=wp.float64, device='cuda:0')
    s.update(x, h);s.contract(c)
    with wp.ScopedCapture(device='cuda:0') as capture:
        s.update(x, h);s.contract(c)
    x.fill_(wp.vec2d(3., 3.));wp.capture_launch(capture.graph)
    assert s.check() == 0
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    x.fill_(wp.vec2d(1., 1.));wp.capture_launch(capture.graph)
    np.testing.assert_allclose(s.aggregate.numpy()[:, 0], [1, 0, 0, 1, 0, 1])
