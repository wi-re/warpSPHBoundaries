"""Naive-Laplacian wall terms through the public triangle requests."""

import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block, search_for
from warpSPHBoundaries.fluxbridge import Evaluator, Geometry, Request
from warpSPHBoundaries.validation.polygon_field import boundary_hessian


DIAGONALS = (Request((0, 0), (0, 0)), Request((0, 0), (1, 1)))
KERNELS = ("w2", "w4", "w6", "cubic")


def floor_triangles():
    floor = np.array([[-3., -3.], [3., -3.], [3., 0.], [-3., 0.]])
    return floor[[[0, 1, 2], [0, 2, 3]]]


def scene(precision):
    floor = floor_triangles()
    flat = np.array([[0., .25], [.375, .5], [-.5, .875], [0., 0.],
                     [0., -.25], [0., -1.5], [0., 1.125]])
    second = np.array([8., .125])
    # The last two solids exercise partial edge clipping and a practical thin
    # triangle with rotated edges. The floor and its copy share a tessellation.
    clipped = np.array([[15., -.25], [16.125, -.125], [15.5, .625]])
    thin = np.array([[23., -.25], [24.5, .875], [24., .53125]])
    vertices = np.concatenate((floor, floor*.5+second, [clipped, thin])).astype(precision)
    other = np.array([[14.75, .375], [15.375, .8125], [16.625, .1875],
                      [23.125, .0625], [24., .75], [24.375, .9375]])
    q = np.vstack((flat, flat*.5+second, other)).astype(precision)
    h = np.r_[np.ones(len(flat)), np.full(len(flat), .5), [.75, 1., .875, .75, .625, .5]].astype(precision)
    return vertices, q, h, len(flat)


def boundary(vertices):
    """Oriented physical edges, removing the rectangle's internal diagonal."""
    edges = set()
    for triangle in vertices.astype(float):
        a, b = triangle[1:]-triangle[0]
        if a[0]*b[1] - a[1]*b[0] < 0:
            triangle = triangle[::-1]
        for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
            forward, reverse = (tuple(start), tuple(end)), (tuple(end), tuple(start))
            if reverse in edges:
                edges.remove(reverse)
            else:
                edges.add(forward)
    return np.array(sorted(edges))


def diagonal_reference(vertices, q, h, kernel, order):
    """World boundary flux of each radial derivative, including the cubic knot."""
    hessian = boundary_hessian(boundary(vertices), q.astype(float), h.astype(float),
                              np.ones((1, 1)), np.zeros(2), kernel, order)
    return hessian[:, (0, 1), (0, 1), 0]


def scaled_check(actual, expected, h, budget):
    scaled = h[:, None].astype(float)**2
    error = abs(actual-expected)*scaled/(1+abs(expected)*scaled)
    trace = np.sum(expected, axis=1)
    trace_error = abs(np.sum(actual, axis=1)-trace)*scaled[:, 0]/(1+abs(trace)*scaled[:, 0])
    assert np.max(error) <= budget, (np.unravel_index(np.argmax(error), error.shape), np.max(error), actual, expected)
    assert np.max(trace_error) <= budget, (np.argmax(trace_error), np.max(trace_error), actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
@pytest.mark.parametrize("kernel", KERNELS)
def test_triangle_laplacian(device, precision, budget, kernel, monkeypatch):
    vertices, q, h, flat_count = scene(precision)
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    source = wp.array(vertices, dtype=real, device=device)
    x = wp.array(np.pad(q, ((0, 0), (0, 1))), dtype=vec, device=device)
    d = wp.array(h, dtype=real, device=device)
    geo = Geometry(source, 2)
    search, grid = search_for(geo, q, h)
    evaluator = Evaluator(geo, DIAGONALS, kernel=kernel, precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(x, d, pair_capacity=2*len(q))
    batch.launch()
    batch.check()
    expected = diagonal_reference(vertices, q, h, kernel, 128)
    np.testing.assert_allclose(expected, diagonal_reference(vertices, q, h, kernel, 80),
                               atol=1e-12, rtol=1e-12)
    actual = batch.numpy()
    scaled_check(actual, expected, h, budget)
    trace = np.sum(actual, axis=1)
    assert np.all(trace[:3] > 0) and trace[4] < 0
    np.testing.assert_allclose(trace[[3, 5, 6]], 0., atol=budget, rtol=0.)
    np.testing.assert_allclose(trace[:flat_count], .25*trace[flat_count:2*flat_count],
                               atol=budget, rtol=budget)
    assert not batch.pairs.size and not batch.work.size and not batch.neighbors.build_reverse
    explicit = wp.empty((batch.count, len(DIAGONALS)), dtype=real, device=device)
    batch.integrate_into(explicit)
    pairs = explicit.numpy()
    offsets = batch.offsets.numpy()
    values = np.array([pairs[i:j].sum(axis=0) for i, j in zip(offsets, offsets[1:])])
    scaled_check(values, expected, h, budget)

    pointers = tuple(a.ptr for a in (batch.q, batch.h, batch.values, batch.work))
    # Move the first wall and thin triangle, and change live positions and
    # supports. Thus stale geometric edges and stale physical 1/h² both fail.
    vertices[:2, :, 1] += .125
    vertices[-1, :, 0] += .0625
    q[1, 1] -= .0625
    q[-1, 0] -= .0625
    h[0] = .625
    h[-1] = .875
    source.assign(vertices)
    x.assign(np.pad(q, ((0, 0), (0, 1))))
    d.assign(h)
    grid.update(q, h)
    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        geo.update_device(source)
        search.rebuild_device()
        batch.update_device(x, d)
        batch.launch()
    batch.check()
    expected = diagonal_reference(vertices, q, h, kernel, 128)
    np.testing.assert_allclose(expected, diagonal_reference(vertices, q, h, kernel, 80),
                               atol=1e-12, rtol=1e-12)
    scaled_check(batch.numpy(), expected, h, budget)
    assert abs(trace[0]-batch.numpy()[0].sum()) > .1
    assert pointers == tuple(a.ptr for a in (batch.q, batch.h, batch.values, batch.work))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
@pytest.mark.parametrize("powered_alpha", [(1, 0), (0, 0)])
def test_cubic_hessian_retains_mixed_request_order(device, precision, budget, powered_alpha):
    from warpSPHBoundaries.validation.power5 import scalar_oracle

    real = getattr(wp, precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    # Opposite winding, a supported exterior cap and knot crossing exercise
    # the per-kind ordinary route inside a staged powered bundle.
    vertices = np.array([[[-.5, -.125], [-.25, .5], [.75, .125]]], dtype=precision)
    q = np.array([[.125, .625], [3., 3.]], dtype=precision)
    h = np.full(len(q), .875, dtype=precision)
    geo = Geometry(wp.array(vertices, dtype=real, device=device), 2)
    search, _ = search_for(geo, q, h)
    x = wp.array(np.pad(q, ((0, 0), (0, 1))), dtype=vec, device=device)
    d = wp.array(h, dtype=real, device=device)
    mixed = Request((0, 0), (0, 1))
    powered = Request(powered_alpha, profile="kernel_power5")
    terms = (DIAGONALS[1], powered, mixed, DIAGONALS[0], mixed)
    evaluator = Evaluator(geo, terms, kernel="cubic", precision=precision, device=device, search=search)
    assert evaluator.direct == bool(sum(powered_alpha))
    batch = evaluator.prepare_device(x, d, pair_capacity=2)
    batch.launch()
    batch.check()
    assert not batch.work.size and not batch.pairs.size
    hessian = boundary_hessian(boundary(vertices), q.astype(float), h.astype(float),
                               np.ones((1, 1)), np.zeros(2), "cubic", 128)
    expected = np.zeros((len(q), len(terms)))
    expected[:, (0, 2, 3, 4)] = hessian[:, (1, 0, 0, 0), (1, 1, 0, 1), 0]
    unit_support = scalar_oracle(vertices[0].astype(float)/float(h[0]), q[0].astype(float)/float(h[0]),
                                 256, alpha=powered.alpha, kernel="cubic")
    expected[0, 1] = unit_support * float(h[0])**powered.scale
    values = batch.numpy()
    np.testing.assert_allclose(values, expected, atol=budget, rtol=budget)
    np.testing.assert_array_equal(values[:, 2], values[:, 4])
    np.testing.assert_array_equal(values[1], 0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel", ["w2", "w4"])
def test_long_wall_complete_chord(device, kernel):
    # Long-edge quadratic clipping lost precision on a complete chord with
    # endpoints outside support. Check each contribution before summation.
    v = np.array([[[-2., -2.], [129., -2.], [129., 0.]],
                  [[-2., -2.], [129., 0.], [-2., 0.]]], dtype=np.float32)
    q = np.array([[3., .875], [127., .875], [84., .125]], dtype=np.float32)
    h = np.ones(len(q), dtype=np.float32)
    g = Geometry(wp.array(v, dtype=wp.float32, device=device), 2)
    search, _ = search_for(g, q, h)
    x = wp.array(np.pad(q, ((0, 0), (0, 1))), dtype=wp.vec3, device=device)
    radius = wp.ones(len(q), dtype=wp.float32, device=device)
    evaluator = Evaluator(g, DIAGONALS, kernel=kernel, precision="float32", device=device, search=search)
    batch = evaluator.prepare_device(x, radius, pair_capacity=len(q)*len(v))
    batch.launch()
    batch.check()
    assert batch.neighbors.check() == len(q)*len(v)
    out = wp.empty((batch.count, len(DIAGONALS)), dtype=wp.float32, device=device)
    batch.integrate_into(out)
    pairs = out.numpy().reshape(len(q), len(v), len(DIAGONALS))
    for element, triangle in enumerate(v):
        expected = diagonal_reference(np.array([triangle]), q, h, kernel, 128)
        scaled_check(pairs[:, element], expected, h, 1e-5)
    scaled_check(batch.numpy(), diagonal_reference(v, q, h, kernel, 128), h, 1e-5)
