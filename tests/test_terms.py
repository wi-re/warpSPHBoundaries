"""Public per-pair wall terms against the exact kernel table and the edge reference."""
from fractions import Fraction as F

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries import terms
from warpSPHBoundaries.kernels import KERNELS, pderiv, peval

SAMPLES = [F(0), F(1, 7), F(1, 4), F(1, 3), F(1, 2), F(3, 5), F(3, 4), F(9, 10), F(1), F(6, 5)]


def _point_kernel(p):
    real = p.real

    @wp.kernel(module='unique', enable_backward=False)
    def evaluate(q: wp.array(dtype=real), shape: wp.array(dtype=real), slope: wp.array(dtype=real)):
        i = wp.tid()
        shape[i] = p.shape(q[i])
        slope[i] = p.slope(q[i])
    return evaluate


def _exact_slope(kern, q):
    for lo, hi, c in kern.pieces:
        if lo <= q < hi:
            return peval(pderiv(list(c)), q) / kern.c2_pi
    return F(0)


@pytest.mark.parametrize('precision,tolerance', [('float32', 2e-6), ('float64', 1e-13)])
@pytest.mark.parametrize('name', sorted(KERNELS))
def test_point_values_match_the_exact_table(name, precision, tolerance):
    """Shape and slope at rational q, across knots and outside the support (q = r/h)."""
    p = terms.point(precision, name)
    kern = KERNELS[name]
    q = wp.array([float(x) for x in SAMPLES], dtype=p.real, device='cpu')
    shape, slope = wp.zeros_like(q), wp.zeros_like(q)
    wp.launch(_point_kernel(p), len(SAMPLES), inputs=[q, shape, slope], device='cpu')
    exact_shape = np.array([float(kern.shape(x)) for x in SAMPLES])
    exact_slope = np.array([float(_exact_slope(kern, x)) for x in SAMPLES])
    scale = max(1.0, float(np.abs(exact_slope).max()))
    np.testing.assert_allclose(shape.numpy(), exact_shape, rtol=0, atol=tolerance*scale)
    np.testing.assert_allclose(slope.numpy(), exact_slope, rtol=0, atol=tolerance*scale)
    assert float(p.normalization) == pytest.approx(float(kern.c2_pi)/np.pi, rel=tolerance)


@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('name', sorted(KERNELS))
def test_point_values_near_the_centre_and_far_outside(name, precision):
    """Relative slope accuracy at q = 2^-26 and exact zeros at q = 1e20."""
    p = terms.point(precision, name)
    kern = KERNELS[name]
    tiny = F(1, 2**26)
    q = wp.array([float(tiny), 1e20], dtype=p.real, device='cpu')
    shape, slope = wp.zeros_like(q), wp.zeros_like(q)
    wp.launch(_point_kernel(p), 2, inputs=[q, shape, slope], device='cpu')
    expected = float(_exact_slope(kern, tiny))
    rtol = 1e-5 if precision == 'float32' else 1e-12
    if expected:
        assert slope.numpy()[0] == pytest.approx(expected, rel=rtol)
    else:
        assert abs(slope.numpy()[0]) <= rtol
    assert shape.numpy()[1] == 0 and slope.numpy()[1] == 0


def _triangle_kernel(t):
    real, vec = t.real, t.vec

    @wp.kernel(module='unique', enable_backward=False)
    def evaluate(v: wp.array2d(dtype=real), x: wp.array2d(dtype=real), h: wp.array(dtype=real),
                 out: wp.array2d(dtype=real)):
        i = wp.tid()
        a, b, c = vec(v[0, 0], v[0, 1]), vec(v[1, 0], v[1, 1]), vec(v[2, 0], v[2, 1])
        q = vec(x[i, 0], x[i, 1])
        out[i, 0] = t.integral(a, b, c, q, h[i])
        g = t.gradient(a, b, c, q, h[i])
        out[i, 1] = g[0]
        out[i, 2] = g[1]
    return evaluate


@pytest.mark.parametrize('kernel', terms.TRIANGLE_KERNELS)
@pytest.mark.parametrize('precision,tolerance', [('float32', 1e-5), ('float64', 1e-10)])
def test_triangle_occupancy_and_gradient_match_the_edge_reference(kernel, precision, tolerance):
    """Occupancy and gradient (1/m) of a triangle for supports of 0.5 m and 0.3 m."""
    from oracles import core

    t = terms.triangle(precision, kernel)
    triangle = [[0., 0.], [2., 0.], [0., 2.]]
    points, supports = [[.125, .185], [.9, .05]], [.5, .3]
    v = wp.array(triangle, dtype=t.real, device='cpu')
    x = wp.array(points, dtype=t.real, device='cpu')
    h = wp.array(supports, dtype=t.real, device='cpu')
    out = wp.zeros((2, 3), dtype=t.real, device='cpu')
    wp.launch(_triangle_kernel(t), 2, inputs=[v, x, h, out], device='cpu')
    # Reference on the same representable inputs.
    tri = v.numpy().astype(float).tolist()
    for i, (point, radius) in enumerate(zip(x.numpy().astype(float).tolist(), h.numpy().astype(float).tolist())):
        expected = [core.value(tri, point, kernel, radius), *core.gradient(tri, point, kernel, radius)]
        np.testing.assert_allclose(out.numpy()[i], np.asarray(expected, dtype=float), rtol=tolerance, atol=0)


def test_triangle_terms_reject_kernels_without_a_full_term_set():
    with pytest.raises(NotImplementedError, match='generic integrals'):
        terms.triangle('float64', 'cubic')


def _group_kernel(h, lanes):
    real = getattr(wp, 'float32')

    @wp.kernel(module='unique', enable_backward=False)
    def reduce(out: wp.array(dtype=real)):
        i = wp.tid()
        total = h.group_sum(real(1.), real(0.))
        if i % lanes == 0:
            out[i // lanes] = total
    return reduce


@pytest.mark.parametrize('lanes', [4, 8, 32])
def test_lane_groups_need_a_cuda_device(lanes):
    with pytest.raises(ValueError, match='CUDA'):
        terms.sums('float32', lanes)
    with pytest.raises(ValueError, match='CUDA'):
        terms.sums('float32', lanes, device='cpu')


@pytest.mark.parametrize('lanes', [2, 16, 64, 1.0, True, 4.0])
def test_lane_groups_are_one_four_eight_or_a_warp(lanes):
    terms.sums('float32', 1, device='cpu')  # a cached integer call must not admit equal keys
    with pytest.raises(ValueError):
        terms.sums('float32', lanes, device='cuda:0' if wp.is_cuda_available() else 'cpu')


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('lanes', [4, 8, 32])
def test_cuda_lane_groups_sum_their_own_lanes(lanes):
    h = terms.sums('float32', lanes, device='cuda:0')
    out = wp.zeros(64 // lanes, dtype=wp.float32, device='cuda:0')
    wp.launch(_group_kernel(h, lanes), 64, inputs=[out], device='cuda:0', block_dim=64)
    np.testing.assert_array_equal(out.numpy(), np.full(64 // lanes, lanes, dtype=np.float32))
