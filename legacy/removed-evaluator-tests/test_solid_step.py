"""Simulation-stage caches agree with frozen solid flux evaluation."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge.backends.warp import SolidEvaluator
from test_device_adjacency import inputs

DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('precision,tol', [('float64', 1e-10), ('float32', 1e-5)])
@pytest.mark.parametrize('kernel', ['w2', 'w4'])
def test_moving_cache_and_repeated_pressure_contractions(device, d, precision, tol, kernel):
    v = np.vstack([np.zeros(d), np.eye(d)])
    e = SolidEvaluator(np.array([v, v+2]), device=device, kernel=kernel, precision=precision, bundle='lean')
    s = e.simulation(4, 256, periods=(4.,)*d)
    q = np.array([np.full(d, .25), np.full(d, 2.125), np.full(d, 30.), np.zeros(d)])
    h = np.array([.6, 1.2, .5, 1.])
    aggregate_pointer = s.aggregate.ptr
    rng = np.random.default_rng(639)
    for motion in (0., .1):
        x, r = inputs(q+motion, h, device, precision)
        s.update(x, r)
        assert s.check() > 0
        expected = e.prepare(x.numpy(), r.numpy(), periods=(4.,)*d).evaluate().aggregate.numpy()
        np.testing.assert_allclose(s.aggregate.numpy(), expected, atol=tol, rtol=tol)
        assert s.aggregate.ptr == aggregate_pointer
        cached = s.aggregate.numpy().copy()
        for iteration in range(3):
            coefficient = rng.normal(size=len(q))
            gradient = rng.normal(size=q.shape)
            c = wp.array(coefficient, dtype=e.api.real, device=device)
            g = wp.array(gradient, dtype=s.vector, device=device)
            result = s.contract(c, g).numpy()
            matrix = np.zeros((d, d, len(q)))
            index = 1+d
            for a in range(d):
                for b in range(a, d):
                    matrix[a, b] = matrix[b, a] = cached[index]
                    index += 1
            target = c.numpy()[:, None]*cached[1:1+d].T + np.einsum('abn,nb->na', matrix, g.numpy())
            np.testing.assert_allclose(result, target, atol=tol, rtol=tol)
            np.testing.assert_array_equal(s.aggregate.numpy(), cached)
        np.testing.assert_allclose(s.contract(c).numpy(), c.numpy()[:, None]*cached[1:1+d].T, atol=tol, rtol=tol)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('precision,tol', [('float64', 1e-10), ('float32', 1e-5)])
@pytest.mark.parametrize('bundle', ['density', 'pressure', 'wcsph', 'wcsph_extended'])
def test_bundle_channels_and_fail_closed_overflow_recover(device, d, precision, tol, bundle):
    v = np.array([np.vstack([np.zeros(d), np.eye(d)])])
    e = SolidEvaluator(v, device=device, bundle=bundle, precision=precision)
    s = e.simulation(2, 1)
    x, r = inputs(np.array([np.full(d, .2), np.full(d, 20.)]), np.ones(2), device, precision)
    s.update(x, r)
    expected = e.prepare(x.numpy(), r.numpy()).evaluate().aggregate.numpy()
    np.testing.assert_allclose(s.aggregate.numpy(), expected, atol=tol, rtol=tol)
    wp.copy(x, wp.array(np.array([np.full(d, .2), np.full(d, .3)]), dtype=s.vector, device=device))
    s.update(x, r)
    with pytest.raises(OverflowError):s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    c = wp.ones(2, dtype=e.api.real, device=device)
    if bundle == 'density':
        with pytest.raises(ValueError):s.contract(c)
    else:
        np.testing.assert_array_equal(s.contract(c).numpy(), 0)
    wp.copy(x, wp.array(np.array([np.full(d, .2), np.full(d, 20.)]), dtype=s.vector, device=device))
    s.update(x, r)
    assert s.check() == 1
    np.testing.assert_allclose(s.aggregate.numpy(), expected, atol=tol, rtol=tol)
    if bundle == 'pressure':
        with pytest.raises(ValueError):s.contract(c, wp.zeros(2, dtype=s.vector, device=device))
    empty = e.simulation(0, 0).update(*inputs(np.empty((0, d)), np.empty(0), device, precision))
    assert empty.check() == 0 and empty.aggregate.shape == (e.api.channels, 0)
    with pytest.raises(RuntimeError):e.simulation(2, 2).contract(c)
    # Adding simulation workspaces must preserve the selected frozen-batch search.
    assert e.search is None
    assert e.simulation(1, 1).adjacency.search is s.adjacency.search


@pytest.mark.parametrize('device', DEVICES)
def test_empty_mesh_and_invalid_input_clear_previous_moments(device):
    x, h = inputs(np.array([[.2, .2]]), np.ones(1), device)
    empty = SolidEvaluator(np.empty((0, 3, 2)), device=device, bundle='lean').simulation(1, 0)
    empty.update(x, h)
    assert empty.check() == 0
    np.testing.assert_array_equal(empty.aggregate.numpy(), 0)
    s = SolidEvaluator([[[0, 0], [1, 0], [0, 1]]], device=device, bundle='lean').simulation(1, 2)
    s.update(x, h)
    assert s.aggregate.numpy()[0, 0] > 0
    h.fill_(float('nan'))
    s.update(x, h)
    with pytest.raises(ValueError, match='finite positions'):s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    np.testing.assert_array_equal(s.contract(wp.ones(1, dtype=wp.float64, device=device)).numpy(), 0)


@pytest.mark.parametrize('device', DEVICES)
def test_hot_path_no_readback_allocation_or_repeated_flux(device, monkeypatch):
    v = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
    e = SolidEvaluator(v, device=device, bundle='lean')
    s = e.simulation(1, 4)
    x, r = inputs(np.array([[.2, .2]]), np.ones(1), device)
    c = wp.ones(1, dtype=wp.float64, device=device)
    s.update(x, r);s.contract(c)  # compile/warm up
    def forbidden(*args, **kwargs):raise AssertionError('unexpected allocation/readback')
    with monkeypatch.context() as m:
        m.setattr(wp.array, 'numpy', forbidden)
        m.setattr(wp, 'empty', forbidden)
        m.setattr(wp, 'zeros', forbidden)
        s.update(x, r)
        s.contract(c)
    cached = s.aggregate.numpy().copy()
    with monkeypatch.context() as m:
        m.setattr(s.adjacency, 'update', forbidden)
        m.setattr(s, '_evaluate', None)
        m.setattr(s, '_assemble', None)
        s.contract(c)
    np.testing.assert_array_equal(s.aggregate.numpy(), cached)


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA graph replay needs CUDA')
def test_capture_replay_uses_moved_particles_and_overflow_status():
    v = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
    s = SolidEvaluator(v, device='cuda:0', bundle='lean').simulation(2, 1)
    x, r = inputs(np.array([[.2, .2], [20., 20.]]), np.ones(2), 'cuda:0')
    c = wp.ones(2, dtype=wp.float64, device='cuda:0')
    s.update(x, r);s.contract(c)
    expected = s.aggregate.numpy().copy()
    with wp.ScopedCapture(device='cuda:0') as capture:
        s.update(x, r)
        s.contract(c)
    x.fill_(wp.vec2d(.2))
    wp.capture_launch(capture.graph)
    with pytest.raises(OverflowError):s.check()
    np.testing.assert_array_equal(s.aggregate.numpy(), 0)
    np.testing.assert_array_equal(s.contraction.numpy(), 0)
    wp.copy(x, wp.array([[.2, .2], [20., 20.]], dtype=wp.vec2d, device='cuda:0'))
    wp.capture_launch(capture.graph)
    assert s.check() == 1
    np.testing.assert_array_equal(s.aggregate.numpy(), expected)
