"""Moving-particle CSR: conservative selection, stable order and bounded writes."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import Geometry, adjacency
from warpSPHBoundaries.fluxbridge.backends.warp import DeviceSearch

DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])


def inputs(q, h, device, precision='float64'):
    d = q.shape[1]
    real = wp.float32 if precision == 'float32' else wp.float64
    vec = {(2, 'float64'): wp.vec2d, (3, 'float64'): wp.vec3d,
           (2, 'float32'): wp.vec2f, (3, 'float32'): wp.vec3f}[d, precision]
    return wp.array(q, dtype=vec, device=device), wp.array(h, dtype=real, device=device)


def assert_csr(a, ref):
    size = a.check()
    np.testing.assert_array_equal(a.offsets.numpy(), ref.offsets)
    np.testing.assert_array_equal(a.query.numpy()[:size], ref.query)
    np.testing.assert_array_equal(a.element.numpy()[:size], ref.element)
    np.testing.assert_array_equal(a.shift.numpy()[:size, :a.search.dimension], ref.shift)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('d', [2, 3])
@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('periodic', [False, True])
def test_rebuild_matches_host_after_motion_support_changes_and_reordering(device, d, precision, periodic):
    rng = np.random.default_rng(983)
    v = np.vstack([np.zeros(d), np.eye(d)]) * .3
    g = Geometry([v + x for x in rng.uniform(-1, 1, (31, d))], d)
    q = rng.uniform(-2, 2, (23, d))
    periods = (3.,) * d if periodic else None
    a = DeviceSearch(g, device=device).workspace(len(q), 4000, periods=periods, precision=precision)
    pointers = [x.ptr for x in (a.query, a.element, a.shift, a.offsets, a.positions)]
    for iteration in range(3):
        q = q[::-1].copy() + .19
        h = rng.uniform(.1, .9, len(q))
        x, r = inputs(q, h, device, precision)
        # Use the actual representable input coordinates for the reference.
        actual_q, actual_h = x.numpy().astype(float), r.numpy().astype(float)
        a.update(x, r)
        assert_csr(a, adjacency(g, actual_q, actual_h, periods=periods))
        assert pointers == [x.ptr for x in (a.query, a.element, a.shift, a.offsets, a.positions)]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('d', [2, 3])
def test_containment_touching_slivers_large_translation_and_dense_rows(device, d):
    v = np.vstack([np.zeros(d), np.eye(d)])
    for translation in (0., 2.**40):
        # All facets of the first large solid lie outside the small support.
        huge = np.vstack([np.full(d, -10.), np.eye(d) * 60 - 10])
        slim = v.copy()
        slim[-1, -1] = 1e-10 if translation == 0 else .25
        g = Geometry([huge + translation, slim + translation] +
                     [v + translation + j*.0001 for j in range(99)], d)
        q = np.array([np.zeros(d), np.ones(d)*1000]) + translation
        h = np.array([.1, .1])
        a = DeviceSearch(g, device=device).workspace(2, 256)
        a.update(*inputs(q, h, device))
        assert_csr(a, adjacency(g, q, h))
        assert a.offsets.numpy()[1] == 101
    g = Geometry([v], d)
    q = np.zeros((3, d)); q[:, 0] = [-1., -1.-1e-5, 2.]
    a = DeviceSearch(g, device=device).workspace(3, 3).update(*inputs(q, np.ones(3), device))
    assert_csr(a, adjacency(g, q, 1))


@pytest.mark.parametrize('device', DEVICES)
def test_surface_triangles_and_many_periodic_images(device):
    g = Geometry([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], 3, 'surface')
    q = np.array([[.1, .1, .1], [10., -20., 30.]])
    h = np.array([.2, .2])
    assert_csr(DeviceSearch(g, device=device).workspace(2, 8).update(*inputs(q, h, device)), adjacency(g, q, h))
    g = Geometry([[[0, 0], [1, 0], [0, 1]]], 2)
    q = np.array([[.1, .2], [3.1, -4.8]])
    a = DeviceSearch(g, device=device).workspace(2, 1000, periods=(1, 1))
    a.update(*inputs(q, np.full(2, 1.49), device))
    assert_csr(a, adjacency(g, q, 1.49, periods=(1, 1)))


@pytest.mark.parametrize('device', DEVICES)
def test_overflow_invalid_inputs_recovery_and_empty(device):
    g = Geometry([[[0, 0], [1, 0], [0, 1]]]*3, 2)
    search = DeviceSearch(g, device=device)
    a = search.workspace(2, 2)
    a.query.fill_(-7)
    a.element.fill_(-8)
    q = np.array([[.2, .2], [.3, .3]])
    a.update(*inputs(q, np.ones(2), device))
    with pytest.raises(OverflowError, match='needs 6 pairs'):a.check()
    np.testing.assert_array_equal(a.query.numpy(), -7)
    np.testing.assert_array_equal(a.element.numpy(), -8)
    a.update(*inputs(q+100, np.ones(2), device))
    assert a.check() == 0
    for bad in (0., -1., np.inf, np.nan):
        a.update(*inputs(q, np.array([bad, 1.]), device))
        with pytest.raises(ValueError, match='finite positions'):a.check()
    a.update(*inputs(np.full((2, 2), np.nan), np.ones(2), device))
    with pytest.raises(ValueError):a.check()
    a.update(*inputs(q+100, np.ones(2), device))
    assert a.check() == 0
    empty = search.workspace(0, 0).update(*inputs(np.empty((0, 2)), np.empty(0), device))
    assert empty.check() == 0
    empty_mesh = DeviceSearch(Geometry([], 3), device=device).workspace(2, 0)
    empty_mesh.update(*inputs(np.zeros((2, 3)), np.ones(2), device))
    assert empty_mesh.check() == 0
    np.testing.assert_array_equal(empty_mesh.offsets.numpy(), [0, 0, 0])
    zero_capacity = search.workspace(2, 0).update(*inputs(q, np.ones(2), device))
    with pytest.raises(OverflowError):zero_capacity.check()
    periodic = search.workspace(2, 10, periods=(1., 1.))
    periodic.update(*inputs(q, np.full(2, 100.), device))
    with pytest.raises(ValueError, match='4096'):periodic.check()
    periodic.update(*inputs(q+1e20, np.ones(2), device))
    with pytest.raises(ValueError, match='integer'):periodic.check()
    with pytest.raises(ValueError):search.workspace(2, -1)
    with pytest.raises(ValueError):search.workspace(2, 1, periods=(-1, 0))
    with pytest.raises(ValueError):search.workspace(2, 1, precision='bad')
    with pytest.raises(ValueError):a.update(*inputs(q, np.ones(2), device, 'float32'))
    with pytest.raises(RuntimeError):search.workspace(2, 2).check()
    g.revision = 'changed'
    with pytest.raises(ValueError, match='stale'):a.update(*inputs(q, np.ones(2), device))
