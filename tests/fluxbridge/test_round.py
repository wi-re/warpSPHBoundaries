"""Ordinary-fluid circles/cylinders: independent values and Cartesian identities."""
import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import Request, baseline
from warpSPHBoundaries.fluxbridge.disk import DiskQuadratureEvaluator
from warpSPHBoundaries.fluxbridge.round import CircleEvaluator, CylinderEvaluator, functions

FIXTURES = Path(__file__).parents[1]/'fixtures'
DISKS = json.loads((FIXTURES/'fluxbridge-diskbox-v1.json').read_text())['cases']
CYLINDERS = json.loads((FIXTURES/'fluxbridge-cylinder-v1.json').read_text())['cases']
DEVICES = ['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
PRECISIONS = [('float64', 1e-10), ('float32', 1e-5), ('float32_compensated', 1e-5)]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', PRECISIONS)
@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6', 'cubic'])
def test_circle_independent_volume_fixtures(device, precision, budget, kernel):
    cases = [c for c in DISKS if c['kind'] == 'disk' and c['kernel'] == kernel]
    ev = CircleEvaluator(kernel=kernel, precision=precision, device=device)
    values = ev.evaluate([c['distance'] for c in cases], [.6, .8], 1.,
                         radii=[c['radius'] for c in cases])
    reference = np.array([c['values'] for c in cases], float)
    error = abs(values-reference)/(1+abs(reference))
    assert np.isfinite(error).all() and error.max() <= budget


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', PRECISIONS)
@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6', 'cubic'])
def test_cylinder_independent_volume_fixtures(device, precision, budget, kernel):
    cases = [c for c in CYLINDERS if c['kernel'] == kernel]
    ev = CylinderEvaluator(kernel=kernel, precision=precision, device=device)
    b = ev.prepare([c['distance'] for c in cases], [1., 0., 0.], 1.,
                   radii=[c['radius'] for c in cases], axes=[0., 0., 1.])
    b.work.fill_(12345.)
    b.launch()
    reference = np.array([c['invariants'] for c in cases])
    error = abs(b.work.numpy()-reference)/(1+abs(reference))
    assert np.isfinite(error).all() and error.max() <= budget
    assert max(c['reference_error_estimate'] for c in cases) < 1e-10
    cols = {r: i for i, r in enumerate(baseline(3))}
    values = b.numpy()
    np.testing.assert_allclose(values[:, cols[Request((0, 0, 1), (2,))]], values[:, 0], atol=budget, rtol=budget)
    np.testing.assert_array_equal(values[:, cols[Request((0, 0, 0), (2, 2))]], 0.)
    # Axial and transverse second moments differ for a partially intersected tube.
    assert abs(reference[9, 9]-reference[9, 2]) > 1e-3


@pytest.mark.parametrize('cls', [CircleEvaluator, CylinderEvaluator])
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,tol', PRECISIONS)
def test_scaling_complement_subsets_centres_and_reuse(cls, device, precision, tol):
    dim = 2 if cls == CircleEvaluator else 3
    n = np.array([.6, .8] if dim == 2 else [.6, .8, 0.])
    kw = {} if dim == 2 else {'axes': [0., 0., 1.]}
    req = baseline(dim)
    d = np.array([-.5, -.2, 0., .2, 1., -2.])
    r = np.array([.5, .5, .5, .5, .5, 2.])
    ev = cls(kernel='w6', precision=precision, device=device)
    b = ev.prepare(d, n, 1., radii=r, **kw)
    b.launch()
    values = b.numpy().copy()
    b.work.fill_(12345.)
    b.launch()
    np.testing.assert_array_equal(values, b.numpy())
    scaled = ev.evaluate(d*2.5, n, 2.5, radii=r*2.5, **kw)
    np.testing.assert_allclose(scaled, values*np.array([2.5**v.scale for v in req]), atol=tol, rtol=tol)
    exterior = cls(kernel='w6', precision=precision, solid='outside', device=device).evaluate(d, n, 1., radii=r, **kw)
    whole = ev.evaluate(-2., n, 1., radii=2., **kw)[0]
    np.testing.assert_allclose(values+exterior, np.broadcast_to(whole, values.shape), atol=tol, rtol=tol)
    np.testing.assert_array_equal(values[-2], 0.)
    subset = [req[-2], req[0], req[4], req[-2]]
    out = cls(subset, kernel='w6', precision=precision, device=device).evaluate(d, n, 1., radii=r, **kw)
    np.testing.assert_allclose(out, values[:, [-2, 0, 4, -2]], atol=tol, rtol=tol)
    assert ev.evaluate([], n, 1., radii=1., **kw).shape == (0, len(req))
    assert cls([], device=device).evaluate(0., n, 1., radii=1., **kw).shape == (1, 0)
    n2 = [1., 0.] if dim == 2 else [1., 0., 0.]
    np.testing.assert_allclose(values[0], ev.evaluate(-.5, n2, 1., radii=.5, **kw)[0], atol=tol, rtol=tol)


@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6', 'cubic'])
@pytest.mark.parametrize('device', DEVICES)
def test_cylinder_rotated_complete_derivatives_and_axis_invariance(kernel, device):
    ev = CylinderEvaluator(kernel=kernel, precision='float64', device=device)
    a = np.array([1., 2., 3.])/np.sqrt(14.)
    x = np.array([.2, -.4, .6])
    requests = baseline(3)
    cols = {r: i for i, r in enumerate(requests)}
    z = (0, 0, 0)

    def value(position, axis=a):
        v = position-np.dot(position, axis)*axis
        rho = np.linalg.norm(v)
        return ev.evaluate(rho-.7, v/rho, 1.3, radii=.7, axes=axis)[0]

    out = value(x)
    np.testing.assert_allclose(value(x+7*a), out, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(value(x, -a), out, atol=1e-11, rtol=1e-11)
    eps = 2e-5
    for j in range(3):
        delta = np.eye(3)[j]*eps
        diff = (value(x+delta)-value(x-delta))/(2*eps)
        np.testing.assert_allclose(diff[0], out[cols[Request(z, (j,))]], atol=2e-8, rtol=2e-7)
        for i in range(3):
            alpha = tuple(int(k == i) for k in range(3))
            expected = out[cols[Request(alpha, (j,))]]-(out[0] if i == j else 0.)
            np.testing.assert_allclose(diff[cols[Request(alpha)]], expected, atol=2e-8, rtol=2e-7)
            np.testing.assert_allclose(diff[cols[Request(z, (i,))]],
                out[cols[Request(z, tuple(sorted((i, j))))]], atol=2e-8, rtol=2e-7)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kernel', ['w2', 'w4', 'w6', 'cubic'])
def test_fixed_rule_refinement_across_scales(device, kernel):
    rng = np.random.default_rng(864)
    r = np.exp(rng.uniform(np.log(.0001), np.log(1e4), 256))
    d = np.maximum(-r, rng.uniform(-1., 1., len(r)))
    d[:128] = np.maximum(-r[:128], rng.choice([-1, 1], 128)*10**rng.uniform(-12, -.1, 128))
    circle = CircleEvaluator(kernel=kernel, precision='float64', device=device)
    ref = DiskQuadratureEvaluator(kernel=kernel, precision='float64', nodes=48, device=device)
    np.testing.assert_allclose(circle.evaluate(d, [1., 0.], 1., radii=r),
                               ref.evaluate(d, [1., 0.], 1., radii=r), atol=1e-10, rtol=1e-10)
    cylinder = CylinderEvaluator(kernel=kernel, precision='float64', device=device)
    high = CylinderEvaluator(kernel=kernel, precision='float64', nodes=64, device=device)
    np.testing.assert_allclose(cylinder.evaluate(d, [1., 0., 0.], 1., radii=r, axes=[0., 0., 1.]),
        high.evaluate(d, [1., 0., 0.], 1., radii=r, axes=[0., 0., 1.]), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,tol', PRECISIONS)
def test_composable_cylinder_consumer(device, precision, tol):
    ev = CylinderEvaluator(precision=precision, device=device)
    api = ev.api
    real, vec, Plan = api.real, api.vec, api.Plan
    element, select = api.element, api.select

    @wp.kernel
    def consumer(plan: Plan, work: wp.array2d(dtype=real), out: wp.array(dtype=real)):
        row = wp.tid()
        element(real(.2), real(.5), real(1.), plan, work, row)
        out[row] = select(work, row, vec(real(1), real(0), real(0)),
                          vec(real(0), real(0), real(1)), 2, 2, 2, 0)

    work = wp.empty((1, 10), dtype=real, device=device)
    out = wp.empty(1, dtype=real, device=device)
    wp.launch(consumer, 1, inputs=[ev.plan, work, out], device=device)
    b = ev.prepare(.2, [1, 0, 0], 1., radii=.5, axes=[0, 0, 1])
    b.launch()
    np.testing.assert_allclose(out.numpy(), b.work.numpy()[:, 9], atol=tol, rtol=tol)


def test_input_contracts():
    for kwargs in ({'nodes': 7}, {'nodes': True}, {'precision': 'mixed'}, {'solid': 'shell'},
                   {'kernel': 'cone'}, {'requests': [Request((3, 0))]},
                   {'requests': [Request((0, 0, 0))]}):
        with pytest.raises(ValueError):
            CircleEvaluator(**kwargs)
    with pytest.raises(ValueError):
        functions('sphere')
    ev = CylinderEvaluator()
    for d, n, a, h, r in [(0, [1, 0, 0], None, 1, 1),
            (0, [1, 0, 0], [1, 0, 0], 1, 1), (0, [1, 0, 0], [0, 0, 2], 1, 1),
            (-2, [1, 0, 0], [0, 0, 1], 1, 1), (0, [1, 1, 0], [0, 0, 1], 1, 1),
            (0, [1, 0, 0], [0, 0, 1], 0, 1), (0, [1, 0, 0], [0, 0, 1], 1, 1e-6),
            (np.nan, [1, 0, 0], [0, 0, 1], 1, 1),
            (0, [1, 0, 0], [0, 0, 1], 1e-30, 1e-30)]:
        with pytest.raises(ValueError):
            ev.prepare(d, n, h, radii=r, axes=a)


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA hardware unavailable')
@pytest.mark.parametrize('cls', [CircleEvaluator, CylinderEvaluator])
def test_cuda_graph(cls):
    kw = {} if cls == CircleEvaluator else {'axes': [0, 0, 1]}
    normal = [1, 0] if cls == CircleEvaluator else [1, 0, 0]
    b = cls(device='cuda:0').prepare([0., .2], normal, 1., radii=.5, **kw)
    b.launch()
    reference = b.numpy().copy()
    with wp.ScopedCapture(device='cuda:0') as capture:
        b.launch()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(b.numpy(), reference)
