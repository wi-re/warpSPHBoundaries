"""Typed ownership gates for the shared bounded resident preparation path.

Host geometry/material constructors are deliberately outside this slice. Their
remaining violations and the missing sparse search still block F1/F2 acceptance.
"""
from importlib import import_module

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import (
    Geometry, Evaluator, Request, PolynomialField, FieldEvaluator,
    ResistanceMaterial, AffineResistanceMaterial,
)

DEVICES = ['cpu'] + (['cuda:0'] if wp.is_cuda_available() else [])


def reject(*args, **kwargs):
    raise AssertionError('host numerical operation, readback, synchronization or allocation')


class BlockHostNumerics:
    def __getattr__(self, name):
        reject()


def block_host(patch):
    for name in ('evaluate', 'fields', 'geometry', 'domain', 'field_plan', 'material_plan', 'material', 'affine'):
        patch.setattr(import_module('warpSPHBoundaries.fluxbridge.' + name), 'np', BlockHostNumerics())
    patch.setattr(wp.array, 'numpy', reject)
    patch.setattr(wp, 'synchronize', reject)
    patch.setattr(wp, 'synchronize_device', reject)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', [('float32', 1e-5), ('float64', 1e-10)])
@pytest.mark.parametrize('kind', ['moments', 'field', 'point', 'affine'])
def test_resident_preparation_ownership_and_host_boundary(device, precision, budget, kind, monkeypatch):
    geo = Geometry([[[0., 0.], [2., 0.], [0., 2.]], [[2., 0.], [2., 2.], [0., 2.]]], 2)
    if kind == 'moments':
        owner = Evaluator(geo, [Request((0, 0)), Request((1, 0), (0,))], precision=precision, device=device)
    elif kind == 'field':
        field = PolynomialField(geo, [{(0, 0): [1., 2.], (3, 0): [.3, -.2]}, {(0, 0): [-2., 3.]}])
        owner = FieldEvaluator(field, precision=precision, device=device)
    else:
        model = AffineResistanceMaterial if kind == 'affine' else ResistanceMaterial
        owner = model(geo, [[np.diag([2., 3.])], [np.diag([1., 4.])]],
                      np.array([[[.1, .2], [.3, .4], [.2, .1]], [[.2, .3], [.1, .5], [.3, .2]]])).compile(precision=precision, device=device)
    ev = owner if kind == 'moments' else owner.evaluator if kind == 'field' else owner.evaluator.evaluator
    q = np.array([[.2, .3], [3., 3.], [1.7, 1.8]])
    h = [1., .7, .8]
    x = wp.array(np.pad(q, ((0, 0), (0, 1))) - ev.coordinate_origin, dtype=ev.api.vec, device=device)
    supports = wp.array(h, dtype=ev.api.real, device=device)
    velocity = wp.array([[.3, -.4], [.1, .2], [.5, -.1]], dtype=ev.api.real, device=device)
    masses = wp.array([.7, .4, .5], dtype=ev.api.real, device=device)
    gradient = wp.array([[[.1, .2], [-.1, .3]]] * 3, dtype=ev.api.real, device=device)
    reference = owner.prepare(q, h, exhaustive=True)
    if kind in ('moments', 'field'):
        reference.launch()
        expected = [reference.values.numpy()]
    else:
        arrays = reference.apply_device(velocity, masses, gradient) if kind == 'affine' else reference.apply_device(velocity, masses)
        expected = [a.numpy() for a in arrays]
    # Warm compilation before blocking application host dependencies.
    warm = owner.prepare_device(x, supports, pair_capacity=6)
    field_batch = warm if kind in ('moments', 'field') else warm.batch
    if kind == 'field':
        transpose = wp.empty_like(owner.coefficients)
        field_batch.launch(); field_batch.transpose_device(velocity, masses, transpose)
    with monkeypatch.context() as patch:
        block_host(patch)
        batch = owner.prepare_device(x, supports, pair_capacity=6)
        # Source mutation must not alter an owned preparation snapshot.
        x.fill_(ev.api.vec(9., 9., 0.)); supports.fill_(.2)
        if kind in ('moments', 'field'):
            outputs = [batch.launch()]
        else:
            outputs = batch.apply_device(velocity, masses, gradient) if kind == 'affine' else batch.apply_device(velocity, masses)
    fb = batch if kind in ('moments', 'field') else batch.batch
    assert fb.queries is fb.q and fb.supports is fb.h
    assert fb.q.ptr != x.ptr and fb.h.ptr != supports.ptr
    np.testing.assert_array_equal(fb.pq.numpy(), [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(fb.pe.numpy(), [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(fb.offsets.numpy(), [0, 2, 4, 6])
    if kind != 'moments':
        np.testing.assert_array_equal(fb.reverse.numpy(), [0, 2, 4, 1, 3, 5])
        np.testing.assert_array_equal(fb.reverse_offsets.numpy(), [0, 3, 6])
    for actual, wanted in zip(outputs, expected):
        np.testing.assert_allclose(actual.numpy(), wanted, atol=budget, rtol=budget)
    # Changed inputs + physical transpose/actions reuse allocations and addresses.
    addresses = [a.ptr for a in (fb.q, fb.h, fb.work, fb.pairs, fb.values, fb.pq, fb.pe, fb.offsets)]
    with monkeypatch.context() as patch:
        block_host(patch)
        patch.setattr(ev.device.get_allocator(), 'allocate', reject)
        batch.update_device(x, supports)
        if kind in ('moments', 'field'):
            batch.launch()
            if kind == 'field': batch.transpose_device(velocity, masses, transpose)
        elif kind == 'affine': batch.apply_device(velocity, masses, gradient)
        else: batch.apply_device(velocity, masses)
    assert addresses == [a.ptr for a in (fb.q, fb.h, fb.work, fb.pairs, fb.values, fb.pq, fb.pe, fb.offsets)]
    np.testing.assert_allclose(fb.values.numpy(), 0., atol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_reject_mismatch_before_allocation_or_mutation(device, precision, monkeypatch):
    geo = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], 2)
    owner = AffineResistanceMaterial(geo, [[np.eye(2)]], np.zeros((1, 3, 2))).compile(precision=precision, device=device)
    ev = owner.evaluator.evaluator
    real, vec = ev.api.real, ev.api.vec
    other = wp.float64 if real == wp.float32 else wp.float32
    x = wp.array([[.2, .2, 0.]], dtype=vec, device=device)
    h = wp.ones(1, dtype=real, device=device)
    batch = owner.prepare_device(x, h, pair_capacity=1)
    u = wp.ones((1, 2), dtype=real, device=device)
    m = wp.ones(1, dtype=real, device=device)
    L = wp.zeros((1, 2, 2), dtype=real, device=device)
    wrong_h = wp.ones(1, dtype=other, device=device)
    wrong_L = wp.zeros((1, 2, 2), dtype=other, device=device)
    strided_x = wp.empty(2, dtype=vec, device=device)[::2]
    strided_u = wp.empty((1, 4), dtype=real, device=device)[:, ::2]
    bad_device = wp.ones(1, dtype=real, device='cpu') if ev.device.is_cuda else None
    with monkeypatch.context() as patch:
        patch.setattr(wp, 'launch', reject)
        patch.setattr(ev.device.get_allocator(), 'allocate', reject)
        for query, radius in ((x, wrong_h), (strided_x, h)):
            with pytest.raises(ValueError, match='contiguous Warp'):
                owner.prepare_device(query, radius, pair_capacity=1)
        for query, radius in ((x, wrong_h), (strided_x, h)):
            with pytest.raises(ValueError, match='contiguous Warp'): batch.update_device(query, radius)
        for velocity, mass, grad in ((strided_u, m, L), (u, wrong_h, L), (u, m, wrong_L)):
            with pytest.raises(ValueError, match='contiguous Warp'): batch.apply_device(velocity, mass, grad)
        if bad_device is not None:
            with pytest.raises(ValueError, match='contiguous Warp'): batch.apply_device(u, bad_device, L)
        with pytest.raises(OverflowError, match='need 1 pairs'): owner.prepare_device(x, h, pair_capacity=0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,bad_height', [('float32', 1e-5), ('float64', 1e-9)])
@pytest.mark.parametrize('clockwise', [False, True])
def test_device_condition_guard_and_row_local_invalidity(device, precision, bad_height, clockwise):
    for height, invalid in ((bad_height, True), (.1, False)):
        vertices = [[0., 0.], [1., 0.], [0., height]]
        if clockwise: vertices = [vertices[0], vertices[2], vertices[1]]
        ev = Evaluator(Geometry([vertices], 2), [Request((0, 0))], precision=precision, device=device)
        x = wp.array([[.1, .1, 0.], [.2, .2, 0.]], dtype=ev.api.vec, device=device)
        h = wp.array([1., -1.], dtype=ev.api.real, device=device)
        batch = ev.prepare_device(x, h, pair_capacity=2)
        batch.launch()
        with pytest.raises(ValueError, match='invalid device'): batch.check()
        values = batch.numpy()
        assert np.isnan(values[1]).all()
        assert np.isnan(values[0]).all() if invalid else np.isfinite(values[0]).all()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('elements,queries', [(0, 3), (1, 0)])
def test_empty_device_layouts(device, precision, elements, queries):
    ev = Evaluator(Geometry([[[0., 0.], [1., 0.], [0., 1.]]] * elements, 2), [Request((0, 0))], precision=precision, device=device)
    x = wp.zeros(queries, dtype=ev.api.vec, device=device)
    h = wp.ones(queries, dtype=ev.api.real, device=device)
    b = ev.prepare_device(x, h, pair_capacity=0)
    b.launch(); b.check()
    assert b.values.shape == (queries, 1)
    np.testing.assert_array_equal(b.offsets.numpy(), 0)
    np.testing.assert_array_equal(b.numpy(), 0.)


@pytest.mark.skipif(not wp.is_cuda_available(), reason='CUDA execution unavailable')
@pytest.mark.parametrize('precision,budget', [('float32', 1e-5), ('float64', 1e-10)])
def test_device_prepared_graph_replay(precision, budget):
    owner = AffineResistanceMaterial(Geometry([[[0., 0.], [2., 0.], [0., 2.]]], 2),
                                     [[np.eye(2)]], np.zeros((1, 3, 2))).compile(precision=precision, device='cuda:0')
    ev = owner.evaluator.evaluator
    x = wp.array([[.2, .2, 0.]], dtype=ev.api.vec, device=ev.device)
    h = wp.ones(1, dtype=ev.api.real, device=ev.device)
    u = wp.ones((1, 2), dtype=ev.api.real, device=ev.device)
    m = wp.ones(1, dtype=ev.api.real, device=ev.device)
    L = wp.full((1, 2, 2), .1, dtype=ev.api.real, device=ev.device)
    batch = owner.prepare_device(x, h, pair_capacity=1)
    batch.apply_device(u, m, L)
    with wp.ScopedCapture(device=ev.device) as capture:
        batch.update_device(x, h)
        batch.apply_device(u, m, L)
    x.fill_(ev.api.vec(.3, .1, 0.)); h.fill_(.8)
    wp.capture_launch(capture.graph)
    expected = owner.prepare([[.3, .1]], .8).apply([[1., 1.]], [1.], [[[.1, .1], [.1, .1]]])
    np.testing.assert_allclose(batch.force.numpy(), expected.fluid_force, atol=budget, rtol=budget)
    np.testing.assert_allclose(batch.gradient_load.numpy(), expected.gradient_load, atol=budget, rtol=budget)
