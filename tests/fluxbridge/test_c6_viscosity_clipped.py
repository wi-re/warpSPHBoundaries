"""Clipped C6 viscosity in two area triangulations and its directed contour."""
import numpy as np
import pytest

from warpSPHBoundaries.fluxbridge import Evaluator, Request, monomials
from warpSPHBoundaries.validation.power5 import _oracle_samples
from test_polygon_domain import edges, prepare
from test_resident_search import DEVICES, TYPES
from test_triangle_primals import geometry, inputs


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('law', ['viscosity_morris', 'viscosity_alpha'])
def test_c6_viscosity_on_clipped_square(device, precision, budget, law):
    # A resolved overlap at the straight side/corner of the same solid.
    # Both coordinate axes and the original and flipped diagonals are used.
    square = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], dtype=precision)
    queries = np.array([[.3125, .5625], [.5625, .3125], [-.5625, -.3125],
                        [.3125, -.546875], [0., .640625]], dtype=precision)
    supports = np.array([.375, .375, .375, .3125, .375], dtype=precision)
    alphas = (monomials(2, 2) if law == 'viscosity_morris'
              else tuple(alpha for alpha in monomials(2, 4) if sum(alpha) >= 2))
    requests = tuple(Request(alpha, profile=law) for alpha in alphas)
    scale = supports.astype(float)[:, None]**-np.array([r.scale for r in requests])

    def reference(order):
        values = []
        for query, support in zip(queries.astype(float), supports.astype(float)):
            region = tuple(map(tuple, (square.astype(float)-query)/support))
            (x, y), (weight, *_) = _oracle_samples(region, (0., 0.), order, 'w6', law)
            values.append([np.sum(weight*x**a*y**b) for a, b in alphas])
        return np.asarray(values)

    expected = reference(176)
    np.testing.assert_allclose(reference(128), expected, rtol=1e-11, atol=1e-12)

    def check(label, batch):
        batch.launch()
        batch.check()
        error = abs(batch.numpy()*scale-expected)/(1+abs(expected))
        assert error.max() <= budget, (label, precision, law, error)

    polygon, *_ = prepare(edges(square), queries, supports, requests, precision, device, 'w6')
    check('contour', polygon)
    for connectivity in ([[0, 1, 2], [0, 2, 3]], [[3, 1, 0], [3, 2, 1]]):
        mesh = geometry(square[np.asarray(connectivity)], precision, device)
        search, positions, lengths, _ = inputs(mesh, queries, supports)
        batch = Evaluator(mesh, requests, kernel='w6', precision=precision, device=device,
                          search=search).prepare_device(positions, lengths, pair_capacity=2*len(queries))
        assert batch.work_storage.capacity == 0
        check(connectivity, batch)
