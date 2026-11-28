"""Exterior circular moments with a direct occupied-shell validation oracle."""

import numpy as np
import pytest

from test_disc_frontend import inputs
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator, Request
from warpSPHBoundaries.validation.disc_gradient import nodes
from warpSPHBoundaries.validation.disc_weighted import _kernel_slope, higher_profile


MASS = Request((0, 0))
AREA = Request((0, 0), profile='support')
LINEAR = ((1, 0), (0, 1))
QUADRATIC = ((2, 0), (1, 1), (0, 2))
ORDINARY = (MASS, AREA) + tuple(Request((0, 0), (j,)) for j in range(2)) + tuple(
    Request((0, 0), derivative) for derivative in ((0, 0), (0, 1), (1, 1))) + tuple(
    Request(power, derivative) for power in LINEAR for derivative in ((), (0,), (1,)))
WALL_PROFILES = tuple(Request((0, 0), (j,), 'cone') for j in range(2)) + tuple(
    Request(power, profile='viscosity_morris') for power in ((0, 0), *LINEAR, *QUADRATIC)) + tuple(
    Request(power, profile='viscosity_alpha') for power in QUADRATIC)
POWER5 = (Request((0, 0), profile='kernel_power5'),) + tuple(
    Request((0, 0), derivative, 'kernel_power5') for derivative in ((0,), (1,), (0, 0), (0, 1), (1, 1))) + tuple(
    Request(power, derivative, 'kernel_power5') for power in LINEAR for derivative in ((), (0,), (1,)))


def exterior_shells(center, radius, query, support, kernel, requests, order=96):
    """Integrate directly outside the cavity, in unit-support coordinates."""
    delta = (query.astype(float)-center.astype(float))/float(support)
    distance, r = np.linalg.norm(delta), float(radius)/float(support)
    axis = delta/distance if distance else np.array([1., 0.])
    tangent = axis[::-1]*[-1., 1.]
    radial, radial_weight = nodes(order)
    angular, angular_weight = nodes(40)
    angle = np.pi/4*(radial+1.)
    breakpoints = sorted({0., 1., .5, np.clip(abs(distance-r), 0., 1.), np.clip(distance+r, 0., 1.)})
    answer = np.zeros(len(requests))
    for a, b in zip(breakpoints, breakpoints[1:]):
        rho = a+(b-a)*np.sin(angle)**2
        dr = np.pi/4*(b-a)*np.sin(2.*angle)*radial_weight
        if (a+b)/2.+distance <= r:
            continue
        if not distance or (a+b)/2. >= r+distance or (a+b)/2. <= distance-r:
            half_angle = np.full_like(rho, np.pi)
        else:
            cosine = ((r-distance)*(r+distance)-rho**2)/(2.*distance*rho)
            half_angle = np.arccos(np.clip(cosine, -1., 1.))
        theta = half_angle[:, None]*angular
        direction = np.cos(theta)[..., None]*axis + np.sin(theta)[..., None]*tangent
        offsets = rho[:, None, None]*direction
        weights = (dr*rho*half_angle)[:, None]*angular_weight
        value = higher_profile(rho, kernel)
        slope, curvature = _kernel_slope(rho, kernel)
        for j, term in enumerate(requests):
            if term.profile == 'support':
                profile = 1.
            elif term.profile == 'cone':
                profile = (3./np.pi)*direction[..., term.derivative[0]]
            elif term.profile == 'viscosity_morris':
                profile = (slope*rho**2/(rho**2+.0025))[:, None]
            elif term.profile == 'viscosity_alpha':
                profile = (slope/rho**2)[:, None]
            else:
                if term.profile == 'kernel_power5':
                    f, s, c = value**5, 5.*value**4*slope, 5.*value**4*curvature+20.*value**3*rho*slope**2
                else:
                    f, s, c = value, slope, curvature
                if not term.derivative:
                    profile = f[:, None]
                elif len(term.derivative) == 1:
                    profile = -(s*rho)[:, None]*direction[..., term.derivative[0]]
                else:
                    x, y = term.derivative
                    profile = (c*rho)[:, None]*direction[..., x]*direction[..., y]
                    if x == y:
                        profile += s[:, None]
            px, py = term.alpha
            answer[j] += np.sum(weights*profile*offsets[..., 0]**px*offsets[..., 1]**py)
    return answer


def geometry_cases(precision, *, small=False):
    center = np.array([.1875, -.125], dtype=precision)
    radius = np.asarray(.25, dtype=precision)
    unit = np.array([15./17., 8./17.])
    # Signed distance in support lengths, with resolved caps on both sides.
    cases = ((4., -1.5), (4., -.98), (4., -.8), (4., -.375), (4., -.1), (4., 0.), (4., .125),
             (4., .7), (4., 1.5), (1., -.98), (1.0625, -.96), (16., -.5), (32., -2.), (32., 2.))
    if small:
        cases = cases[:-2] + ((.99, -.985), (.99, -.96)) + cases[-2:]
    supports = np.asarray([radius/ratio for ratio, _ in cases], dtype=precision)
    positions = np.asarray([center+(radius+gap*h)*unit for (_, gap), h in zip(cases, supports)], dtype=precision)
    return center, radius, np.vstack((positions, center)), np.r_[supports, radius/.95].astype(precision)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ('w2', 'w4', 'w6', 'cubic'))
def test_exterior_disc_moments(device, precision, budget, kernel, monkeypatch):
    center, radius, positions, support = geometry_cases(precision, small=True)
    geometry, search, _, _, _, queries, h = inputs([center], [radius], positions, support,
                                                   precision, device, solid='outside')
    requests = ORDINARY + WALL_PROFILES
    action = Evaluator(geometry, requests, kernel=kernel, precision=precision, device=device, search=search)
    batch = action.prepare_device(queries, h, pair_capacity=len(queries))
    batch.launch()
    batch.check()
    with monkeypatch.context() as patch:
        block(patch, geometry.device, True)
        batch.launch()
    batch.check()
    assert not batch.work.capacity and not batch.pairs.capacity

    scales = support.astype(float)[:, None]**[request.scale for request in requests]
    actual = batch.numpy()/scales
    exact = np.array([exterior_shells(center, radius, q, z, kernel, requests) for q, z in zip(positions, support)])
    np.testing.assert_allclose(actual, exact, atol=budget, rtol=budget)
    np.testing.assert_array_equal(actual[[0, -3]], 0.)
    np.testing.assert_array_equal(actual[[8, -2], 0], 1.)
    cap_rows = [1, 2, 9, 10, 12, 13, -1]
    np.testing.assert_allclose(actual[cap_rows, 0], exact[cap_rows, 0], atol=0., rtol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ('w2', 'w4', 'w6', 'cubic'))
def test_exterior_disc_power5(device, precision, budget, kernel):
    center, radius, positions, support = geometry_cases(precision)
    geometry, search, _, _, _, queries, h = inputs([center], [radius], positions, support,
                                                   precision, device, solid='outside')
    action = Evaluator(geometry, POWER5, kernel=kernel, precision=precision, device=device, search=search)
    batch = action.prepare_device(queries, h, pair_capacity=len(queries))
    batch.launch()
    batch.check()
    scales = support.astype(float)[:, None]**[request.scale for request in POWER5]
    actual = batch.numpy()/scales
    exact = np.array([exterior_shells(center, radius, q, z, kernel, POWER5) for q, z in zip(positions, support)])
    np.testing.assert_allclose(actual, exact, atol=budget, rtol=budget)
    np.testing.assert_array_equal(actual[[0, -3]], 0.)
