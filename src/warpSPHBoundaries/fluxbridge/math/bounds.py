"""Typed bounds and periodic chart selection for element searches."""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.math.wp_distance import moduloDistanceComponent
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import point_t


@wp.func
def valid_domain(domain: domainData) -> bool:
    for axis in range(domain.dim):
        if wp.isnan(domain.domainMin[axis]) or wp.isnan(domain.domainMax[axis]):
            return False
        if domain.periodicity[axis]:
            length = domain.domainMax[axis] - domain.domainMin[axis]
            if not wp.isfinite(length) or length <= scalar_t(0):
                return False
    return True


@wp.func
def query_in_element_image(query: point_t, lower: point_t, upper: point_t,
                           domain: domainData) -> point_t:
    """Return the query in the element's continuous world-space chart."""
    centre = lower + (upper - lower) * scalar_t(0.5)
    result = query
    for axis in range(wp.static(len(query))):
        local = moduloDistanceComponent(query[axis], centre[axis], domain.periodicity[axis],
                                        domain.domainMin[axis], domain.domainMax[axis])
        if local != query[axis] - centre[axis]:
            result[axis] = centre[axis] + local
    return result


@wp.func
def point_bounds(points: wp.array2d(dtype=point_t), row: int):
    lower = points[row, 0]
    upper = lower
    for vertex in range(1, points.shape[1]):
        lower = wp.min(lower, points[row, vertex])
        upper = wp.max(upper, points[row, vertex])
    return lower, upper


@wp.func
def radius_at(radii: wp.array(dtype=scalar_t), row: int) -> scalar_t:
    """An empty radius array represents unexpanded point bounds."""
    if radii.shape[0] != 0:
        return radii[row]
    return scalar_t(0)


@wp.func
def valid_bounds(lower: point_t, upper: point_t, radius: scalar_t, domain: domainData) -> bool:
    for axis in range(domain.dim):
        if not wp.isfinite(lower[axis]) or not wp.isfinite(upper[axis]):
            return False
        if domain.periodicity[axis]:
            extent = upper[axis] - lower[axis] + scalar_t(2) * radius
            if extent > (domain.domainMax[axis] - domain.domainMin[axis]) * scalar_t(0.5):
                return False
    return True


@wp.func
def bounds_distance_sq(query: point_t, lower: point_t, upper: point_t) -> scalar_t:
    zero = type(query)(scalar_t(0))
    displacement = wp.max(wp.max(lower - query, query - upper), zero)
    return wp.dot(displacement, displacement)


@wp.func
def segment_contact_offset(query: point_t, start: point_t, end: point_t) -> point_t:
    """Displacement from the query to the closest point on the closed segment."""
    edge = end - start
    delta = query - start
    length_sq = wp.dot(edge, edge)
    if length_sq > scalar_t(0):
        fraction = wp.clamp(wp.dot(delta, edge) / length_sq, scalar_t(0), scalar_t(1))
        delta = delta - fraction * edge
    return -delta


@wp.func
def segment_distance_sq(query: point_t, start: point_t, end: point_t) -> scalar_t:
    delta = segment_contact_offset(query, start, end)
    return wp.dot(delta, delta)
