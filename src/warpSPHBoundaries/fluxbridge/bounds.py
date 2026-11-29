"""Typed bounds and periodic chart selection for element searches."""

import warp as wp
from warpSPHCore.math.wp_distance import moduloDistanceComponent
from warpSPHCore.wp_type_config import scalar_t

vec2 = wp.types.vector(length=2, dtype=scalar_t)


@wp.struct
class SearchDomain:
    lower: wp.array(dtype=scalar_t)
    upper: wp.array(dtype=scalar_t)
    periodic: wp.array(dtype=wp.bool)


@wp.func
def valid_domain(domain: SearchDomain) -> bool:
    for axis in range(2):
        if wp.isnan(domain.lower[axis]) or wp.isnan(domain.upper[axis]):
            return False
        if domain.periodic[axis]:
            length = domain.upper[axis] - domain.lower[axis]
            if not wp.isfinite(length) or length <= scalar_t(0):
                return False
    return True


@wp.func
def minimum_delta(first: vec2, second: vec2, domain: SearchDomain) -> vec2:
    return vec2(
        moduloDistanceComponent(first[0], second[0], domain.periodic[0],
                                domain.lower[0], domain.upper[0]),
        moduloDistanceComponent(first[1], second[1], domain.periodic[1],
                                domain.lower[1], domain.upper[1]),
    )


@wp.func
def query_in_element_image(query: vec2, lower: vec2, upper: vec2,
                           domain: SearchDomain) -> vec2:
    """Return the query in the element's continuous world-space chart."""
    centre = lower + (upper - lower) * scalar_t(0.5)
    local = minimum_delta(query, centre, domain)
    original = query - centre
    result = query
    for axis in range(2):
        if local[axis] != original[axis]:
            result[axis] = centre[axis] + local[axis]
    return result


@wp.func
def point_bounds(points: wp.array2d(dtype=vec2), row: int):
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
def valid_bounds(lower: vec2, upper: vec2, radius: scalar_t, domain: SearchDomain) -> bool:
    for axis in range(2):
        if not wp.isfinite(lower[axis]) or not wp.isfinite(upper[axis]):
            return False
        if domain.periodic[axis]:
            extent = upper[axis] - lower[axis] + scalar_t(2) * radius
            if extent > (domain.upper[axis] - domain.lower[axis]) * scalar_t(0.5):
                return False
    return True


@wp.func
def bounds_distance_sq(query: vec2, lower: vec2, upper: vec2) -> scalar_t:
    displacement = wp.max(wp.max(lower - query, query - upper), vec2(scalar_t(0)))
    return wp.dot(displacement, displacement)


@wp.func
def segment_distance_sq(query: vec2, start: vec2, end: vec2) -> scalar_t:
    edge = end - start
    delta = query - start
    length_sq = wp.dot(edge, edge)
    if length_sq > scalar_t(0):
        fraction = wp.clamp(wp.dot(delta, edge) / length_sq, scalar_t(0), scalar_t(1))
        delta = delta - fraction * edge
    return wp.dot(delta, delta)
