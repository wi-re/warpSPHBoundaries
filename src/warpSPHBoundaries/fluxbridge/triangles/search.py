import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.bounds import segment_distance_sq
from ..types.geometry import vec2


@wp.func
def cross(a: vec2, b: vec2) -> scalar_t:
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def point_in_triangle(query: vec2, a: vec2, b: vec2, c: vec2) -> bool:
    signed_area = cross(b - a, c - a)
    if signed_area != scalar_t(0):
        ab = cross(b - a, query - a)
        bc = cross(c - b, query - b)
        ca = cross(a - c, query - c)
        if signed_area > scalar_t(0):
            if wp.min(wp.min(ab, bc), ca) >= scalar_t(0):
                return True
        elif wp.max(wp.max(ab, bc), ca) <= scalar_t(0):
            return True
    return False


@wp.func
def overlaps_triangle(query: vec2, radius: scalar_t, points: wp.array2d(dtype=vec2),
                      element: int) -> bool:
    a = points[element, 0]
    b = points[element, 1]
    c = points[element, 2]
    if point_in_triangle(query, a, b, c):
        return True
    distance_sq = wp.min(wp.min(segment_distance_sq(query, a, b),
                                segment_distance_sq(query, b, c)),
                         segment_distance_sq(query, c, a))
    return distance_sq <= radius * radius
