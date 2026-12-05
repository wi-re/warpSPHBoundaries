"""Closest point of a filled triangle element."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..edges.occupancy import LocalContour, observe_contact_edge
from ..math.bounds import segment_contact_offset
from ..types.geometry import vec2
from .search import cross, point_in_triangle


@wp.func
def triangle_contact_offset(query: vec2, points: wp.array2d(dtype=vec2), element: int) -> vec2:
    """Offset from the query to the triangle's closest point.

    A query inside the filled triangle is its own closest point. Otherwise
    the closest point lies on an edge; on a tie the first of ab, bc, ca is
    kept.
    """
    a = points[element, 0]
    b = points[element, 1]
    c = points[element, 2]
    if point_in_triangle(query, a, b, c):
        return vec2(scalar_t(0), scalar_t(0))
    best = segment_contact_offset(query, a, b)
    candidate = segment_contact_offset(query, b, c)
    if wp.dot(candidate, candidate) < wp.dot(best, best):
        best = candidate
    candidate = segment_contact_offset(query, c, a)
    if wp.dot(candidate, candidate) < wp.dot(best, best):
        best = candidate
    return best


@wp.func
def observe_triangle_surface(contour: LocalContour, query: vec2, points: wp.array2d(dtype=vec2),
                             element: int, exposed: int, support: scalar_t) -> LocalContour:
    """Visit the authored exposed sides, oriented with solid to the left."""
    ccw = cross(points[element, 1] - points[element, 0],
                points[element, 2] - points[element, 0]) > scalar_t(0)
    for side in range(3):
        if exposed & (1 << side):
            a = points[element, side]
            b = points[element, (side + 1) % 3]
            if ccw:
                contour = observe_contact_edge(contour, query, a, b, support)
            else:
                contour = observe_contact_edge(contour, query, b, a, support)
    return contour
