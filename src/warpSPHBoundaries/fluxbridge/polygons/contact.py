"""Closest point of a directed polygon edge."""

import warp as wp

from ..edges.contact import segment_contact_offset
from ..types.geometry import vec2


@wp.func
def edge_contact_offset(query: vec2, points: wp.array2d(dtype=vec2), element: int) -> vec2:
    """Offset from the query to the edge's closest point.

    The edges trace the solid's contour, so the closest edge point is the
    closest contour point. Solid classification of an interior query is not
    part of this representation (docs/discretization-interface.md).
    """
    return segment_contact_offset(query, points[element, 0], points[element, 1])
