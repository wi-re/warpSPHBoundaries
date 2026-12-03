"""Closest point of a straight segment, shared by triangles and directed edges."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2


@wp.func
def segment_contact_offset(query: vec2, a: vec2, b: vec2) -> vec2:
    """Offset from the query to the closest point of segment ab.

    The closest point is a + t (b - a) with t the clamped projection of
    query - a on the segment; a degenerate segment returns its point.
    """
    edge = b - a
    start = a - query
    length_sq = wp.dot(edge, edge)
    if length_sq > scalar_t(0):
        fraction = wp.clamp(-wp.dot(start, edge) / length_sq, scalar_t(0), scalar_t(1))
        return start + fraction * edge
    return start
