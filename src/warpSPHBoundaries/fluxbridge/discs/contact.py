"""Closest point and signed contact for an oriented circle."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2


@wp.func
def disc_contact_offset(query: vec2, centre: vec2, radius: scalar_t) -> vec2:
    """Offset from the query to the disc's closest point.

    A query in the occupied region is its own closest point. In fluid the
    closest point is on the circle along the query-to-centre line.
    """
    if radius < scalar_t(0):
        gap, normal = disc_surface_contact(query, centre, radius)
        return -wp.max(gap, scalar_t(0)) * normal
    towards = centre - query
    distance = wp.length(towards)
    if distance <= radius:
        return vec2(scalar_t(0), scalar_t(0))
    return towards * ((distance - radius) / distance)


@wp.func
def disc_surface_contact(query: vec2, centre: vec2, radius: scalar_t) -> tuple[scalar_t, vec2]:
    radial = query - centre
    distance = wp.length(radial)
    if radius < scalar_t(0):
        if distance == scalar_t(0):
            return -radius, vec2(scalar_t(-1), scalar_t(0))
        return -radius - distance, -wp.normalize(radial)
    return distance - radius, wp.normalize(radial)
