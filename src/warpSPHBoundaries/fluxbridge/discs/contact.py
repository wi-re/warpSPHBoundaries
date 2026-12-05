"""Closest point of a filled disc element."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2


@wp.func
def disc_contact_offset(query: vec2, centre: vec2, radius: scalar_t) -> vec2:
    """Offset from the query to the disc's closest point.

    A query inside the filled disc is its own closest point. Otherwise the
    closest point is centre + radius (query - centre) / |query - centre|,
    an offset of (centre - query)(|query - centre| - radius) / |query - centre|.
    """
    towards = centre - query
    distance = wp.length(towards)
    if distance <= radius:
        return vec2(scalar_t(0), scalar_t(0))
    return towards * ((distance - radius) / distance)


@wp.func
def disc_surface_contact(query: vec2, centre: vec2, radius: scalar_t) -> tuple[scalar_t, vec2]:
    radial = query - centre
    distance = wp.length(radial)
    return distance - radius, wp.normalize(radial)
