"""Elementary angular seed for the directed occupancy flux."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


@wp.func
def signed_chord_angle(height: scalar_t, lower: scalar_t, upper: scalar_t) -> scalar_t:
    """Return the signed angle subtended by a finite edge interval.

    For nonzero height this is the integral of d/(d²+s²) along the
    interval. A line through the query has zero flux away from the query.
    Closed-domain occupancy accounts for the occupied angle separately.
    """
    if height == scalar_t(0) or lower >= upper:
        return scalar_t(0)
    distance = wp.abs(height)
    return wp.sign(height) * wp.atan2(
        distance * (upper - lower), distance * distance + lower * upper
    )
