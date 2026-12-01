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


@wp.func
def wendland6_bernstein_deficit(height: scalar_t, v9: scalar_t, u9: scalar_t,
                                t9: scalar_t, t10: scalar_t, t11: scalar_t) -> scalar_t:
    """Contract the exact positive radial tail using the existing line moments."""
    rt9 = t9 - t10
    rr_t9 = rt9 - (t10 - t11)
    return (scalar_t(7) * v9 + height * (scalar_t(63) * u9 + scalar_t(237) * t9
            + scalar_t(453) * rt9 + scalar_t(384) * rr_t9)) / scalar_t(156)
