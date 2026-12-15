"""Lens and through-query sector areas for the normalized disc chart."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..triangles.search import cross
from ..types.geometry import vec2


@wp.func
def half_arc(own: scalar_t, other: scalar_t, d: scalar_t) -> scalar_t:
    """Half-angle extent in the physical circle angle, about its closest point."""
    centre = wp.max(own,d)
    half_span = wp.min(own,d)
    remainder = (centre-other)+half_span
    if remainder <= scalar_t(0):
        return wp.atan2(scalar_t(0), scalar_t(-1))
    margin = (wp.max(other,half_span)-centre)+wp.min(other,half_span)
    if margin <= scalar_t(0):
        return scalar_t(0)
    sine = wp.sqrt(margin*(other+(centre-half_span)))
    cosine = wp.sqrt(remainder*(centre+half_span+other))
    return scalar_t(2)*wp.atan2(sine, cosine)


@wp.func
def _rim(rho: scalar_t, d: scalar_t, angle: scalar_t) -> scalar_t:
    """Twice the signed area from the closest point to angle on the solid rim."""
    return rho * (rho * angle - d * wp.sin(angle))


@wp.func
def _sector_prefix(t: scalar_t, rho: scalar_t, d: scalar_t, alpha: scalar_t,
                   beta: scalar_t, rim: scalar_t) -> scalar_t:
    """Twice the area swept from the inward axis to t, for -π ≤ t ≤ 2π."""
    zero = scalar_t(0)
    pi = wp.atan2(zero, scalar_t(-1))
    a = wp.abs(t)
    if a > pi:
        a = scalar_t(2) * pi - a
    # On the upper half of the physical rim, y=(d-rho*cos(p),rho*sin(p)).
    # Keep y below the ray at a, i.e. rho*sin(a+p) <= d*sin(a).
    # The part to remove is a single open interval in 0 <= p <= beta.
    value = wp.min(a, alpha) + rim
    bound = d * wp.sin(a)
    if bound < rho:
        reach = wp.asin(wp.max(zero, bound / rho))
        lo = wp.max(zero, reach - a)
        hi = wp.min(beta, pi - reach - a)
        if hi > lo:
            value -= _rim(rho, d, hi) - _rim(rho, d, lo)
    if t > pi:
        return scalar_t(2) * (alpha + rim) - value
    if t < zero:
        return -value
    return value


@wp.func
def disc_sector_area(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                     axis: vec2, sine: scalar_t, cosine: scalar_t) -> scalar_t:
    """Green flux over the two circular arcs. Radial cuts have zero flux."""
    inward = centre - query
    d = wp.length(inward) / support
    rho = wp.abs(radius) / support
    zero = scalar_t(0)
    one = scalar_t(1)
    full = wp.dot(axis, axis) == zero
    half = wp.atan2(zero, -one)
    if not full:
        half = wp.atan2(sine, cosine)
    area = zero
    if rho - d >= one:
        area = half
    elif d == zero:
        area = half * rho * rho
    elif d - rho < one:
        alpha = half_arc(one, rho, d)
        beta = half_arc(rho, one, d)
        rim = _rim(rho, d, beta)
        area = alpha + rim
        if not full:
            angle = wp.atan2(wp.abs(cross(inward, axis)), wp.dot(inward, axis))
            hi = _sector_prefix(angle + half, rho, d, alpha, beta, rim)
            lo = _sector_prefix(angle - half, rho, d, alpha, beta, rim)
            area = (hi - lo) / scalar_t(2)
    if radius < zero:
        area = half - area
    return area * support * support
