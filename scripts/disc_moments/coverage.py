"""Lens and through-query sector areas for the normalized disc chart."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.func
def half_arc(own: scalar_t, other: scalar_t, d: scalar_t) -> scalar_t:
    """Half-angle extent in the physical circle angle, about its closest point."""
    centre = wp.max(own,d)
    half_span = wp.min(own,d)
    remainder = (centre-other)+half_span
    if remainder <= scalar_t(0):
        return scalar_t(wp.pi)
    margin = (wp.max(other,half_span)-centre)+wp.min(other,half_span)
    if margin <= scalar_t(0):
        return scalar_t(0)
    sine = wp.sqrt(margin*(other+(centre-half_span)))
    cosine = wp.sqrt(remainder*(centre+half_span+other))
    return scalar_t(2)*wp.atan2(sine, cosine)


@wp.func
def gate_arc(extent: scalar_t, cosine_weight: scalar_t, sine_weight: scalar_t,
             threshold: scalar_t):
    """Integrate 1 and cos(phi) on [-extent,extent] in a unit-normal half-plane."""
    one = scalar_t(1)
    zero = scalar_t(0)
    if threshold >= one or extent <= zero:
        return zero, zero
    if threshold <= -one:
        cosine = zero
        if extent < scalar_t(wp.pi):
            cosine = scalar_t(2)*wp.sin(extent)
        return scalar_t(2)*extent, cosine
    phase = wp.atan2(sine_weight, cosine_weight)
    reach = wp.atan2(wp.sqrt((one-threshold)*(one+threshold)), threshold)
    angle = zero
    cosine = zero
    for shift in range(-1,2):
        centre = phase + scalar_t(2)*scalar_t(wp.pi)*scalar_t(shift)
        lo = wp.max(-extent, centre-reach)
        hi = wp.min(extent, centre+reach)
        if hi > lo:
            width = hi-lo
            angle += width
            cosine += scalar_t(2)*wp.sin(width/scalar_t(2))*wp.cos((hi+lo)/scalar_t(2))
    return angle, cosine


@wp.func
def lens_areas(rho: scalar_t, d: scalar_t, normal: vec2):
    """Lens area and the part with normal dot y > 0, for a unit normal."""
    one = scalar_t(1)
    two = scalar_t(2)
    if rho <= scalar_t(0):
        return scalar_t(0), scalar_t(0)
    if d == scalar_t(0):
        radius = wp.min(rho,one)
        area = scalar_t(wp.pi)*radius*radius
        return area, area/two
    solid_angle = half_arc(rho,one,d)
    support_angle = half_arc(one,rho,d)
    sine = scalar_t(0)
    if solid_angle < scalar_t(wp.pi):
        sine = wp.sin(solid_angle)
    area = support_angle+rho*(rho*solid_angle-d*sine)

    # A ray through the query supplies zero Green flux. The support rim
    # has y dot n=1. The physical rim has y dot n=rho-d*cos(phi).
    outer, _ = gate_arc(support_angle,-normal[0],normal[1],scalar_t(0))
    retained, cosine = gate_arc(solid_angle,normal[0],normal[1],d*normal[0]/rho)
    area_half = (outer+rho*(rho*retained-d*cosine))/two
    return area, area_half
