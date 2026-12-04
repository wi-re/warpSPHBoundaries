"""Unweighted volume of an infinite cylinder inside the unit support ball."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.surface import moment_pair, side_margin, side_parameters
from warpSPHBoundaries.fluxbridge.discs.factored import radial_measure
from warpSPHBoundaries.fluxbridge.math.elliptic import carlson_rj_cylinder


@wp.func
def support_volume(radius: scalar_t, distance: scalar_t) -> scalar_t:
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    four_thirds = scalar_t(4) / scalar_t(3)
    half_pi = scalar_t(wp.pi) * half
    inside = distance < radius
    base = wp.where(inside, scalar_t(wp.pi), zero)
    margin = side_margin(radius, distance)
    if radius == zero or margin <= zero:
        return four_thirds * base
    if distance == zero:
        height = wp.sqrt(margin * (one + radius))
        return (four_thirds * base * radius * radius
                * (one + height + height * height) / (one + height))

    gap = wp.abs(radius - distance)
    far = radius + distance
    a = gap * gap
    c = margin * (one + gap)
    height = wp.sqrt(c)
    m, q, unused_scale, excess = side_parameters(radius, distance)
    clipped = excess > zero
    factor = wp.where(clipped, wp.sqrt(m), one)
    sign = wp.where(inside, -one, one)
    g = sign * gap * far
    if excess == zero:
        compact = c * height * (scalar_t(2) / scalar_t(3))
        pole = wp.atan2(height, gap)
        return four_thirds * (base - compact + sign * (pole - gap * height))

    k, moments = radial_measure(q, zero, one, moment_pair())
    cos2 = moments[0]
    cos4 = half * (cos2 + moments[1])
    e = wp.where(clipped, one, m)
    q_e = wp.where(clipped, zero, q)
    first = q_e * k + e * cos2
    second = q_e * (q_e * k + scalar_t(2) * e * cos2) + e * e * cos4
    compact = factor * c * height * second

    # The origin's compact-flux contribution and the third-kind pole combine
    # to half the support ball in the reciprocal characteristic chart.
    if gap == zero:
        return four_thirds * (half_pi - compact)
    length = e * c
    if a < length:
        # Reciprocal characteristic m*a/length. The correction uses the
        # cosine-weighted moment to cancel the singular K at q=0.
        reciprocal = wp.where(clipped, a / (scalar_t(4) * radius * distance), a / c)
        r = one / (one + reciprocal)
        cos_pole = k - wp.sqrt(r) * carlson_rj_cylinder(q, r) / scalar_t(3)
        b_chart = wp.where(clipped, far * far, one)
        b_excess = wp.where(clipped, excess * (one + far), zero)
        correction = (cos_pole + b_excess * k) / b_chart + c * first
        return four_thirds * (half_pi - compact - (g * factor / height) * correction)

    # With a >= length the direct characteristic avoids subtracting a
    # half-ball contribution when an exterior overlap shrinks to zero.
    r = a / (a + length)
    sine_pole = (r * wp.sqrt(r)) * carlson_rj_cylinder(q, r) / scalar_t(3)
    sine = k - cos2
    pole = (c * c / a) * k + length * (sine - sine_pole / (a * a))
    return four_thirds * (base - compact + (g * factor / height) * pole)
