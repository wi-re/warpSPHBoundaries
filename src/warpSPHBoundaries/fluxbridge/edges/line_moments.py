"""Truncated-power line moments on one clipped kernel layer.

Each kernel is a sum of truncated-power layers (math/kernel_layers.py),
and each layer vanishes at its radius, as does the profile at q = 1, so
the divergence theorem leaves only the straight edges. Along a line at
distance d from the query (units of h), r^2 = d^2 + s^2. On the chord
r < R, with u = R - r, the moments T_k of u^k and U_k of u^k/r satisfy,
by parts,

    T_k = ([s u^k] + k R T_(k-1) - k d^2 U_(k-1)) / (k + 1),
    U_k = R U_(k-1) - T_(k-1),
    T_0 = [s],  U_0 = [asinh(s/|d|)].

They are evaluated once per radius and contracted with that layer's
coefficients.
"""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import moments_t


@wp.func
def asinh_over(s: scalar_t, r: scalar_t, log_distance: scalar_t) -> scalar_t:
    """asinh(s / |d|) from r = sqrt(d^2 + s^2), without cancellation for s < 0."""
    value = wp.log(wp.abs(s) + r) - log_distance
    if s < scalar_t(0):
        return -value
    return value


@wp.func
def integrate_layer(d2: scalar_t, start: scalar_t, end: scalar_t, radius: scalar_t,
                    degree: int, coefficients: moments_t) -> scalar_t:
    """sum_k c_k T_k, with T_k the integral of (radius - r)^k over [start, end], r < radius."""
    chord2 = radius * radius - d2
    if chord2 <= scalar_t(0):
        return scalar_t(0)
    chord = wp.sqrt(chord2)
    s0 = wp.max(start, -chord)
    s1 = wp.min(end, chord)
    if s1 <= s0:
        return scalar_t(0)
    r0 = wp.sqrt(d2 + s0 * s0)
    r1 = wp.sqrt(d2 + s1 * s1)
    # u = radius - r = (c - s)(c + s) / (radius + r), exact at the chord ends.
    u0 = (chord - s0) * (chord + s0) / (radius + r0)
    u1 = (chord - s1) * (chord + s1) / (radius + r1)
    # U_k enters only through d^2 U_k, which vanishes with d.
    inverse = scalar_t(0)
    if d2 > scalar_t(0):
        log_distance = scalar_t(0.5) * wp.log(d2)
        inverse = asinh_over(s1, r1, log_distance) - asinh_over(s0, r0, log_distance)
    previous = s1 - s0
    total = coefficients[0] * previous
    p0 = s0
    p1 = s1
    for k in range(1, degree + 1):
        p0 = p0 * u0
        p1 = p1 * u1
        current = (p1 - p0 + scalar_t(k) * (radius * previous - d2 * inverse)) / scalar_t(k + 1)
        inverse = radius * inverse - previous
        previous = current
        total = total + coefficients[k] * current
    return total


@wp.func
def signed_chord_angle(height: scalar_t, lower: scalar_t, upper: scalar_t) -> scalar_t:
    """Integral of d/(d²+s²) on an oriented line interval."""
    if height == scalar_t(0) or lower >= upper:
        return scalar_t(0)
    distance = wp.abs(height)
    return wp.sign(height) * wp.atan2(
        distance * (upper - lower), distance * distance + lower * upper
    )


@wp.func
def inverse_radius_interval(a: scalar_t, b: scalar_t, ra: scalar_t, rb: scalar_t,
                            distance: scalar_t) -> scalar_t:
    # The difference of asinh endpoints is 2 atanh((b-a)/(ra+rb)).
    # Rationalize the cancelling part of ra+rb-(b-a) before the log1p.
    left = ra + a
    right = rb - b
    if a < scalar_t(0):
        left = distance * (distance / (ra - a))
    if b > scalar_t(0):
        right = distance * (distance / (rb + b))
    denominator = left + right
    if denominator > scalar_t(0):
        ratio = scalar_t(2) * (b - a) / denominator
        if wp.isfinite(ratio):
            rounded = scalar_t(1) + ratio
            if rounded == scalar_t(1):
                return ratio
            return wp.log(rounded) * (ratio / (rounded - scalar_t(1)))
    log_distance = wp.log(distance)
    return asinh_over(b, rb, log_distance) - asinh_over(a, ra, log_distance)


@wp.func
def tail_moments(height: scalar_t, lower: scalar_t, upper: scalar_t, radius: scalar_t,
                 order: int) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t, scalar_t]:
    """Return V_j, U_j, T_j, T_(j+1), T_(j+2), with j fixed by the kernel."""
    distance = wp.abs(height)
    chord = wp.sqrt((radius - distance) * (radius + distance))
    a = wp.max(lower, -chord)
    b = wp.min(upper, chord)
    zero = scalar_t(0)
    if a >= b:
        return zero, zero, zero, zero, zero

    d2 = height * height
    ra = wp.sqrt(d2 + a * a)
    rb = wp.sqrt(d2 + b * b)
    ua = (chord - a) * (chord + a) / (radius + ra)
    ub = (chord - b) * (chord + b) / (radius + rb)
    endpoint_a = a
    endpoint_b = b
    trace = b - a
    inverse = inverse_radius_interval(a, b, ra, rb, distance)
    angle = signed_chord_angle(height, a, b)
    for k in range(1, order + 1):
        f = scalar_t(k)
        endpoint_a *= ua
        endpoint_b *= ub
        next_trace = ((endpoint_b - endpoint_a) + f * (radius * trace - d2 * inverse)) / (f + scalar_t(1))
        angle = radius * angle - height * inverse
        inverse = radius * inverse - trace
        trace = next_trace

    f = scalar_t(order + 1)
    endpoint_a *= ua
    endpoint_b *= ub
    t1 = ((endpoint_b - endpoint_a) + f * (radius * trace - d2 * inverse)) / (f + scalar_t(1))
    f += scalar_t(1)
    t2 = ((endpoint_b * ub - endpoint_a * ua) + f * (radius * t1 - d2 * (radius * inverse - trace))) / (f + scalar_t(1))
    return angle, inverse, trace, t1, t2
