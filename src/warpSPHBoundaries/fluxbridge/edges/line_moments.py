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
coefficients. When only T is needed, advance the combined moment
D_k = R T_k - d² U_k in place of U_k.
"""

from typing import Any

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


@wp.func
def asinh_over(s: scalar_t, r: scalar_t, log_distance: scalar_t) -> scalar_t:
    """asinh(s / |d|) from r = sqrt(d^2 + s^2), without cancellation for s < 0."""
    value = wp.log(wp.abs(s) + r) - log_distance
    if s < scalar_t(0):
        return -value
    return value


@wp.func
def divided_log1p(x: scalar_t) -> scalar_t:
    """Use the same rounded logarithm argument in the numerator and denominator."""
    one = scalar_t(1)
    rounded = one + x
    if rounded == one:
        return one
    return wp.log(rounded) / (rounded - one)


@wp.func
def interval_deficit_seed(radius: scalar_t, distance: scalar_t, d2: scalar_t,
                          s0: scalar_t, s1: scalar_t, r0: scalar_t, r1: scalar_t) -> scalar_t:
    """R [s] - d² [asinh(s/|d|)], with the width factored before subtraction."""
    width = s1 - s0
    if d2 == scalar_t(0):
        return radius * width
    left = r0 + s0
    right = r1 - s1
    a = r0 - s0
    b = r1 + s1
    if s0 < scalar_t(0):
        left = distance * (distance / a)
    else:
        a = distance * (distance / left)
    if s1 > scalar_t(0):
        right = distance * (distance / b)
    else:
        b = distance * (distance / right)

    # The definite asinh increment is log1p(width/radial_sum) plus
    # log1p(width/(radial_sum-width)). Form the second denominator without
    # subtraction and d²/(radial_sum-width) as half a harmonic mean.
    denominator = left + right
    if denominator > scalar_t(0):
        ratio = width / denominator
        if wp.isfinite(ratio):
            radial_sum = r0 + r1
            near = divided_log1p(width / radial_sum)
            far = divided_log1p(ratio)
            small = wp.min(a, b)
            reduced = small / (scalar_t(1) + small / wp.max(a, b))
            half_radius = scalar_t(0.5) * radius
            return width * ((half_radius - (d2 / radial_sum) * near) + (half_radius - reduced * far))
    return radius * width - d2 * inverse_radius_interval(s0, s1, r0, r1, distance)


@wp.func
def integrate_layer(d2: scalar_t, start: scalar_t, end: scalar_t, radius: scalar_t,
                    degree: int, coefficients: Any) -> scalar_t:
    """sum_k c_k T_k, with T_k the integral of (radius - r)^k over [start, end], r < radius."""
    distance = wp.sqrt(d2)
    chord2 = (radius - distance) * (radius + distance)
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
    previous = s1 - s0
    deficit = interval_deficit_seed(radius, distance, d2, s0, s1, r0, r1)
    total = coefficients[0] * previous
    p0 = s0
    p1 = s1
    for k in range(1, degree + 1):
        p0 = p0 * u0
        p1 = p1 * u1
        current = (p1 - p0 + scalar_t(k) * deficit) / scalar_t(k + 1)
        deficit = radius * (current + deficit) - chord2 * previous
        previous = current
        total = total + coefficients[k] * current
    return total


@wp.func
def laplacian_layer_traces(height: scalar_t, start: scalar_t, end: scalar_t,
                           radius: scalar_t, degree: int, coefficients: Any
                           ) -> tuple[scalar_t, scalar_t, scalar_t]:
    """Shared chord traces of d w'/r, r w', and the endpoint difference of w."""
    zero = scalar_t(0)
    distance = wp.abs(height)
    chord2 = (radius - distance) * (radius + distance)
    if chord2 <= zero:
        return zero, zero, zero
    chord = wp.sqrt(chord2)
    s0, s1 = wp.max(start, -chord), wp.min(end, chord)
    if s1 <= s0:
        return zero, zero, zero
    d2 = height * height
    r0, r1 = wp.sqrt(d2 + s0 * s0), wp.sqrt(d2 + s1 * s1)
    u0 = (chord - s0) * (chord + s0) / (radius + r0)
    u1 = (chord - s1) * (chord + s1) / (radius + r1)
    trace = s1 - s0
    weightedInverse = scalar_t(0)
    deficit = radius * trace
    # The small deficit near grazing needs the factored seed. In this range
    # recovering d U from R T - deficit divides by at least half the radius.
    grazing = scalar_t(2) * distance >= radius
    if grazing:
        deficit = interval_deficit_seed(radius, distance, d2, s0, s1, r0, r1)
        weightedInverse = (radius * trace - deficit) / height
    elif height != zero:
        weightedInverse = height * inverse_radius_interval(s0, s1, r0, r1, distance)
        deficit -= height * weightedInverse
    p0 = scalar_t(1)
    p1 = scalar_t(1)
    constantFlux = scalar_t(0)
    radialTrace = scalar_t(0)
    valueJump = scalar_t(0)
    endpoint = coefficients[0] * trace
    for k in range(1, degree + 1):
        p0 *= u0
        p1 *= u1
        order = scalar_t(k)
        nextTrace = ((s1 * p1 - s0 * p0) + order * deficit) / (order + scalar_t(1))
        derivative = -order * coefficients[k]
        constantFlux += derivative * weightedInverse
        radialTrace += derivative * (radius * trace - nextTrace)
        endpoint += coefficients[k] * (s1 * p1 - s0 * p0)
        valueJump += coefficients[k] * (p1 - p0)
        deficit = radius * (nextTrace + deficit) - chord2 * trace
        if grazing:
            weightedInverse = (radius * nextTrace - deficit) / height
        else:
            weightedInverse = radius * weightedInverse - height * trace
        trace = nextTrace
    return constantFlux, radialTrace - endpoint, valueJump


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
