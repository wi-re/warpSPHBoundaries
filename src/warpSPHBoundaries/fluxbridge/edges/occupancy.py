"""Elementary compact occupancy flux for straight edges.

The forward moments lose the small signal on grazing intervals. See the
registered comparison in docs/integral-work-plan.md.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..triangles.search import cross
from ..types.geometry import vec2
from .line_moments import asinh_over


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
def wendland6_bernstein_deficit(height: scalar_t, v9: scalar_t, u9: scalar_t,
                                t9: scalar_t, t10: scalar_t, t11: scalar_t) -> scalar_t:
    """Contract the exact positive radial tail using the existing line moments."""
    rt9 = t9 - t10
    rr_t9 = rt9 - (t10 - t11)
    return (scalar_t(7) * v9 + height * (scalar_t(63) * u9 + scalar_t(237) * t9
            + scalar_t(453) * rt9 + scalar_t(384) * rr_t9)) / scalar_t(156)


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


@wp.func
def occupancy_interval(height: scalar_t, lower: scalar_t, upper: scalar_t, kernel: wp.int32) -> scalar_t:
    """Signed integral of the normalized radial tail on an edge in support units.

    Subtract this from the occupied-angle fraction for a contour directed with
    the solid on the left and height measured along the outward normal.
    """
    distance = wp.abs(height)
    one = scalar_t(1)
    if distance == scalar_t(0) or distance >= one or lower >= upper:
        return scalar_t(0)
    normalization = eval_C_d(2, kernel)
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 5)
        return normalization * (angle + height * (scalar_t(5) * inverse + scalar_t(8) * trace)) / scalar_t(14)
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 7)
        polynomial = scalar_t(7) * inverse + scalar_t(19) * trace + scalar_t(21) * (trace - t1)
        return normalization * (angle + height * polynomial) / scalar_t(18)
    if kernel == wp.static(KernelFunctions.Wendland6.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 9)
        return normalization * wendland6_bernstein_deficit(height, angle, inverse, trace, t1, t2)

    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    order = layers.degree + 1
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if distance < radius:
            angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, radius, order)
            total += layers.coefficients[layer, layers.degree] * (radius * angle + scalar_t(order) * height * inverse)
    return normalization * total / scalar_t(order * (order + 1))


@wp.func
def occupancy_edge_chart(query: vec2, a: vec2, b: vec2, support: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    edge = b - a
    length = wp.length(edge)
    zero = scalar_t(0)
    if length == zero:
        return zero, zero, zero
    offset_a = a - query
    offset_b = b - query
    # Form the signed height before normalizing the direction. At an exact
    # endpoint one query-relative vector is identically zero.
    height = (cross(offset_a, offset_b) / length) / support
    tangent = edge / length
    lower = wp.dot(offset_a, tangent) / support
    upper = wp.dot(offset_b, tangent) / support
    return height, lower, upper


@wp.func
def segment_occupancy_flux(query: vec2, a: vec2, b: vec2, support: scalar_t, kernel: wp.int32) -> scalar_t:
    height, lower, upper = occupancy_edge_chart(query, a, b, support)
    return occupancy_interval(height, lower, upper, kernel)
