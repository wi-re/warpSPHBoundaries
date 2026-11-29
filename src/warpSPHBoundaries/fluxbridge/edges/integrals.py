"""Exact kernel integrals along straight boundary segments.

Core's simulation kernels, Wendland2/4/6 and the cubic, quartic, quintic
and B7 splines, are sums of truncated powers c (R - q)^n_+ with q = r/h.
B7's centre polynomial equals its four truncated powers continued below
the first knot. Each term vanishes at its radius R, as does the profile at
q = 1, so the divergence theorem leaves only the straight edges.

Along a line at distance d from the query (units of h), r^2 = d^2 + s^2.
On the chord r < R, with u = R - r, the moments T_k of u^k and U_k of u^k/r
satisfy, by parts,

    T_k = ([s u^k] + k R T_(k-1) - k d^2 U_(k-1)) / (k + 1),
    U_k = R U_(k-1) - T_(k-1),
    T_0 = [s],  U_0 = [asinh(s/|d|)].

They are evaluated once per radius and shared by all of that radius's
powers. Ratios are cast divisions: Warp evaluates arithmetic on Python
float literals at single precision.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2

# T_0, ..., T_11: Wendland6's degree-11 profile is the highest.
moments_t = wp.types.vector(length=12, dtype=scalar_t)


@wp.func
def _asinh_over(s: scalar_t, r: scalar_t, log_distance: scalar_t) -> scalar_t:
    """asinh(s / |d|) from r = sqrt(d^2 + s^2), without cancellation for s < 0."""
    value = wp.log(wp.abs(s) + r) - log_distance
    if s < scalar_t(0):
        return -value
    return value


@wp.func
def _truncated_moments(d2: scalar_t, start: scalar_t, end: scalar_t, radius: scalar_t,
                       degree: int) -> moments_t:
    """T_k, the integrals of (radius - r)^k over [start, end] with r < radius."""
    moments = moments_t()
    chord2 = radius * radius - d2
    if chord2 <= scalar_t(0):
        return moments
    chord = wp.sqrt(chord2)
    s0 = wp.max(start, -chord)
    s1 = wp.min(end, chord)
    if s1 <= s0:
        return moments
    r0 = wp.sqrt(d2 + s0 * s0)
    r1 = wp.sqrt(d2 + s1 * s1)
    # u = radius - r = (c - s)(c + s) / (radius + r), exact at the chord ends.
    u0 = (chord - s0) * (chord + s0) / (radius + r0)
    u1 = (chord - s1) * (chord + s1) / (radius + r1)
    # U_k enters only through d^2 U_k, which vanishes with d.
    inverse = scalar_t(0)
    if d2 > scalar_t(0):
        log_distance = scalar_t(0.5) * wp.log(d2)
        inverse = _asinh_over(s1, r1, log_distance) - _asinh_over(s0, r0, log_distance)
    previous = s1 - s0
    moments[0] = previous
    p0 = s0
    p1 = s1
    for k in range(1, degree + 1):
        p0 = p0 * u0
        p1 = p1 * u1
        current = (p1 - p0 + scalar_t(k) * (radius * previous - d2 * inverse)) / scalar_t(k + 1)
        inverse = radius * inverse - previous
        previous = current
        moments[k] = current
    return moments


@wp.func
def _wendland2(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^4 (1 + 4q) = 5 u^4 - 4 u^5 with u = 1 - q.
    T = _truncated_moments(d2, start, end, scalar_t(1), 5)
    return scalar_t(5) * T[4] - scalar_t(4) * T[5]


@wp.func
def _wendland4(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^6 (1 + 6q + 35/3 q^2) = u^6 (56/3 - 88/3 u + 35/3 u^2).
    T = _truncated_moments(d2, start, end, scalar_t(1), 8)
    return (scalar_t(56.0) * T[6] - scalar_t(88.0) * T[7] + scalar_t(35.0) * T[8]) / scalar_t(3.0)


@wp.func
def _wendland6(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^8 (1 + 8q + 25q^2 + 32q^3) = u^8 (66 - 154u + 121u^2 - 32u^3).
    T = _truncated_moments(d2, start, end, scalar_t(1), 11)
    return scalar_t(66) * T[8] - scalar_t(154) * T[9] + scalar_t(121) * T[10] - scalar_t(32) * T[11]


@wp.func
def _cubic_spline(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^3 - 4 (1/2-q)^3.
    outer = _truncated_moments(d2, start, end, scalar_t(1), 3)
    inner = _truncated_moments(d2, start, end, scalar_t(1.0) / scalar_t(2.0), 3)
    return outer[3] - scalar_t(4) * inner[3]


@wp.func
def _quartic_spline(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^4 - 5 (3/5-q)^4 + 10 (1/5-q)^4.
    outer = _truncated_moments(d2, start, end, scalar_t(1), 4)
    middle = _truncated_moments(d2, start, end, scalar_t(3.0) / scalar_t(5.0), 4)
    inner = _truncated_moments(d2, start, end, scalar_t(1.0) / scalar_t(5.0), 4)
    return outer[4] - scalar_t(5) * middle[4] + scalar_t(10) * inner[4]


@wp.func
def _quintic_spline(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^5 - 6 (2/3-q)^5 + 15 (1/3-q)^5.
    outer = _truncated_moments(d2, start, end, scalar_t(1), 5)
    middle = _truncated_moments(d2, start, end, scalar_t(2.0) / scalar_t(3.0), 5)
    inner = _truncated_moments(d2, start, end, scalar_t(1.0) / scalar_t(3.0), 5)
    return outer[5] - scalar_t(6) * middle[5] + scalar_t(15) * inner[5]


@wp.func
def _b7(d2: scalar_t, start: scalar_t, end: scalar_t) -> scalar_t:
    # (1-q)^6 - 7 (5/7-q)^6 + 21 (3/7-q)^6 - 35 (1/7-q)^6; Core's centre
    # polynomial below 1/7 is identical to these four powers there.
    outer = _truncated_moments(d2, start, end, scalar_t(1), 6)
    third = _truncated_moments(d2, start, end, scalar_t(5.0) / scalar_t(7.0), 6)
    second = _truncated_moments(d2, start, end, scalar_t(3.0) / scalar_t(7.0), 6)
    first = _truncated_moments(d2, start, end, scalar_t(1.0) / scalar_t(7.0), 6)
    return outer[6] - scalar_t(7) * third[6] + scalar_t(21) * second[6] - scalar_t(35) * first[6]


@wp.func
def _profile_integral(d2: scalar_t, start: scalar_t, end: scalar_t, kernel: wp.int32) -> scalar_t:
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        return _wendland2(d2, start, end)
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        return _wendland4(d2, start, end)
    if kernel == wp.static(KernelFunctions.Wendland6.value):
        return _wendland6(d2, start, end)
    if kernel == wp.static(KernelFunctions.CubicSpline.value):
        return _cubic_spline(d2, start, end)
    if kernel == wp.static(KernelFunctions.QuarticSpline.value):
        return _quartic_spline(d2, start, end)
    if kernel == wp.static(KernelFunctions.QuinticSpline.value):
        return _quintic_spline(d2, start, end)
    if kernel == wp.static(KernelFunctions.B7.value):
        return _b7(d2, start, end)
    return scalar_t(wp.nan)


@wp.func
def segment_kernel_integral(query: vec2, a: vec2, b: vec2, support: scalar_t,
                            kernel: wp.int32) -> scalar_t:
    """Integral of Core's 2D kernel profile k(r/h) ds / h along segment ab.

    The normalization C_d / h^2 is left to the caller. Other kernels return
    NaN; callers resolve support with require_kernel_gradient.
    """
    edge = b - a
    length = wp.length(edge)
    if length == scalar_t(0):
        return scalar_t(0)
    tangent = edge / length
    offset = (a - query) / support
    d = tangent[0] * offset[1] - tangent[1] * offset[0]
    d2 = d * d
    if d2 >= scalar_t(1):
        return scalar_t(0)
    start = wp.dot(offset, tangent)
    return _profile_integral(d2, start, start + length / support, kernel)


@wp.func
def segment_kernel_flux(query: vec2, a: vec2, b: vec2, support: scalar_t,
                        kernel: wp.int32) -> vec2:
    """Right-hand unit normal of ab times its profile integral.

    This is the outward normal of a solid on the left of ab, which is the
    directed-edge convention and the outward side of a counter-clockwise
    triangle.
    """
    edge = b - a
    length = wp.length(edge)
    if length == scalar_t(0):
        return vec2(scalar_t(0), scalar_t(0))
    normal = vec2(edge[1], -edge[0]) / length
    return normal * segment_kernel_integral(query, a, b, support, kernel)
