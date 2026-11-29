"""Exact kernel integrals along straight boundary edges.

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

from ..math.kernel_layers import kernel_layers, moments_t
from ..types.geometry import vec2


@wp.func
def _asinh_over(s: scalar_t, r: scalar_t, log_distance: scalar_t) -> scalar_t:
    """asinh(s / |d|) from r = sqrt(d^2 + s^2), without cancellation for s < 0."""
    value = wp.log(wp.abs(s) + r) - log_distance
    if s < scalar_t(0):
        return -value
    return value


@wp.func
def _layer_integral(d2: scalar_t, start: scalar_t, end: scalar_t, radius: scalar_t,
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
        inverse = _asinh_over(s1, r1, log_distance) - _asinh_over(s0, r0, log_distance)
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
def _profile_integral(d2: scalar_t, start: scalar_t, end: scalar_t, kernel: wp.int32) -> scalar_t:
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        total = total + _layer_integral(d2, start, end, layers.radii[layer], layers.degree,
                                        layers.coefficients[layer])
    return total


@wp.func
def segment_kernel_integral(query: vec2, a: vec2, b: vec2, support: scalar_t,
                            kernel: wp.int32) -> scalar_t:
    """Integral of Core's 2D kernel profile k(r/h) ds / h along segment ab.

    The normalization C_d / h^2 is left to the caller. A kernel without
    layers returns NaN; callers resolve support with require_kernel_gradient.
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
