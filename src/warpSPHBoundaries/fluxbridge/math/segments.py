"""Exact kernel integrals along straight boundary segments."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2


@wp.func
def _asinh_over(s: scalar_t, r: scalar_t, log_distance: scalar_t) -> scalar_t:
    """asinh(s / |d|) from r = sqrt(d^2 + s^2), without cancellation for s < 0."""
    value = wp.log(wp.abs(s) + r) - log_distance
    if s < scalar_t(0):
        return -value
    return value


@wp.func
def segment_kernel_integral(query: vec2, a: vec2, b: vec2, support: scalar_t,
                            kernel: wp.int32) -> scalar_t:
    """Integral of a 2D Wendland radial polynomial along segment ab.

    Returns the integral of P(q) ds / h over the part of ab inside the
    query's support, where P is Core's 2D kernel without its normalization
    C_d / h^2: Wendland2 (1-q)^4 (1 + 4q) or Wendland4
    (1-q)^6 (1 + 6q + 35/3 q^2). In units of h, with distance d from the
    query to the segment's line and r^2 = d^2 + s^2 along it, the integrals
    J_k of r^k satisfy J_k = ([s r^k] + k d^2 J_(k-2)) / (k + 1), starting
    from J_0 = [s] and J_(-1) = [asinh(s/|d|)]. The endpoint quantities are
    shared by every power. Other kernels return NaN; callers resolve
    support before evaluation.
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
    chord = wp.sqrt(scalar_t(1) - d2)
    start = wp.dot(offset, tangent)
    s0 = wp.max(start, -chord)
    s1 = wp.min(start + length / support, chord)
    if s1 <= s0:
        return scalar_t(0)

    q0 = d2 + s0 * s0
    q1 = d2 + s1 * s1
    r0 = wp.sqrt(q0)
    r1 = wp.sqrt(q1)

    # The d^2 J_(-1) product vanishes with d, as does its log singularity.
    d2_asinh = scalar_t(0)
    if d2 > scalar_t(0):
        log_distance = wp.log(wp.abs(d))
        d2_asinh = d2 * (_asinh_over(s1, r1, log_distance) - _asinh_over(s0, r0, log_distance))

    # Odd powers, [s r^k] with r^k = r * (r^2)^((k-1)/2).
    p0 = s0 * r0
    p1 = s1 * r1
    j1 = (p1 - p0 + d2_asinh) / scalar_t(2)
    p0 = p0 * q0
    p1 = p1 * q1
    j3 = (p1 - p0 + scalar_t(3) * d2 * j1) / scalar_t(4)
    p0 = p0 * q0
    p1 = p1 * q1
    j5 = (p1 - p0 + scalar_t(5) * d2 * j3) / scalar_t(6)
    p0 = p0 * q0
    p1 = p1 * q1
    j7 = (p1 - p0 + scalar_t(7) * d2 * j5) / scalar_t(8)

    # Even powers, [s r^k] with r^k = (r^2)^(k/2).
    j0 = s1 - s0
    p0 = s0 * q0
    p1 = s1 * q1
    j2 = (p1 - p0 + scalar_t(2) * d2 * j0) / scalar_t(3)
    p0 = p0 * q0
    p1 = p1 * q1
    j4 = (p1 - p0 + scalar_t(4) * d2 * j2) / scalar_t(5)
    p0 = p0 * q0
    p1 = p1 * q1
    j6 = (p1 - p0 + scalar_t(6) * d2 * j4) / scalar_t(7)
    p0 = p0 * q0
    p1 = p1 * q1
    j8 = (p1 - p0 + scalar_t(8) * d2 * j6) / scalar_t(9)

    # Integer ratios: Warp emits Python float literals at single precision.
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        # P(q) = 1 - 10 q^2 + 20 q^3 - 15 q^4 + 4 q^5.
        return (j0 - scalar_t(10) * j2 + scalar_t(20) * j3 - scalar_t(15) * j4
                + scalar_t(4) * j5)
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        # P(q) = 1 - 28/3 q^2 + 70 q^4 - 448/3 q^5 + 140 q^6 - 64 q^7 + 35/3 q^8.
        third = (scalar_t(-28) * j2 - scalar_t(448) * j5 + scalar_t(35) * j8) / scalar_t(3)
        return j0 + third + scalar_t(70) * j4 + scalar_t(140) * j6 - scalar_t(64) * j7
    return scalar_t(wp.nan)
