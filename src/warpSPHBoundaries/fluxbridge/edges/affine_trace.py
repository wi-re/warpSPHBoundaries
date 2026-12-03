"""Elementary tangential first moment of the kernel on a straight edge."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers, moments_t
from ..types.geometry import mat22, vec2
from .kernel_trace import kernel_interval


@wp.func
def radial_interval(height: scalar_t, lower: scalar_t, upper: scalar_t,
                    radius: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t]:
    # Substitution s ds = r dr leaves a radial endpoint difference.
    # The truncated profile gives identical endpoint primitives outside
    # the layer, even when the segment crosses its perpendicular foot.
    distance = wp.abs(height)
    if distance >= radius or lower >= upper:
        zero = scalar_t(0)
        return zero, zero, zero, zero
    chord = wp.sqrt((radius - distance) * (radius + distance))
    r0 = wp.sqrt(height * height + lower * lower)
    r1 = wp.sqrt(height * height + upper * upper)
    u0 = wp.max(scalar_t(0), (chord - wp.abs(lower)) * (chord + wp.abs(lower)) / (radius + r0))
    u1 = wp.max(scalar_t(0), (chord - wp.abs(upper)) * (chord + wp.abs(upper)) / (radius + r1))
    delta = u0 - u1
    if u0 > scalar_t(0) and u1 > scalar_t(0):
        delta = (upper - lower) * (upper + lower) / (r1 + r0)
    return delta, wp.min(r0, r1), wp.min(u0, u1), wp.max(u0, u1)


@wp.func
def tangent_layer(height: scalar_t, lower: scalar_t, upper: scalar_t,
                  radius: scalar_t, degree: int, coefficients: moments_t) -> scalar_t:
    delta, radial_min, small, large = radial_interval(height, lower, upper, radius)
    if delta == scalar_t(0):
        return scalar_t(0)

    homogeneous_sum = scalar_t(0)
    weighted_sum = scalar_t(0)
    power = scalar_t(1)
    total = scalar_t(0)
    for k in range(degree + 1):
        n = scalar_t(k + 1)
        homogeneous_sum = large * homogeneous_sum + power
        weighted_sum = large * weighted_sum + n * power
        total += coefficients[k] * (
            radial_min * homogeneous_sum + wp.abs(delta) * weighted_sum / scalar_t(k + 2)
        ) / n
        power *= small
    return delta * total


@wp.func
def tangent_kernel_trace(height: scalar_t, lower: scalar_t, upper: scalar_t,
                         kernel: wp.int32) -> scalar_t:
    """Integral of s w(sqrt(d²+s²)) ds in support units, before C₂."""
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        total += tangent_layer(height, lower, upper, layers.radii[layer],
                               layers.degree, layers.coefficients[layer])
    return total


@wp.func
def wendland_tangent_bernstein(height: scalar_t, lower: scalar_t, upper: scalar_t,
                              kernel: wp.int32) -> scalar_t:
    """Integrate the positive Wendland factorization over the radial interval."""
    one = scalar_t(1)
    exponent = int(0)
    c2 = scalar_t(0)
    c3 = scalar_t(0)
    c4 = scalar_t(0)
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        exponent = 4
        c2 = scalar_t(4)
    elif kernel == wp.static(KernelFunctions.Wendland4.value):
        exponent = 6
        c2 = scalar_t(6)
        c3 = scalar_t(35) / scalar_t(3)
    elif kernel == wp.static(KernelFunctions.Wendland6.value):
        exponent = 8
        c2 = scalar_t(8)
        c3 = scalar_t(25)
        c4 = scalar_t(32)
    else:
        return scalar_t(wp.nan)

    delta, a, ub, ua = radial_interval(height, lower, upper, one)
    if delta == scalar_t(0):
        return scalar_t(0)
    width = wp.abs(delta)

    # P(a + width*t), where P(r) = r + c2*r^2 + c3*r^3 + c4*r^4.
    p0 = a * (one + a * (c2 + a * (c3 + a * c4)))
    p1 = width * (one + a * (scalar_t(2) * c2 + a * (scalar_t(3) * c3 + a * scalar_t(4) * c4)))
    p2 = width * width * (c2 + a * (scalar_t(3) * c3 + a * scalar_t(6) * c4))
    p3 = width * width * width * (c3 + a * scalar_t(4) * c4)
    p4 = width * width * width * width * c4

    # Every degree-m Bernstein basis function integrates to 1/(m+1).
    # Multiplying by t^j advances the weight by (k+j)/(m+j+1).
    ua_power = ua * ua
    ua_power = ua_power * ua_power
    if exponent >= 6:
        ua_power *= ua * ua
    if exponent == 8:
        ua_power *= ua * ua
    endpoint_ratio = ub / ua
    weight = one
    total = scalar_t(0)
    for k in range(exponent + 1):
        f1 = scalar_t(k + 1) / scalar_t(exponent + 2)
        f2 = scalar_t(k + 2) / scalar_t(exponent + 3)
        f3 = scalar_t(k + 3) / scalar_t(exponent + 4)
        f4 = scalar_t(k + 4) / scalar_t(exponent + 5)
        total += weight * (p0 + f1 * (p1 + f2 * (p2 + f3 * (p3 + f4 * p4))))
        weight *= endpoint_ratio
    return (delta * ua_power) * (total / scalar_t(exponent + 1))


@wp.func
def first_kernel_trace(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """First tangential line moment using the finite polynomial for the requested kernel."""
    if (kernel == wp.static(KernelFunctions.Wendland2.value)
        or kernel == wp.static(KernelFunctions.Wendland4.value)
        or kernel == wp.static(KernelFunctions.Wendland6.value)):
        return wendland_tangent_bernstein(d, lo, hi, kernel)
    return tangent_kernel_trace(d, lo, hi, kernel)


@wp.func
def affine_gradient_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                         tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Boundary share of C_jk, before C₂. The closed diagonal also includes occupancy."""
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    first = tangent[k]*first_kernel_trace(d, lo, hi, kernel)
    first += normal[k]*d*kernel_interval(d*d, lo, hi, kernel)
    return -normal[j]*first


@wp.func
def segment_affine_trace(query: vec2, a: vec2, b: vec2, support: scalar_t,
                         kernel: wp.int32) -> mat22:
    """Boundary share of C - λI on segment ab in support units, before C_d.

    B_jk = -int_(ab within support) y_j k(r/h) n_k ds / h with y = s - query
    in support units and n the right-hand unit normal of ab, the outward
    normal of a solid on its left. Summed over a solid's boundary and times
    C_d this is C - λI, since K_1 y_k = -d_k W and W vanishes on the
    support boundary. A single edge's share is not symmetric.
    """
    edge = b - a
    length = wp.length(edge)
    if length == scalar_t(0):
        return mat22(scalar_t(0))
    tangent = edge / length
    normal = vec2(tangent[1], -tangent[0])
    offset = (a - query) / support
    height = wp.dot(offset, normal)
    if wp.abs(height) >= scalar_t(1):
        return mat22(scalar_t(0))
    lower = wp.dot(offset, tangent)
    upper = lower + length / support
    # int y k ds = t int s k ds + n d int k ds, with y = d n + s t.
    moment = (tangent * first_kernel_trace(height, lower, upper, kernel)
              + normal * (height * kernel_interval(height * height, lower, upper, kernel)))
    return -wp.outer(moment, normal)
