"""Elementary tangential first moment of the kernel on a straight edge."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t


@wp.func
def tangent_layer(height: scalar_t, lower: scalar_t, upper: scalar_t,
                  radius: scalar_t, degree: int, coefficients: moments_t) -> scalar_t:
    # Substitution s ds = r dr leaves a radial endpoint difference.
    # The truncated profile gives identical endpoint primitives outside
    # the layer, even when the segment crosses its perpendicular foot.
    distance = wp.abs(height)
    if distance >= radius or lower >= upper:
        return scalar_t(0)
    chord = wp.sqrt((radius - distance) * (radius + distance))
    r0 = wp.sqrt(height * height + lower * lower)
    r1 = wp.sqrt(height * height + upper * upper)
    u0 = wp.max(scalar_t(0), (chord - wp.abs(lower)) * (chord + wp.abs(lower)) / (radius + r0))
    u1 = wp.max(scalar_t(0), (chord - wp.abs(upper)) * (chord + wp.abs(upper)) / (radius + r1))
    delta = u0 - u1
    if u0 > scalar_t(0) and u1 > scalar_t(0):
        delta = (upper - lower) * (upper + lower) / (r1 + r0)
    if delta == scalar_t(0):
        return scalar_t(0)

    small = wp.min(u0, u1)
    large = wp.max(u0, u1)
    radial_min = wp.min(r0, r1)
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
