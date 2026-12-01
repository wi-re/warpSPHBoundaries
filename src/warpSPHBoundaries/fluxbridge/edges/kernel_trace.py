"""Scalar kernel trace and outward normal flux along a directed straight edge."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import vec2
from .line_moments import integrate_layer


@wp.func
def kernel_interval(d2: scalar_t, start: scalar_t, end: scalar_t, kernel: wp.int32) -> scalar_t:
    """Dimensionless integral of the kernel profile over a tangent-coordinate interval."""
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        total = total + integrate_layer(d2, start, end, layers.radii[layer], layers.degree,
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
    return kernel_interval(d2, start, start + length / support, kernel)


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
