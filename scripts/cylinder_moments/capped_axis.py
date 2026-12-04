"""Coaxial mass and axial query gradient of a filled cylinder, in support units."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.axis import cylinder_axis_occupancy
from warpSPHBoundaries.fluxbridge.discs.factored import poly
from warpSPHBoundaries.fluxbridge.edges.line_moments import integrate_layer
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t


# Integrating r W(r) raises the highest layer degree (11) by two.
CapTail = wp.types.vector(length=14, dtype=scalar_t)


@wp.func
def radial_tail(knot: scalar_t, degree: int, profile: poly, shape: poly):
    """Coefficients of integral from r to knot of s P(s) ds in u=knot-r."""
    tail = type(shape)()
    for j in range(degree + 1):
        tail[j+1] += knot * profile[j] / scalar_t(j+1)
        tail[j+2] -= profile[j] / scalar_t(j+2)
    return tail


@wp.func
def _tail_coefficients(knot: scalar_t, degree: int, profile: moments_t):
    return radial_tail(knot, degree, profile, CapTail())


@wp.func
def _cap_slice(radius: scalar_t, z: scalar_t, knot: scalar_t, degree: int, tail: poly):
    height = wp.abs(z)
    if height >= knot:
        return scalar_t(0)
    inner = knot - height
    width = inner
    if radius < knot:
        # Rationalize hypot(R,z)-|z|, scaling before squaring.
        if height <= radius:
            ratio = height / radius
            width = radius / (wp.sqrt(scalar_t(1) + ratio*ratio) + ratio)
        else:
            ratio = radius / height
            width = radius * (ratio / (wp.sqrt(scalar_t(1) + ratio*ratio) + scalar_t(1)))
        width = wp.min(inner, width)
    outer = inner - width
    # Divided polynomial difference (T(inner)-T(outer))/(inner-outer).
    polynomial = tail[degree]
    divided = scalar_t(0)
    for j in range(degree):
        divided = inner * divided + polynomial
        polynomial = outer * polynomial + tail[degree-1-j]
    return width * divided


@wp.func
def capped_axis_gradient_z(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int):
    """Return h G_z. The lower outward normal points in the negative axial direction."""
    if radius == scalar_t(0) or upper <= lower:
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for i in range(layers.count):
        knot = layers.radii[i]
        tail = _tail_coefficients(knot, layers.degree, layers.coefficients[i])
        total += (_cap_slice(radius, lower, knot, layers.degree+2, tail)
                  - _cap_slice(radius, upper, knot, layers.degree+2, tail))
    return scalar_t(2) * scalar_t(wp.pi) * eval_C_d(3, kernel) * total


@wp.func
def capped_axis_occupancy(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int):
    """Integrate both radial endpoints of the cap slice over its axial interval."""
    if radius == scalar_t(0) or upper <= lower or lower >= scalar_t(1) or upper <= scalar_t(-1):
        return scalar_t(0)
    if lower <= scalar_t(-1) and upper >= scalar_t(1):
        return cylinder_axis_occupancy(radius, scalar_t(1), kernel)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for i in range(layers.count):
        knot = layers.radii[i]
        tail = _tail_coefficients(knot, layers.degree, layers.coefficients[i])
        mass = integrate_layer(scalar_t(0), lower, upper, knot, layers.degree+2, tail)
        if radius < knot:
            mass -= integrate_layer(radius*radius, lower, upper, knot, layers.degree+2, tail)
        total += mass
    return scalar_t(2) * scalar_t(wp.pi) * eval_C_d(3, kernel) * total
