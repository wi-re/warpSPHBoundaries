"""Support-clipped side of an infinite cylinder, in units of the support radius."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.discs.factored import radial_measure
from warpSPHBoundaries.fluxbridge.math.elliptic import _rf_weighted_rd, legendre_fe


moment_pair = wp.types.vector(length=2, dtype=scalar_t)


@wp.func
def side_margin(radius: scalar_t, distance: scalar_t):
    # 1 - |R-d| without absorbing a small d when R is exactly one.
    small = wp.min(radius,distance)
    return (wp.max(scalar_t(1),small)-wp.max(radius,distance))+wp.min(scalar_t(1),small)


@wp.func
def side_parameters(radius: scalar_t, distance: scalar_t):
    # The signed far-side excess also resolves the neighbours of d+R=1.
    one = scalar_t(1)
    near = wp.abs(distance-radius)
    height_sq = side_margin(radius,distance)*(one+near)
    excess = (wp.max(radius,distance)-one)+wp.min(radius,distance)
    span = scalar_t(4)*radius*distance
    far_plus = one+radius+distance
    if excess > scalar_t(0):
        m = height_sq/span
        complement = (excess/span)*far_plus
        # 8 R sqrt(height_sq*m), keeping the plane limit finite.
        scale = (scalar_t(4)*height_sq*wp.sqrt(radius))/wp.sqrt(distance)
        return m, complement, scale, excess
    m = span/height_sq
    complement = (-excess/height_sq)*far_plus
    scale = scalar_t(8)*radius*wp.sqrt(height_sq)
    return m, complement, scale, excess


@wp.func
def side_area(radius: scalar_t, distance: scalar_t) -> scalar_t:
    """Integral of dA over the lateral surface inside the unit support ball."""
    if side_margin(radius,distance) <= scalar_t(0):
        return scalar_t(0)
    m, complement, scale, excess = side_parameters(radius,distance)
    if excess == scalar_t(0):
        return scale
    if excess < scalar_t(0):
        unused, e = legendre_fe(scalar_t(1),scalar_t(0),complement)
        return scale*e
    unused, weighted_rd = _rf_weighted_rd(scalar_t(0),scalar_t(1),complement,complement)
    return scale*(weighted_rd/scalar_t(3))


@wp.func
def side_normal(radius: scalar_t, distance: scalar_t) -> scalar_t:
    """Integral of the outward normal along the direction from the axis to the query."""
    if distance == scalar_t(0) or side_margin(radius,distance) <= scalar_t(0):
        return scalar_t(0)
    m, complement, scale, excess = side_parameters(radius,distance)
    if excess == scalar_t(0):
        return scale/scalar_t(3)
    # v=cos²(theta). The two coefficients integrate v and v*(2v-1).
    unused, moments = radial_measure(complement,scalar_t(0),scalar_t(1),moment_pair())
    sine_cosine = (moments[0]-moments[1])*scalar_t(0.5)
    if excess < scalar_t(0):
        return scale*m*sine_cosine
    return scale*(moments[0]-scalar_t(2)*m*sine_cosine)
