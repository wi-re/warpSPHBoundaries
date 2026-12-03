"""Wendland2 occupancy, transverse query gradient and direct Laplacian at unit support."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer
from cylinder_moments.capped_axis import CapTail, capped_axis_occupancy, radial_tail
from cylinder_moments.capped_side_period import SIDE_GRADIENT, SIDE_LAPLACIAN, SIDE_OCCUPANCY, side_prefix
from cylinder_moments.capped_volume import capped_support_volume
from cylinder_moments.coaxial import coaxial_constant_laplacian


@wp.func
def _side_flux(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t, term: int):
    """Even axial integrands use a signed difference of positive-height prefixes."""
    gap = wp.abs(distance-radius)
    limit = wp.sqrt((scalar_t(1)-gap)*(scalar_t(1)+gap))
    if lower >= limit or upper <= -limit:
        return scalar_t(0)
    # Use the exact saturated prefix when the cap is beyond the reachable
    # side. Feeding sqrt(1-gap²) back into a squared test can unsaturate it.
    lo = wp.where(lower <= -limit,-scalar_t(1),lower)
    hi = wp.where(upper >= limit,scalar_t(1),upper)
    if lo == -hi:
        return scalar_t(2)*side_prefix(radius,distance,hi,term)
    total = scalar_t(0)
    if hi != scalar_t(0):
        total = wp.sign(hi)*side_prefix(radius,distance,wp.abs(hi),term)
    if lo != scalar_t(0):
        total -= wp.sign(lo)*side_prefix(radius,distance,wp.abs(lo),term)
    return total


@wp.func
def _cap_flux(radius: scalar_t, distance: scalar_t, z: scalar_t, tail: CapTail, degree: int):
    """Outward upper-cap flux for the vector q P(r), before kernel normalization."""
    c = wp.abs(z)
    if c == scalar_t(0) or c >= scalar_t(1):
        return scalar_t(0)
    delta, gap, far_xy, near, far = _cap_geometry(radius, distance, c)
    value, unused_rf, unused_moments, unused_pole, unused_whole = _cap_layer(
        radius, distance, c, delta, gap, far_xy, near, far, scalar_t(1), degree, tail,
        scalar_t(0), CapTail(), scalar_t(0), False,
    )
    return z * value


@wp.func
def _both_caps(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t,
               tail: CapTail, degree: int):
    top = _cap_flux(radius,distance,upper,tail,degree)
    if lower == -upper:
        return scalar_t(2)*top
    return top-_cap_flux(radius,distance,lower,tail,degree)


@wp.func
def capped_wendland2_gradient_x(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """h G_x, with the positive transverse axis pointing towards the cylinder axis."""
    if radius <= scalar_t(0) or distance == scalar_t(0) or upper <= lower or wp.abs(distance-radius) >= scalar_t(1):
        return scalar_t(0)
    return eval_C_d(3,wp.static(KernelFunctions.Wendland2.value))*_side_flux(
        radius,distance,lower,upper,wp.static(SIDE_GRADIENT))


@wp.func
def _occupancy_from_side(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t, side: scalar_t):
    one = scalar_t(1)
    # q P has divergence W/C - 1/14 and vanishes on the support sphere.
    # Coefficients of P=(integral_0^r s² W(s)/C ds)/r³ - 1/42 in powers of 1-r.
    profile = CapTail()
    profile[1] = one/scalar_t(14)
    profile[2] = one/scalar_t(7)
    profile[3] = scalar_t(5)/scalar_t(21)
    profile[4] = scalar_t(5)/scalar_t(14)
    profile[5] = -scalar_t(.5)
    tail = radial_tail(one,5,profile,CapTail())
    flux = _both_caps(radius,distance,lower,upper,tail,7)
    flux += side
    volume = capped_support_volume(radius,distance,lower,upper)
    return eval_C_d(3,wp.static(KernelFunctions.Wendland2.value))*(flux+volume/scalar_t(14))


@wp.func
def capped_wendland2_occupancy(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """Integral of W over the intersection of the filled cylinder and the support ball."""
    zero,one = scalar_t(0),scalar_t(1)
    if radius <= zero or upper <= lower or upper <= -one or lower >= one or distance-radius >= one:
        return zero
    if radius-distance >= one:
        if lower <= -one and upper >= one:
            return one
        return capped_axis_occupancy(one,lower,upper,wp.static(KernelFunctions.Wendland2.value))
    if distance == zero:
        return capped_axis_occupancy(radius,lower,upper,wp.static(KernelFunctions.Wendland2.value))
    side = _side_flux(radius,distance,lower,upper,wp.static(SIDE_OCCUPANCY))
    return _occupancy_from_side(radius,distance,lower,upper,side)


@wp.func
def _laplacian_from_side(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t, side: scalar_t):
    # The radial tail of P=W'/r is -W (all profiles here omit C).
    tail = CapTail()
    tail[4] = -scalar_t(5)
    tail[5] = scalar_t(4)
    flux = _both_caps(radius,distance,lower,upper,tail,5)
    flux += side
    return eval_C_d(3,wp.static(KernelFunctions.Wendland2.value))*flux


@wp.func
def capped_wendland2_laplacian(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """h² times the integrated direct Laplacian, using the flux of grad W."""
    zero,one = scalar_t(0),scalar_t(1)
    if radius <= zero or upper <= lower or upper <= -one or lower >= one or distance-radius >= one:
        return zero
    if radius-distance >= one:
        return coaxial_constant_laplacian(one,lower,upper,wp.static(KernelFunctions.Wendland2.value))
    if distance == zero:
        return coaxial_constant_laplacian(radius,lower,upper,wp.static(KernelFunctions.Wendland2.value))
    side = _side_flux(radius,distance,lower,upper,wp.static(SIDE_LAPLACIAN))
    return _laplacian_from_side(radius,distance,lower,upper,side)
