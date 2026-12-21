"""B7 moments on a finite interval at fixed support."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.kernelFunctions.B7 import B7_C_d, B7_k
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import vec2
from ..types.terms import Term


TERMS = frozenset({Term.CRK_MOMENTS})
TERM_KERNELS = {Term.CRK_MOMENTS: frozenset({KernelFunctions.B7})}


@wp.struct
class IntervalMoments:
    """Signed CRK moments with displacement x - s, their derivatives and the norm."""

    I0: scalar_t
    I1: scalar_t
    I2: scalar_t
    D0: scalar_t
    D1: scalar_t
    D2: scalar_t
    U: scalar_t


@wp.func
def interval_limits(query: scalar_t, face: scalar_t, back: scalar_t, support: scalar_t) -> vec2:
    """Signed unit-support limits in increasing displacement order."""
    if support <= scalar_t(0):
        return vec2(scalar_t(0))
    a = (query - face) / support
    b = (query - back) / support
    one = scalar_t(1)
    return vec2(wp.clamp(wp.min(a, b), -one, one), wp.clamp(wp.max(a, b), -one, one))


@wp.func
def _radial_moments(lower: scalar_t, upper: scalar_t, with_powers: bool):
    """Integrate each B7 layer times 1, q, q² on the clipped positive side."""
    mass = scalar_t(0)
    first = scalar_t(0)
    second = scalar_t(0)
    if lower >= upper:
        return mass, first, second
    layers = kernel_layers(wp.static(KernelFunctions.B7.value))
    for layer in range(4):
        knot = layers.radii[layer]
        if lower < knot:
            # On [lower, upper] clipped at this knot, expand the sixth
            # power of the deficit in degree-six Bernstein polynomials.
            # The j-th component integrates to 1/7 times the product
            # near^(6-j) far^j. Its first two moments in the affine
            # coordinate t on [0,1] multiply by (j+1)/8 and
            # (j+1)(j+2)/72, respectively.
            end = wp.min(upper, knot)
            width = end - lower
            near = knot - lower
            far = knot - end
            if far == scalar_t(0):
                near_sq = near * near
                sum0 = near_sq * near_sq * near_sq
                sum1 = sum0
                sum2 = scalar_t(2) * sum0
            else:
                sum0 = scalar_t(1)
                sum1 = scalar_t(1)
                sum2 = scalar_t(2)
                far_power = scalar_t(1)
                for j in range(1, 7):
                    far_power = far_power * far
                    sum0 = near * sum0 + far_power
                    if with_powers:
                        sum1 = near * sum1 + scalar_t(j + 1) * far_power
                        sum2 = near * sum2 + scalar_t((j + 1) * (j + 2)) * far_power

            weight = width * layers.coefficients[layer, 6] / scalar_t(7)
            mass = mass + weight * sum0
            if with_powers:
                first = first + weight * (lower * sum0 + (width / scalar_t(8)) * sum1)
                second = second + weight * (lower * lower * sum0 + (lower * width / scalar_t(4)) * sum1
                                            + (width * width / scalar_t(72)) * sum2)
    return mass, first, second


@wp.func
def _interval_value_moments(limits: vec2, with_powers: bool):
    zero = scalar_t(0)
    lower, upper = limits[0], limits[1]
    positive0, positive1, positive2 = _radial_moments(wp.max(lower, zero), wp.max(upper, zero), with_powers)
    negative0, negative1, negative2 = _radial_moments(-wp.min(upper, zero), -wp.min(lower, zero), with_powers)
    return positive0 + negative0, positive1 - negative1, positive2 + negative2


@wp.func
def _interval_edge_values(limits: vec2):
    lower, upper = limits[0], limits[1]
    return B7_k(wp.abs(lower), 1), B7_k(wp.abs(upper), 1)


@wp.func
def _interval_gradient_norm(limits: vec2, lower_value: scalar_t, upper_value: scalar_t) -> scalar_t:
    if limits[0] < scalar_t(0) and limits[1] > scalar_t(0):
        peak = B7_k(scalar_t(0), 1)
        return (peak - lower_value) + (peak - upper_value)
    return wp.abs(upper_value - lower_value)


@wp.func
def occupancy(limits: vec2) -> scalar_t:
    mass, first, second = _interval_value_moments(limits, False)
    return B7_C_d(1) * mass


@wp.func
def support_integrals(limits: vec2, support: scalar_t):
    if limits[0] >= limits[1]:
        return scalar_t(0), scalar_t(0)
    lower_value, upper_value = _interval_edge_values(limits)
    gradient_norm = _interval_gradient_norm(limits, lower_value, upper_value)
    return occupancy(limits), (B7_C_d(1) / support) * gradient_norm


@wp.func
def moments(limits: vec2, support: scalar_t) -> IntervalMoments:
    result = IntervalMoments()
    lower, upper = limits[0], limits[1]
    if lower >= upper:
        return result

    mass, first, second = _interval_value_moments(limits, True)
    lower_value, upper_value = _interval_edge_values(limits)
    scale = B7_C_d(1)
    result.I0 = scale * mass
    result.I1 = (scale * support) * first
    result.I2 = (scale * support * support) * second
    # The derivative of the whole integrand, including the displacement
    # power, is the difference of its values at the two solid endpoints.
    result.D0 = (scale / support) * (upper_value - lower_value)
    upper_first = upper * upper_value
    lower_first = lower * lower_value
    result.D1 = scale * (upper_first - lower_first)
    result.D2 = (scale * support) * (upper * upper_first - lower * lower_first)
    result.U = (scale / support) * _interval_gradient_norm(limits, lower_value, upper_value)
    return result
