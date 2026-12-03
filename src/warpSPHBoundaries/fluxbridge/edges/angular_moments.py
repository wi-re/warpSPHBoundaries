"""Compact Hessian and projected-viscosity shares. Powers include both tensor axes."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import vec2
from .laplacian import laplacian_flux
from .line_moments import signed_chord_angle
from .surface_moments import cutoff_tangent
from .spatial_moments import clipped_line, compact_moment, radial_coefficients


@wp.func
def projected_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    if t+n < 2:
        return scalar_t(wp.nan)
    return compact_moment(d,lo,hi,kernel,t,n,-4,0,1,0)


@wp.func
def hessian_radial_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    if t+n < 2:
        return scalar_t(wp.nan)
    return compact_moment(d,lo,hi,kernel,t,n,-4,0,-1,1)


@wp.func
def viscosity_angular_interval(d: scalar_t, lo: scalar_t, hi: scalar_t, angle: scalar_t,
                               r0: scalar_t, r1: scalar_t, projected: bool,
                               trace_weight: scalar_t, normal_weight: scalar_t,
                               cross_weight: scalar_t) -> scalar_t:
    """Contract the constant radial profile with the subtended angle."""
    result = trace_weight * angle
    if projected:
        n0 = d / r0
        n1 = d / r1
        nn = (angle + ((hi / r1) * n1 - (lo / r0) * n0)) * scalar_t(0.5)
        tn = (n0 - n1) * (n0 + n1) * scalar_t(0.5)
        result += normal_weight * nn + cross_weight * tn
    return result


@wp.func
def viscosity_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, projected: bool,
                   tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Regular flux on the whole directed edge; multiply by C₂/h² after summing.

    The projected profile has sign w'/r and the scalar Morris profile is -w'/r.
    A projected component uses axes j,k in world space.
    """
    zero = scalar_t(0)
    if d == zero or hi <= lo:
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    trace_weight = scalar_t(-1)
    normal_weight = zero
    cross_weight = zero
    if projected:
        trace_weight = tangent[j] * tangent[k]
        normal_weight = normal[j] * normal[k] - trace_weight
        cross_weight = tangent[j] * normal[k] + normal[j] * tangent[k]

    d2 = d * d
    r0 = wp.sqrt(d2 + lo * lo)
    r1 = wp.sqrt(d2 + hi * hi)
    full = viscosity_angular_interval(d, lo, hi, signed_chord_angle(d, lo, hi), r0, r1, projected,
                                      trace_weight, normal_weight, cross_weight)
    result = zero
    for layer in range(layers.count):
        radius = layers.radii[layer]
        poly = radial_coefficients(radius, layers.degree, layers.coefficients[layer])
        line = clipped_line(d, lo, hi, radius)
        outside = full
        if line.hi > line.lo:
            if lo == line.lo and hi == line.hi:
                outside = zero
            else:
                outside -= viscosity_angular_interval(d, line.lo, line.hi, line.signed_angle,
                                                      line.r0, line.r1, projected, trace_weight,
                                                      normal_weight, cross_weight)

            # V_j = d ∫ r^(j-2). NN_j = d² V_(j-2); TN_j uses s ds = r dr.
            # The radial constant is cancelled analytically inside the layer.
            trace_odd = d * line.inverse
            first = trace_weight * trace_odd
            if projected:
                n0 = d / line.r0
                n1 = d / line.r1
                first += (normal_weight * d * (line.hi / line.r1 - line.lo / line.r0)
                          + cross_weight * d * (n0 - n1))
            result += poly[1] * first

            trace_even = d * (line.hi - line.lo)
            second = trace_weight * trace_even
            if projected:
                second += (normal_weight * d2 * line.signed_angle
                           + cross_weight * d2 * (wp.log(line.r1) - wp.log(line.r0)))
            result += poly[2] * second

            p0 = scalar_t(1)
            p1 = scalar_t(1)
            for power in range(3, layers.degree + 1):
                p0 *= line.r0
                p1 *= line.r1
                lower = trace_even
                if power % 2 != 0:
                    lower = trace_odd
                n = scalar_t(power - 2)
                trace = (d * (line.hi * p1 - line.lo * p0) + n * d2 * lower) / (n + scalar_t(1))
                value = trace_weight * trace
                if projected:
                    value += normal_weight * d2 * lower + cross_weight * d2 * (p1 - p0) / n
                result += poly[power] * value
                if power % 2 == 0:
                    trace_even = trace
                else:
                    trace_odd = trace
        result -= poly[0] * outside
    return result


@wp.func
def hessian_component_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                           tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Edge flux of ∂_k w along normal component j, before C₂/h²."""
    normal_derivative = laplacian_flux(d, lo, hi, kernel)
    tangent_derivative = -cutoff_tangent(d, lo, hi, kernel)
    return normal[j]*(normal[k]*normal_derivative + tangent[k]*tangent_derivative)
