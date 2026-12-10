"""Compact Hessian and projected-viscosity shares. Powers include both tensor axes."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import mat22, vec2
from .laplacian import laplacian_flux
from .occupancy import LocalContour, directed_edge_chart
from .surface_moments import cutoff_tangent
from .spatial_moments import clipped_line, compact_moment, radial_coefficients

trace_powers_t = wp.types.vector(length=13, dtype=scalar_t)
vec3 = wp.types.vector(length=3, dtype=scalar_t)
vec4 = wp.types.vector(length=4, dtype=scalar_t)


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
    """Compact flux on a directed edge, before the occupied-angle contribution.

    The projected profile has sign w'/r and the scalar Morris profile is -w'/r.
    A projected component uses axes j,k in world space. Multiply the moment by C₂/h².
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
    result = zero
    for layer in range(layers.count):
        radius = layers.radii[layer]
        line = clipped_line(d, lo, hi, radius)
        if line.hi > line.lo:
            poly = radial_coefficients(radius, layers.degree, layers.coefficients[layer])
            result += poly[0] * viscosity_angular_interval(d, line.lo, line.hi, line.signed_angle,
                                                           line.r0, line.r1, projected, trace_weight,
                                                           normal_weight, cross_weight)

            # V_j = d ∫ r^(j-2). NN_j = d² V_(j-2); TN_j uses s ds = r dr.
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
    return result


@wp.func
def occupied_tensor_component(contour: LocalContour, angle: scalar_t, j: int, k: int) -> scalar_t:
    """Integral of e_j e_k over the occupied unit directions in world axes."""
    half = scalar_t(0.5)
    value = scalar_t(0)
    a = contour.outgoing
    b = contour.incoming
    if j == k:
        value = half*angle
        if contour.on_contour:
            sign = scalar_t(1 - 2*j)
            value += half*sign*(b[0]*b[1] - a[0]*a[1])
    elif contour.on_contour:
        value = half*(b[1]*b[1] - a[1]*a[1])
    return value


@wp.func
def affine_angular_contraction(second: vec3, third: vec4, value: vec2, gradient: mat22) -> vec2:
    """Contract the symmetric angular tensors, with components in ascending normal degree."""
    mixed = gradient[0, 1] + gradient[1, 0]
    return vec2(
        second[0]*value[0] + second[1]*value[1]
        + third[0]*gradient[0, 0] + third[1]*mixed + third[2]*gradient[1, 1],
        second[1]*value[0] + second[2]*value[1]
        + third[1]*gradient[0, 0] + third[2]*mixed + third[3]*gradient[1, 1],
    )


@wp.func
def third_angle_primitive(t: scalar_t, n: scalar_t) -> vec4:
    """Angular antiderivative in the (direction of increasing angle, polar origin) chart."""
    tn = t*t*t / scalar_t(3)
    nn = n*n*n / scalar_t(3)
    return vec4(nn - n, tn, -nn, t - tn)


@wp.func
def projected_affine_edge(query: vec2, a: vec2, b: vec2, support: scalar_t,
                          kernel: int, value: vec2, gradient: mat22) -> vec2:
    """Compact two-sided projected force share in support units; uses the signed W_r profile."""
    d, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    zero = scalar_t(0)
    if d == zero or wp.abs(d) >= scalar_t(1) or hi <= lo:
        return vec2(zero)
    normal = vec2(tangent[1], -tangent[0])
    chart = wp.matrix_from_cols(tangent, normal)
    layers = kernel_layers(kernel)
    second = vec3(zero)
    third = vec4(zero)
    d2 = d*d
    d3 = d2*d
    for layer in range(layers.count):
        radius = layers.radii[layer]
        line = clipped_line(d, lo, hi, radius)
        if line.hi <= line.lo:
            continue
        r0, r1 = line.r0, line.r1
        poly = radial_coefficients(radius, layers.degree, layers.coefficients[layer])
        n0, n1 = d/r0, d/r1
        s0, s1 = line.lo/r0, line.hi/r1
        log_ratio = wp.log(r1/r0)
        traces = trace_powers_t()
        traces[0] = line.signed_angle
        traces[1] = d * line.inverse
        traces[2] = d * (line.hi-line.lo)
        nn = (line.signed_angle + s1*n1 - s0*n0) * scalar_t(0.5)
        tn = (n0-n1) * (n0+n1) * scalar_t(0.5)
        second += poly[0] * vec3(traces[0]-nn, tn, nn)
        nn, tn = d*(s1-s0), d*(n0-n1)
        second += poly[1] * vec3(traces[1]-nn, tn, nn)
        nn, tn = d2*traces[0], d2*log_ratio
        second += poly[2] * vec3(traces[2]-nn, tn, nn)
        # The cubic compact primitive is Σ c_j [j r^(j+1)+R^(j+1)]/(j+1).
        # Accumulate all constant terms before applying the shared angular endpoints.
        radial_mass = zero
        radius_power = radius
        start_power = scalar_t(1)
        end_power = scalar_t(1)
        for k in range(1, layers.degree + 2):
            coefficient = poly[k-1] / scalar_t(k)
            radial_mass += coefficient * radius_power
            radius_power *= radius
            if k >= 3:
                start_power *= r0
                end_power *= r1
                order = scalar_t(k-2)
                traces[k] = (d*(line.hi*end_power-line.lo*start_power)
                             + order*d2*traces[k-2]) / (order+scalar_t(1))
                if k <= layers.degree:
                    nn = d2 * traces[k-2]
                    tn = d2 * (end_power-start_power) / order
                    second += poly[k] * vec3(traces[k]-nn, tn, nn)
            if k >= 2:
                nnn = d2*(s1-s0)
                tnn = d2*(n0-n1)
                if k == 3:
                    nnn = d3 * traces[0]
                    tnn = d3 * log_ratio
                elif k > 3:
                    nnn = d3 * traces[k-3]
                    tnn = d3 * (end_power/r1-start_power/r0) / scalar_t(k-3)
                tt_n = d * traces[k-1] - nnn
                ttt = d * (end_power*r1-start_power*r0) / scalar_t(k-1) - tnn
                third += (scalar_t(k-1)*coefficient) * vec4(ttt, tt_n, tnn, nnn)
        third += radial_mass * (third_angle_primitive(s1,n1)-third_angle_primitive(s0,n0))
    return chart * affine_angular_contraction(second, third, wp.transpose(chart)*value,
                                               wp.transpose(chart)*gradient*chart)


@wp.func
def projected_affine_origin(contour: LocalContour, angle: scalar_t, kernel: int,
                            value: vec2, gradient: mat22) -> vec2:
    """Occupied-direction correction to the compact projected shares, in world axes."""
    zero = scalar_t(0)
    if angle == zero:
        return vec2(zero)
    work = vec3(occupied_tensor_component(contour, angle, 0, 0),
                occupied_tensor_component(contour, angle, 0, 1),
                occupied_tensor_component(contour, angle, 1, 1))
    second = -eval_k(zero, 2, kernel) * work
    third = vec4(zero)
    if contour.on_contour:
        layers = kernel_layers(kernel)
        radial_mass = zero
        for layer in range(layers.count):
            radius = layers.radii[layer]
            power = radius
            for k in range(layers.degree+1):
                radial_mass += layers.coefficients[layer,k] * power / scalar_t(k+1)
                power *= radius
        a, b = contour.outgoing, contour.incoming
        # The (x,y) edge chart uses clockwise coordinates. The occupied
        # sector is counterclockwise, so swap the endpoint order here.
        third = -radial_mass * (third_angle_primitive(a[0],a[1])-third_angle_primitive(b[0],b[1]))
    return affine_angular_contraction(second, third, value, gradient)


@wp.func
def hessian_component_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                           tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Edge flux of ∂_k w along normal component j, before C₂/h²."""
    normal_derivative = laplacian_flux(d, lo, hi, kernel)
    tangent_derivative = -cutoff_tangent(d, lo, hi, kernel)
    return normal[j]*(normal[k]*normal_derivative + tangent[k]*tangent_derivative)
