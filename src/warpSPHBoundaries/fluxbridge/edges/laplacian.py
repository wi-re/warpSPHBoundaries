"""Direct scalar Laplacian edge flux in support units, before C2/h^2."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import vec2
from .affine_trace import first_kernel_trace
from .line_moments import integrate_layer, laplacian_layer_traces, tail_moments
from .occupancy import directed_edge_chart
from .spatial_moments import compact_moment


@wp.func
def laplacian_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    if d == scalar_t(0) or wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    # w'(r)/r is a positive radial polynomial times a signed deficit power.
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        v, u, t, t1, t2 = tail_moments(d, lo, hi, scalar_t(1), 3)
        return -scalar_t(20)*d*t
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        v, u, t, t1, t2 = tail_moments(d, lo, hi, scalar_t(1), 5)
        return -(scalar_t(56)/scalar_t(3))*d*(t+scalar_t(5)*(t-t1))
    if kernel == wp.static(KernelFunctions.Wendland6.value):
        v, u, t, t1, t2 = tail_moments(d, lo, hi, scalar_t(1), 7)
        rt = t-t1
        rrt = rt-(t1-t2)
        return -d*(scalar_t(22)*t+scalar_t(154)*rt+scalar_t(352)*rrt)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if wp.abs(d) < radius:
            v, u, t, t1, t2 = tail_moments(d, lo, hi, radius, layers.degree-1)
            total -= layers.coefficients[layer,layers.degree]*u
    return d*scalar_t(layers.degree)*total


@wp.func
def laplacian_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    """Weighted compact flux for the planar Laplacian: Δ r^j = j² r^(j-2)."""
    return compact_moment(d,lo,hi,kernel,t,n,-2,0,0,1)


@wp.func
def radial_trace(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                 derivative_weight: scalar_t, value_weight: scalar_t) -> scalar_t:
    """Integral of derivative_weight * r w' - value_weight * w along the line."""
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if wp.abs(d) < radius:
            # In u = R-r, r d(u^k)/dr = k*u^k - k*R*u^(k-1).
            coeff = layers.coefficients[layer]
            for k in range(layers.degree):
                coeff[k] = ((derivative_weight*scalar_t(k) - value_weight)*coeff[k]
                            - derivative_weight*scalar_t(k+1)*radius*coeff[k+1])
            coeff[layers.degree] *= derivative_weight*scalar_t(layers.degree) - value_weight
            total += integrate_layer(d*d, lo, hi, radius, layers.degree, coeff)
    return total


@wp.func
def quadratic_radial_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                          derivative_weight: scalar_t, value_weight: scalar_t) -> scalar_t:
    if d == scalar_t(0):
        return scalar_t(0)
    return d * radial_trace(d, lo, hi, kernel, derivative_weight, value_weight)


@wp.func
def segment_first_laplacian_flux(query: vec2, a: vec2, b: vec2, support: scalar_t,
                                kernel: wp.int32) -> vec2:
    """Green boundary term y ∂_n w - w n in the unit-support chart."""
    d, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return vec2(scalar_t(0))
    r0 = wp.min(scalar_t(1), wp.sqrt(d*d + lo*lo))
    r1 = wp.min(scalar_t(1), wp.sqrt(d*d + hi*hi))
    w0, w1 = eval_k(r0, 2, kernel), eval_k(r1, 2, kernel)
    normal = vec2(tangent[1], -tangent[0])
    # Along the edge, d²w'/r - w = rw' - ∂_s(sw).
    normal_flux = radial_trace(d, lo, hi, kernel, scalar_t(1), scalar_t(0))
    normal_flux -= hi*w1 - lo*w0
    return (d*(w1 - w0))*tangent + normal_flux*normal


@wp.func
def segment_affine_laplacian_flux(query: vec2, a: vec2, b: vec2, support: scalar_t,
                                 kernel: int) -> tuple[scalar_t, vec2]:
    """Zeroth and first Laplacian flux with a shared chord recurrence per layer."""
    d, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    zero = scalar_t(0)
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return zero, vec2(zero)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan), vec2(scalar_t(wp.nan))
    flux = scalar_t(0)
    normal_flux = scalar_t(0)
    jump = scalar_t(0)
    for layer in range(layers.count):
        constant, first, value_jump = laplacian_layer_traces(
            d, lo, hi, layers.radii[layer], layers.degree, layers.coefficients[layer])
        flux += constant
        normal_flux += first
        jump += value_jump
    normal = vec2(tangent[1], -tangent[0])
    return flux, (d * jump) * tangent + normal_flux * normal


@wp.func
def quadratic_laplacian_trace_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """Rigid-rotation boundary flux. The closed trace adds 4λ to C₂ times the edge sum."""
    return quadratic_radial_flux(d, lo, hi, kernel, scalar_t(1), scalar_t(2))


@wp.func
def quadratic_laplacian_component_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                                       tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Green boundary flux for y_j y_k. The closed diagonal adds 2λ after normalization."""
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    tt = tangent[j]*tangent[k]
    nn = normal[j]*normal[k]
    mixed = tangent[j]*normal[k] + normal[j]*tangent[k]
    w0 = eval_k(wp.min(scalar_t(1), wp.sqrt(d*d + lo*lo)), 2, kernel)
    w1 = eval_k(wp.min(scalar_t(1), wp.sqrt(d*d + hi*hi)), 2, kernel)
    flux = quadratic_radial_flux(d, lo, hi, kernel, nn, scalar_t(j == k))
    flux += d*(tt-nn)*(hi*w1-lo*w0)
    return flux + mixed*(d*d*(w1-w0) - first_kernel_trace(d, lo, hi, kernel))


@wp.func
def segment_laplacian_flux(query: vec2, a: vec2, b: vec2, support: scalar_t,
                           kernel: wp.int32) -> scalar_t:
    """Constant Laplacian flux of segment ab in support units, before C_d/h^2.

    The height is y . n with y = s - query and n the right-hand unit normal
    of ab, the outward normal of a solid on its left. Summed over a solid's
    boundary this gives int_S Delta_x W dV / (C_d/h^2).
    """
    edge = b - a
    length = wp.length(edge)
    if length == scalar_t(0):
        return scalar_t(0)
    tangent = edge / length
    offset = (a - query) / support
    height = offset[0] * tangent[1] - offset[1] * tangent[0]
    start = wp.dot(offset, tangent)
    return laplacian_flux(height, start, start + length / support, kernel)
