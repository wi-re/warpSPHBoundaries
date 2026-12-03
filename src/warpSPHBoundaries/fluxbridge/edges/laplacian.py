"""Direct scalar Laplacian edge flux in support units, before C2/h^2."""
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..types.geometry import vec2
from .line_moments import integrate_layer, tail_moments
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
def quadratic_laplacian_trace_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """Boundary part of the rigid-rotation trace, d ∫ (r w' - 2w) ds in support units.

    The dimensionless closed trace is C₂ times the oriented sum plus 4λ,
    where λ is the normalized occupancy.
    """
    if d == scalar_t(0) or wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if wp.abs(d) < radius:
            # u = R-r. Each c_k u^k contributes (k-2)c_k u^k - k R c_k u^(k-1).
            coeff = layers.coefficients[layer]
            for k in range(layers.degree):
                coeff[k] = scalar_t(k-2)*coeff[k] - scalar_t(k+1)*radius*coeff[k+1]
            coeff[layers.degree] *= scalar_t(layers.degree-2)
            total += integrate_layer(d*d, lo, hi, radius, layers.degree, coeff)
    return d*total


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
