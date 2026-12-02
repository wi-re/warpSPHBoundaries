"""Kernel and derivative traces on an offset line inside the disc lens."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.affine_trace import tangent_kernel_trace
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval
from warpSPHBoundaries.fluxbridge.edges.laplacian import laplacian_flux
from warpSPHBoundaries.fluxbridge.edges.spatial_moments import radial_coefficients
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.struct
class CutoffValues:
    length: scalar_t
    w: scalar_t
    yw: vec2
    k1: scalar_t
    yk1: vec2
    tangent_k1: scalar_t


@wp.func
def radial_line_k1(lower: scalar_t, upper: scalar_t, kernel: int) -> scalar_t:
    """K1 trace on one positive-radius ray, without normalization."""
    layers = kernel_layers(kernel)
    total = scalar_t(0)
    p = moments_t()
    for i in range(layers.count):
        radius = layers.radii[i]
        inner = scalar_t(0)
        if i+1 < layers.count:
            inner = layers.radii[i+1]
        p += radial_coefficients(radius,layers.degree,layers.coefficients[i])
        a = wp.max(lower,inner)
        b = wp.min(upper,radius)
        if b > a:
            # The innermost polynomial has W'(0) = 0 for every supported kernel.
            if inner > scalar_t(0):
                total -= p[1]*wp.log(b/a)
            difference = scalar_t(1)
            power = scalar_t(1)
            for n in range(2,layers.degree+1):
                total -= scalar_t(n)*p[n]*(b-a)*difference/scalar_t(n-1)
                power *= a
                difference = b*difference+power
    return total


@wp.func
def cutoff_endpoint_difference(rho: scalar_t, d: scalar_t, normal: vec2,
                               height: scalar_t, solid_chord: scalar_t,
                               lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """W at the two clipped endpoints, differenced before losing a small radius gap."""
    zero = scalar_t(0)
    two = scalar_t(2)
    nx = normal[0]
    ny = normal[1]
    radial_shift = d*(two*height*nx+d*(nx*nx-ny*ny))
    split = two*d*ny*solid_chord
    r0 = wp.sqrt(height*height+lo*lo)
    r1 = wp.sqrt(height*height+hi*hi)
    layers = kernel_layers(kernel)
    total = zero
    for i in range(layers.count):
        radius = layers.radii[i]
        # For either original disc chord endpoint,
        # radius²-r_end²=(radius²-rho²)+radial_shift +/- split.
        # The positive part also performs the kernel-radius clipping.
        gap = (radius-rho)*(radius+rho)+radial_shift
        u0 = wp.max(zero,(gap+split)/(radius+r0))
        u1 = wp.max(zero,(gap-split)/(radius+r1))
        delta = u0-u1
        if u0 > zero and u1 > zero:
            delta = two*split/(r0+r1)
        largest = wp.max(u0,u1)
        smallest = wp.min(u0,u1)
        power = scalar_t(1)
        difference = scalar_t(1)
        weight = zero
        for k in range(1,layers.degree+1):
            weight += layers.coefficients[i,k]*difference
            power *= smallest
            difference = largest*difference+power
        total += delta*weight
    return total


@wp.func
def cutoff_trace(rho: scalar_t, d: scalar_t, normal: vec2, height: scalar_t,
                 kernel: int) -> CutoffValues:
    """Trace on a unit-normal line normal dot y = height, inside disc and support."""
    result = CutoffValues()
    zero = scalar_t(0)
    one = scalar_t(1)
    tangent = vec2(-normal[1],normal[0])
    distance = wp.abs(height)
    solid_distance = wp.abs(height+d*normal[0])
    if distance >= one or solid_distance >= rho:
        return result
    chord = wp.sqrt((one-distance)*(one+distance))
    solid_chord = wp.sqrt((rho-solid_distance)*(rho+solid_distance))
    centre = -d*tangent[0]
    lower = wp.max(-chord,centre-solid_chord)
    upper = wp.min(chord,centre+solid_chord)
    if lower >= upper:
        return result

    norm = eval_C_d(2,kernel)
    result.length = upper-lower
    result.w = norm*kernel_interval(height*height,lower,upper,kernel)
    tangent_w = norm*tangent_kernel_trace(height,lower,upper,kernel)
    result.yw = height*result.w*normal+tangent_w*tangent
    if height != zero:
        result.k1 = -norm*laplacian_flux(height,lower,upper,kernel)/height
    else:
        result.k1 = norm*(radial_line_k1(wp.max(zero,lower),upper,kernel)
                          +radial_line_k1(wp.max(zero,-upper),-lower,kernel))
    result.tangent_k1 = norm*cutoff_endpoint_difference(rho,d,normal,height,solid_chord,lower,upper,kernel)
    result.yk1 = height*result.k1*normal+result.tangent_k1*tangent
    return result


@wp.func
def store_cutoff(out: wp.array2d(dtype=scalar_t), row: int, start: int, line: CutoffValues):
    out[row,start] = line.length
    out[row,start+1] = line.w
    out[row,start+2] = line.yw[0]
    out[row,start+3] = line.yw[1]
    out[row,start+4] = line.k1
    out[row,start+5] = line.yk1[0]
    out[row,start+6] = line.yk1[1]
    out[row,start+7] = line.tangent_k1
