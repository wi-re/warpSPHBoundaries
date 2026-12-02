"""Conditioning experiment for exact disc gradient and Laplacian arc moments at h=1."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_dkdq
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.elliptic import _rf_weighted_rd
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers, moments_t

# Slot n+1 stores the half-angle integral of r**n for n=-1,...,13.
arc_powers = wp.types.vector(length=15, dtype=scalar_t)


@wp.func
def interval_powers(near: scalar_t, far: scalar_t, span: scalar_t, q: scalar_t, degree: int):
    one = scalar_t(1)
    sine = one
    cosine = scalar_t(0)
    if q < far:
        sine = wp.sqrt(wp.min(one,(q-near)*(q+near)/span))
        cosine = wp.sqrt(wp.min(one,(far-q)*(far+q)/span))
    m = arc_powers()
    m[1] = wp.atan2(sine,cosine)
    if near == scalar_t(0):
        # The singular M[-1] occurs only multiplied by the zero contact gap.
        m[2] = far*sine*sine/(one+cosine)
    else:
        v = near/q
        z = v*v
        rf, weighted_rd = _rf_weighted_rd(z*cosine*cosine,one,z,z)
        m[0] = sine*rf/q
        m[2] = sine*q*(z*rf+(one-z)*weighted_rd/scalar_t(3))

    a = near*near
    b = far*far
    endpoint = span*sine*cosine
    for p in range(degree+1):
        order = scalar_t(p)
        lower = scalar_t(0)
        if p > 0:
            lower = order*a*b*m[p-1]
        m[p+3] = ((order+one)*(a+b)*m[p+1]-lower-endpoint)/(order+scalar_t(2))
        endpoint *= q
    return m


@wp.func
def radial_coefficients(layers: KernelLayers, index: int):
    # Translate the finite layer polynomial from u=knot-r to r by Horner.
    c = moments_t()
    for level in range(layers.degree+1):
        for j in range(level,0,-1):
            c[j] = layers.radii[index]*c[j]-c[j-1]
        c[0] = layers.radii[index]*c[0]+layers.coefficients[index,layers.degree-level]
    return c


@wp.func
def disc_arc(rho: scalar_t, d: scalar_t, kernel: int):
    zero = scalar_t(0)
    near = wp.abs(rho-d)
    if near >= scalar_t(1):
        return zero, zero
    norm = eval_C_d(2,kernel)
    if d == zero:
        lap = scalar_t(2)*scalar_t(wp.pi)*rho*eval_dkdq(rho,2,kernel)*norm
        return zero, lap
    far = rho+d
    span = scalar_t(4)*rho*d
    delta = (rho-d)*far
    mean = rho*rho+d*d
    gradient = zero
    laplacian = zero
    layers = kernel_layers(kernel)
    powers = arc_powers()
    last_q = zero
    for i in range(layers.count):
        knot = layers.radii[i]
        if near < knot:
            q = wp.min(far,knot)
            if q != last_q:
                powers = interval_powers(near,far,span,q,layers.degree)
                last_q = q
            c = radial_coefficients(layers,i)
            for n in range(layers.degree+1):
                gradient += c[n]*(mean*powers[n+1]-powers[n+3])
                if n > 0:
                    laplacian += scalar_t(n)*c[n]*(powers[n+1]+delta*powers[n-1])
    return -scalar_t(2)*norm*gradient/d, scalar_t(2)*norm*laplacian


@wp.kernel(enable_backward=False)
def measure_arc(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    g, lap = disc_arc(chart[i,0],chart[i,1],int(chart[i,2]))
    out[i,0] = g
    out[i,1] = lap
