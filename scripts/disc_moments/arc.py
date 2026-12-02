"""Conditioning experiment for exact disc gradient and Laplacian arc moments at h=1."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_dkdq
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.power_coefficients import carlson_coefficients, radial_powers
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
    ratio = near/q
    complement = ((q-near)/q)*(one+ratio)
    return moments_at_endpoint(near,q,sine,cosine,complement,degree)


@wp.func
def moments_at_endpoint(near: scalar_t, q: scalar_t, sine: scalar_t, cosine: scalar_t,
                        complement: scalar_t, degree: int):
    """Radial and normalized angular moments at a specified half-angle endpoint."""
    one = scalar_t(1)
    m = arc_powers()
    angular = arc_powers()
    sine_squared = sine*sine
    ratio = near/q
    z = ratio*ratio
    even_degree = (degree+2)//2
    odd_degree = (degree+3)//2
    even = carlson_coefficients(cosine*cosine, one, one, 1, even_degree)
    even_angular = even
    for j in range(even_degree-1):
        even_angular[j] = even[j+1]-sine_squared*even[j+2]
    even_angular = radial_powers(even_angular, z, complement, even_degree-2)
    even = radial_powers(even, z, complement, even_degree)
    factor = sine
    for k in range(even_degree+1):
        m[2*k+1] = factor*even[k]
        if k <= even_degree-2:
            angular[2*k+1] = factor*even_angular[k]
        factor *= q*q

    if near == scalar_t(0):
        # r=b sin(u). v=(1-cos(u))/(1-cos(u_q)) leaves a positive polynomial.
        height_ratio = (sine/(one+cosine))*(sine/(one+cosine))
        factor = q*sine/(one+cosine)
        for k in range(odd_degree):
            term = one/scalar_t(k+1)
            value = term
            for j in range(1,k+1):
                term *= height_ratio*scalar_t(k-j+1)/scalar_t(k+j+1)
                value += term
            m[2*k+2] = factor*value
            factor *= q*q
        q2 = q*q
        for k in range(odd_degree-1):
            angular[2*k] = (m[2*k+2] - sine_squared*(m[2*k+4]/q2))/q2
    else:
        odd = carlson_coefficients(z*cosine*cosine, one, z, 0, odd_degree)
        binomial = one
        for k in range(1,odd_degree+1):
            binomial *= scalar_t(2*k-1)/scalar_t(2*k)
            odd[k] /= binomial
        odd_angular = odd
        for j in range(odd_degree-1):
            odd_angular[j] = odd[j+1]-sine_squared*odd[j+2]
        odd_angular = radial_powers(odd_angular, z, complement, odd_degree-2)
        odd = radial_powers(odd, z, complement, odd_degree)
        factor = sine/q
        for k in range(odd_degree+1):
            m[2*k] = factor*odd[k]
            if k <= odd_degree-2:
                angular[2*k] = factor*odd_angular[k]
            factor *= q*q
    return m, angular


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
    gradient = zero
    laplacian = zero
    layers = kernel_layers(kernel)
    powers = arc_powers()
    angles = arc_powers()
    last_q = zero
    for i in range(layers.count):
        knot = layers.radii[i]
        if near < knot:
            q = wp.min(far,knot)
            if q != last_q:
                powers, angles = interval_powers(near,far,span,q,layers.degree)
                last_q = q
            c = radial_coefficients(layers,i)
            chord_squared = span
            if q < far:
                chord_squared = (q-near)*(q+near)
            for n in range(1,layers.degree+1):
                derivative = scalar_t(n)*c[n]
                gradient += derivative*chord_squared*angles[n-1]
                laplacian += derivative*(powers[n+1]+delta*powers[n-1])
    return scalar_t(4)*rho*norm*gradient, scalar_t(2)*norm*laplacian


@wp.kernel(enable_backward=False)
def measure_arc(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    g, lap = disc_arc(chart[i,0],chart[i,1],int(chart[i,2]))
    out[i,0] = g
    out[i,1] = lap
