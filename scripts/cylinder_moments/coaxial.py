"""Exact, ungated polynomial volume moments on a capped cylinder's axis.

Lengths and coordinates are in query support units. The requested spatial
monomial has total degree at most four, including component factors. The
caller supplies the physical power of h and rotates from the cylinder frame.
"""
import warp as wp

from warpSPHCore.kernels.eval_kernel import eval_C_d, eval_k
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.laplacian import laplacian_flux
from warpSPHBoundaries.fluxbridge.edges.line_moments import integrate_layer
from warpSPHBoundaries.fluxbridge.edges.spatial_moments import LineInterval, clipped_line, line_monomial
from warpSPHBoundaries.fluxbridge.math.elementary import log1p
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t

_HESSIAN_ANGULAR = wp.constant(-1)
VALUE = wp.constant(0)
K1 = wp.constant(1)
WRR = wp.constant(2)
PROJECTED = wp.constant(3)  # W_r/r³, with the two spatial factors in the index
ANGULAR = wp.constant(4)  # W_rr/r², with the two spatial factors in the index
LAPLACIAN = wp.constant(5)
VOLUME = wp.constant(6)
CONE = wp.constant(7)
CONE_GRADIENT = wp.constant(8)  # 3/(πr), with the gradient factor in the index
# Degree 11 W plus four spatial powers, r dr, and one primitive.
coefficients_t = wp.types.vector(length=18, dtype=scalar_t)
_poles_t = wp.types.vector(length=4, dtype=scalar_t)


@wp.struct
class Tail:
    poly: coefficients_t
    degree: int
    log: scalar_t
    inverse: scalar_t


@wp.func
def _times_radial(poly: coefficients_t, degree: int, knot: scalar_t):
    for j in range(degree + 1, 0, -1):
        poly[j] = knot * poly[j] - poly[j-1]
    poly[0] *= knot
    return poly


@wp.func
def _kernel_polynomial(coeff: moments_t, degree: int, family: int):
    derivative = int(0)
    shift = int(0)
    sign = scalar_t(1)
    if family == K1:
        derivative = 1
        shift = -1
    elif family == WRR:
        derivative = 2
    elif family == PROJECTED:
        derivative = 1
        shift = -3
        sign = scalar_t(-1)
    elif family == ANGULAR:
        derivative = 2
        shift = -2
    elif family == CONE_GRADIENT:
        shift = -1
    poly = coefficients_t()
    n = degree - derivative
    for j in range(n+1):
        coefficient = coeff[j+derivative] * sign
        if derivative >= 1:
            coefficient *= scalar_t(j+derivative)
        if derivative == 2:
            coefficient *= scalar_t(j+1)
        poly[j] = coefficient
    return poly,n,shift


@wp.func
def _shift_radial(poly: coefficients_t, n: int, knot: scalar_t, power: int):
    """Multiply a deficit polynomial by r**power, retaining the inverse poles."""
    poles = _poles_t()
    for order in range(-power,0,-1):
        if n >= 0:
            remainder = poly[n]
            for j in range(n-1, -1, -1):
                coefficient = poly[j]
                poly[j] = -remainder
                remainder = coefficient + knot * remainder
            poly[n] = scalar_t(0)
            n -= 1
            poles[order] = remainder
    for _ in range(power):
        poly = _times_radial(poly, n, knot)
        n += 1
    return poly,n,poles


@wp.func
def _tail(coeff: moments_t, degree: int, knot: scalar_t, transverse: int, family: int):
    """Primitive from r to the knot after the radial Jacobian."""
    poly,n,shift = _kernel_polynomial(coeff,degree,family)
    poly,n,poles = _shift_radial(poly,n,knot,2*transverse+1+shift)
    result = Tail()
    result.degree = n+1
    for j in range(n+1):
        result.poly[j+1] = poly[j] / scalar_t(j+1)
    result.log = poles[1]
    result.inverse = poles[2]
    return result


@wp.func
def _add_tail(a: Tail, b: Tail, factor: scalar_t):
    degree = wp.max(a.degree, b.degree)
    for i in range(degree+1):
        a.poly[i] += factor * b.poly[i]
    a.degree = degree
    a.log += factor * b.log
    a.inverse += factor * b.inverse
    return a


@wp.func
def _power_integral(lo: scalar_t, hi: scalar_t, power: int):
    # (hi^n-lo^n)/(hi-lo) without losing a short interval.
    total = scalar_t(1)
    product = scalar_t(1)
    for _ in range(power):
        product *= lo
        total = hi * total + product
    return (hi-lo) * total / scalar_t(power+1)


@wp.func
def _trace(tail: Tail, distance: scalar_t, lower: scalar_t, upper: scalar_t,
           knot: scalar_t, exponent: int):
    zero = scalar_t(0)
    if distance >= knot or upper <= lower:
        return zero
    chord2 = (knot-distance)*(knot+distance)
    chord = wp.sqrt(chord2)
    a, b = lower, wp.min(chord, upper)
    if b <= a:
        return zero
    distance2 = distance*distance
    line = LineInterval()
    if distance > zero and (exponent > 0 or tail.log != zero or tail.inverse != zero):
        line = clipped_line(distance,a,b,knot)
    if exponent == 0:
        total = integrate_layer(distance2,a,b,knot,tail.degree,tail.poly)
    else:
        # Integrate z^m u^n directly by parts, with u=knot-r. This
        # carries two moments, independent of m, and never expands z^m
        # into radial powers that would nearly cancel on a short chord.
        u_a, u_b = knot-a, knot-b
        if distance > zero:
            u_a = (chord-a)*(chord+a)/(knot+line.r0)
            u_b = (chord-b)*(chord+b)/(knot+line.r1)
        order = scalar_t(exponent+1)
        endpoint_a = wp.pow(a,order)
        endpoint_b = wp.pow(b,order)
        previous = _power_integral(a,b,exponent)
        deficit = knot*previous
        if distance > zero:
            deficit -= distance2*line_monomial(line,exponent,-1)
        total = tail.poly[0]*previous
        for n in range(1,tail.degree+1):
            endpoint_a *= u_a
            endpoint_b *= u_b
            step = scalar_t(n)
            current = (endpoint_b-endpoint_a+step*deficit)/(order+step)
            if distance == zero:
                deficit = knot*current
            else:
                deficit = knot*(current+deficit)-chord2*previous
            total += tail.poly[n]*current
            previous = current
    if tail.log == zero and tail.inverse == zero:
        return total

    # Residual pieces occur only for projected components with both
    # coordinate powers in the monomial. The axis endpoint is integrable.
    p = scalar_t(exponent+1)
    inverse_integral = zero
    log_boundary = zero
    if distance == zero:
        inverse_integral = _power_integral(a,b,exponent-1)
        log_boundary = wp.pow(b,p)*wp.log(knot/b)
        if a > zero:
            log_boundary -= wp.pow(a,p)*wp.log(knot/a)
        log_integral = (log_boundary+_power_integral(a,b,exponent))/p
    else:
        if tail.inverse != zero:
            inverse_integral = line_monomial(line,exponent,-1)
        log_boundary = (wp.pow(b,p)*log1p((knot-line.r1)/line.r1)
                       -wp.pow(a,p)*log1p((knot-line.r0)/line.r0))
        log_integral = (log_boundary+line_monomial(line,exponent+2,-2))/p
    return (total + tail.log*log_integral
            + tail.inverse*(inverse_integral-_power_integral(a,b,exponent)/knot))


@wp.func
def _interval(tail: Tail, radius: scalar_t, lower: scalar_t, upper: scalar_t,
              knot: scalar_t, exponent: int):
    zero = scalar_t(0)
    total = zero
    if upper > zero:
        lo = wp.max(lower,zero)
        total += _trace(tail,zero,lo,upper,knot,exponent)
        total -= _trace(tail,radius,lo,upper,knot,exponent)
    if lower < zero:
        lo = wp.max(-upper,zero)
        reflected = (_trace(tail,zero,lo,-lower,knot,exponent)
                     -_trace(tail,radius,lo,-lower,knot,exponent))
        if exponent % 2 == 0:
            total += reflected
        else:
            total -= reflected
    return total


@wp.func
def _profile_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                    knot: scalar_t, coeff: moments_t, degree: int,
                    transverse: int, axial: int, family: int):
    total = scalar_t(0)
    factor = scalar_t(1-2*(transverse % 2))
    for j in range(transverse+1):
        if family == LAPLACIAN:
            tail = _add_tail(_tail(coeff,degree,knot,j,WRR),
                             _tail(coeff,degree,knot,j,K1),scalar_t(-2))
        elif family == _HESSIAN_ANGULAR:
            tail = _add_tail(_tail(coeff,degree,knot,j,ANGULAR),
                             _tail(coeff,degree,knot,j,PROJECTED),scalar_t(-1))
        else:
            tail = _tail(coeff,degree,knot,j,family)
        total += factor * _interval(tail,radius,lower,upper,knot,axial+2*(transverse-j))
        factor *= -scalar_t(transverse-j)/scalar_t(j+1)
    return total


@wp.func
def coaxial_radial_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int,
                          transverse_degree: int, axial_degree: int, family: int):
    """Integrate normalized radial and axial powers per unit azimuthal angle."""
    if transverse_degree % 2 != 0:
        return scalar_t(wp.nan)
    if radius <= scalar_t(0) or upper <= lower:
        return scalar_t(0)
    transverse = transverse_degree//2
    if family >= VOLUME:
        coeff = moments_t()
        coeff[0] = scalar_t(1)
        degree = int(0)
        if family == CONE:
            coeff[0] = scalar_t(0)
            coeff[1] = scalar_t(1)
            degree = 1
        total = _profile_moment(radius,lower,upper,scalar_t(1),coeff,degree,transverse,axial_degree,family)
        if family != VOLUME:
            total *= scalar_t(3)/scalar_t(wp.pi)
        return total

    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        total += _profile_moment(radius,lower,upper,layers.radii[layer],layers.coefficients[layer],
                                 layers.degree,transverse,axial_degree,family)
    return eval_C_d(3,kernel)*total


@wp.func
def coaxial_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int,
                   i: int, j: int, k: int, family: int):
    """One normalized unit-support component with index (i,j,k)."""
    if i % 2 != 0 or j % 2 != 0:
        return scalar_t(0)
    weight = scalar_t(2) * scalar_t(wp.pi)
    for n in range(i//2):
        weight *= scalar_t(2*n+1)/scalar_t(2*n+2)
    for n in range(j//2):
        weight *= scalar_t(2*n+1)/scalar_t(i+2*n+2)
    return weight*coaxial_radial_moment(radius,lower,upper,kernel,i+j,k,family)


@wp.func
def _cap_hessian_flux(radius: scalar_t, z: scalar_t, kernel: int):
    if wp.abs(z) >= scalar_t(1):
        return scalar_t(0)
    r = wp.min(scalar_t(1), wp.sqrt(radius*radius+z*z))
    return z*(eval_k(r,3,kernel)-eval_k(wp.abs(z),3,kernel))


@wp.func
def coaxial_diagonal_hessian(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                             kernel: int, axis: int):
    """Integrate the Hessian's boundary flux for a constant spatial test."""
    if radius <= scalar_t(0) or upper <= lower:
        return scalar_t(0)
    normalization = scalar_t(wp.pi)*eval_C_d(3,kernel)
    if axis == 2:
        return scalar_t(2)*normalization*(_cap_hessian_flux(radius,upper,kernel)
                                           -_cap_hessian_flux(radius,lower,kernel))
    return normalization*radius*laplacian_flux(radius,lower,upper,kernel)


@wp.func
def coaxial_constant_laplacian(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int):
    """Sum the diagonal Hessian flux over the side and the two caps."""
    if radius <= scalar_t(0) or upper <= lower:
        return scalar_t(0)
    cap = _cap_hessian_flux(radius,upper,kernel)-_cap_hessian_flux(radius,lower,kernel)
    side = radius*laplacian_flux(radius,lower,upper,kernel)
    return scalar_t(2)*scalar_t(wp.pi)*eval_C_d(3,kernel)*(side+cap)


@wp.func
def coaxial_hessian_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                           kernel: int, a: int, b: int, i: int, j: int, k: int):
    """Hessian component (a,b) with a unit-support spatial test x^i y^j z^k.

    The test degree is at most two. The angular scalar includes both
    Cartesian factors of the selected Hessian component.
    """
    if i+j+k == 0:
        if a != b:
            return scalar_t(0)
        return coaxial_diagonal_hessian(radius,lower,upper,kernel,a)
    x = i+int(a == 0)+int(b == 0)
    y = j+int(a == 1)+int(b == 1)
    z = k+int(a == 2)+int(b == 2)
    angular = coaxial_moment(radius,lower,upper,kernel,x,y,z,_HESSIAN_ANGULAR)
    if a == b:
        angular -= coaxial_moment(radius,lower,upper,kernel,i,j,k,K1)
    return angular
