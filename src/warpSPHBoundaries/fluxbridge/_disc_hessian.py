"""Boundary traces for a resolved Wendland C2 disc Hessian."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_gradient import _depth_coefficients
from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def cubic_radial_moment(precision):
    real=functions(precision).real
    fma=circle_functions(precision).fma

    @wp.func
    def moment(m:real,gap2:real,lower:real):
        pair=(m+real(2.))*(m+real(4.))
        denominator=pair*(m+real(1.))*(m+real(3.))
        constant=fma(real(3.)*fma(m,m+real(8.),real(13.)),gap2,real(6.))/denominator
        slope=real(3.)*(m+real(4.)+gap2)/pair
        return fma(-slope,lower,constant)

    return moment


@lru_cache(None)
def boundary_function(precision, *, wide_near=False, kernel_profile=False, trace=True):
    api = functions(precision)
    real, vec = api.real, api.vec
    fp32 = precision == 'float32'
    angular_limit, cutoff = (24, 1e-9) if fp32 else (56, 1e-18)
    if wide_near:
        angular_limit = 65
    near_limit = .75 if wide_near else .5
    degree, seed_terms = (38, 10) if fp32 else (81, 22)
    first_power = 4 if kernel_profile else 3
    coefficients = _kernel_depth_coefficients(degree) if kernel_profile else _depth_coefficients(degree)
    normalization = (-14. if kernel_profile else -280.)/pi
    beta0, beta1 = Fraction(1), Fraction(1, 3)
    for n in range(1, degree+1):
        beta0 *= Fraction(2*n, 2*n+1)
        beta1 *= Fraction(2*n, 2*n+3)
    beta_top = (float(beta0), float(beta1), float(beta1))
    beta_next = (float(beta0*Fraction(2*degree+2, 2*degree+3)),
                 float(beta1*Fraction(2*degree+2, 2*degree+5)),
                 float(beta1*Fraction(2*degree+2, 2*degree+5)))

    @wp.func_native('return ::fmaf(a,b,c);' if fp32 else 'return ::fma(a,b,c);')
    def fma(a: real, b: real, c: real) -> real: ...

    cubic_moment=cubic_radial_moment(precision)

    @wp.func
    def kernel_moment(m: real,a: real,lower: real):
        # Collected W2 moment with W2/(7/pi) evaluated at sqrt(a+(1-a)x²).
        even = (m+real(2.))*(m+real(4.))*(m+real(6.))
        denominator = even*(m+real(1.))*(m+real(3.))*(m+real(5.))
        polynomial = fma(m,fma(m,m+real(15.),real(65.)),real(81.))
        constant = fma(a,fma(-real(60.)*polynomial,a,-real(240.)*(real(2.)*m+real(7.))),
                       real(120.)*(m+real(2.)))/denominator
        slope = (real(60.)*a)*(m+real(6.)+a)/even
        return fma(slope,lower,constant)

    @wp.func
    def profile_moment(m:real,gap2:real,lower:real):
        if wp.static(kernel_profile):
            return kernel_moment(m,gap2,lower)
        return cubic_moment(m,gap2,lower)

    @wp.func
    def near_wall(gap: real, extent: real, eta: real):
        # Use the same logarithmic seed and radial cubic at consecutive
        # degrees for the normal trace and the tangential/gradient term.
        gap2 = gap*gap
        lower = real(0)
        if gap2 > real(0):
            chord = wp.sqrt(extent)
            lower = gap2*api.asinh(chord/gap)/chord
        ratio = gap2/extent
        moment = profile_moment(real(0),gap2,lower)
        inverse, direct = real(1), real(1)
        j0, j2, tangent = real(0), real(0), real(0)
        for j in range(wp.static(angular_limit)):
            m = real(2*(j+1))
            lower = ratio*fma(real(1)-m,lower,real(1))/m
            following = profile_moment(m,gap2,lower)
            if wp.static(trace):
                j0 = fma(inverse,moment,j0)
                j2 = fma(inverse,following,j2)
            tangent = fma(direct,following,tangent)
            moment = following
            factor = eta/real(j+1)
            inverse *= factor*(real(j)+real(.5))
            direct *= factor*(real(j)-real(.5))
            if inverse < real(cutoff):
                break
        return vec(j0,j2,tangent)

    @wp.func
    def grazing(extent: real, eta: real):
        # Three moments with the same depth power. Each pair of seeds
        # shares the hypergeometric numerator, then descends in one loop.
        term, following = vec(real(1)), vec(real(1))
        first_sum, next_sum = vec(real(1)), vec(real(1))
        for j in range(wp.static(seed_terms)):
            offset = real(wp.static(j+degree+1.5))
            factor = eta*real(wp.static((j+.5)/(j+1)))
            numerator = vec(factor*real(wp.static(j+.5)),factor*real(wp.static(j+1.5)),
                            eta*real(wp.static((j-.5)*(j+1.5)/(j+1))))
            denom = vec(offset,offset+real(1),offset+real(1))
            term = wp.cw_div(wp.cw_mul(term,numerator),denom)
            following = wp.cw_div(wp.cw_mul(following,numerator),denom+vec(real(1)))
            first_sum += term
            next_sum += following
        current = wp.cw_mul(vec(real(wp.static(beta_top[0])),real(wp.static(beta_top[1])),
                                real(wp.static(beta_top[2]))),first_sum)
        upper = wp.cw_mul(vec(real(wp.static(beta_next[0])),real(wp.static(beta_next[1])),
                              real(wp.static(beta_next[2]))),next_sum)
        total = vec(real(0))
        align, complement = real(1)-real(2)*eta, real(1)-eta
        for j in range(wp.static(degree-first_power+1)):
            order = real(wp.static(degree-j))
            total = extent*total + real(wp.static(coefficients[degree-j-first_power]))*current
            middle = vec(align*(order+real(.5)),align*order+real(1.5)-real(2)*eta,
                         align*(order+real(1.5)))
            high = vec(order+real(1),order+real(2),order+real(3))
            lower = (wp.cw_mul(middle,current)+eta*wp.cw_mul(high,upper))/(order*complement)
            upper = current
            current = lower
        total = (extent*extent*extent)*total
        if wp.static(kernel_profile):
            total = extent*total
        return total

    @wp.func
    def boundary(radius: real, distance: real, signed_gap: real, depth: real):
        gap = wp.abs(signed_gap)
        extent = depth*(real(1)+gap)
        chord_over_d = extent/distance
        eta = chord_over_d/(real(4)*radius)
        moment = vec(real(0))
        if gap <= real(.6):
            moment = near_wall(gap,extent,wp.min(real(near_limit),eta))
        else:
            moment = grazing(extent,wp.min(real(.5),eta))
        factor = real(wp.static(normalization))*wp.sqrt(chord_over_d*radius)
        trace_value = real(0.)
        if wp.static(trace):
            trace_value = factor*fma(extent/(real(2)*radius),moment[1],-signed_gap*moment[0])
        tangent = factor*chord_over_d*moment[2]
        inward = -factor*extent*moment[2]
        return vec(trace_value,tangent,inward)

    return boundary


def _kernel_depth_coefficients(degree):
    # W2/(7/pi) = -24+40v-15v²+(24-4v)(1-v)^(3/2).
    base = Fraction(1.)
    coefficients = []
    for n in range(1,degree+1):
        previous = base
        base *= Fraction(2*n-5,2*n)
        if n >= 4:
            coefficients.append(float(24*base-4*previous))
    return tuple(coefficients)
