"""Support-anchored flux for grazing and moderate exterior overlap."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from .wp_func import functions


def _flux_coefficients(degree,cubic_basis=False):
    # Taylor coefficients of Q(sqrt(1-v))/(1-v) without the normalization.
    powers = tuple(Fraction(p, 2) for p in (0, 2, 3, 4, 5))
    terms = (1, -10, 20, -15, 4)
    if cubic_basis:
        powers = tuple(Fraction(p,2) for p in range(4))
        terms = (1,-3,3,-1)
    return radial_flux_coefficients(degree,powers,terms)


def radial_flux_coefficients(degree,powers,terms):
    coefficients = [Fraction(0)]
    for i in range(degree):
        coefficients.append(coefficients[-1] + Fraction(sum(terms), 2*(i+1)))
        terms = tuple(value*(i-power)/(i+1) for value, power in zip(terms, powers))
    return tuple(coefficients)


@lru_cache(None)
def upper_arc_moments(precision, degree):
    real = functions(precision).real
    pair = wp.vec2 if precision == 'float32' else wp.vec2d
    seed_terms = 8 if precision == 'float32' else 18
    beta = Fraction(2)
    for n in range(1, degree+1):
        beta *= Fraction(2*n, 2*n+1)
    beta_n = float(beta)
    beta_next = float(beta * Fraction(2*degree+2, 2*degree+3))

    @wp.func
    def moments(eta: real):
        # Both positive hypergeometric seeds share their numerator.
        term = real(1)
        following = real(1)
        current_sum = real(1)
        following_sum = real(1)
        for j in range(wp.static(seed_terms)):
            factor = eta*real(wp.static((j+.5)**2/(j+1)))
            term *= factor/real(wp.static(j+degree+1.5))
            following *= factor/real(wp.static(j+degree+2.5))
            current_sum += term
            following_sum += following
        return pair(real(beta_n)*current_sum,real(beta_next)*following_sum)

    return moments


@lru_cache(None)
def tail_function(precision, *, exterior_degree=None, cubic_basis=False, complement=False):
    real = functions(precision).real
    degree = exterior_degree if exterior_degree is not None else 56 if precision == 'float32' else 40
    coefficients = tuple(map(float, _flux_coefficients(degree,cubic_basis)))
    first = 4 if cubic_basis else 5
    normalization = 10.0/pi if cubic_basis else 7.0/pi
    seed = upper_arc_moments(precision, degree)

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    @wp.func
    def flux(radius: real, distance: real, gap: real, depth: real):
        extent = depth*(real(1)+gap)
        scale = real(4)*radius*distance
        anchor = real(2)*radius*gap
        inside = radius > distance
        if not inside:
            anchor = -anchor
        total = real(0)
        if scale >= real(2)*extent:
            eta = extent/scale
            highest = seed(eta)
            current = highest[0]
            upper = highest[1]
            for j in range(wp.static(degree-first+1)):
                n = wp.static(degree-j)
                total = total*extent + real(wp.static(coefficients[n]))*(
                    anchor*current + extent*(current-upper))
                lower = (eta*real(wp.static(n+1))*upper
                         + (real(1)-real(2)*eta)*real(wp.static(n+.5))*current)/(
                             real(wp.static(n))*(real(1)-eta))
                upper = current
                current = lower
            extent2 = extent*extent
            if wp.static(cubic_basis):
                total *= extent2*extent2*wp.sqrt(eta)
            else:
                total *= extent2*extent2*extent*wp.sqrt(eta)
        elif wp.static(exterior_degree is not None) and scale <= extent:
            # Preserve the difference I_n - I_(n+1) on the full arc.
            ratio = scale/extent
            half_ratio = real(.5)*ratio
            difference = half_ratio*real(pi)
            current = real(pi)-difference
            power = extent
            residual = real(0)
            for i in range(wp.static(degree)):
                n = wp.static(i+1)
                difference = fma(real(wp.static(n))*(real(1)-ratio),difference,half_ratio*current)/real(wp.static(n+1))
                if wp.static(n >= first):
                    value = power*real(wp.static(coefficients[n]))*fma(anchor,current,extent*difference)-residual
                    updated = total+value
                    residual = (updated-total)-value
                    total = updated
                current -= difference
                power *= extent
        else:
            ratio = scale/extent
            lower = real(pi)
            end = real(0)
            if ratio > real(1):
                end = wp.sqrt(ratio-real(1))
                lower = real(2)*wp.atan2(real(1), end)
            current = (real(1)-ratio*real(.5))*lower + end
            power = real(1)
            for i in range(wp.static(degree)):
                n = wp.static(i+1)
                upper = (real(wp.static(n+.5))*(real(2)-ratio)*current
                         + real(wp.static(n))*(ratio-real(1))*lower)/real(wp.static(n+1))
                power *= extent
                if wp.static(n >= first):
                    total += power*real(wp.static(coefficients[n]))*(
                        anchor*current + extent*(current-upper))
                lower = current
                current = upper
        if wp.static(complement):
            # The contour is anchored at support. For an interior query its
            # correction is the exterior cap measured from zero.
            return real(wp.static(normalization))*total
        mass = -real(wp.static(normalization))*total
        if inside:
            mass += real(1)
        return mass

    return flux
