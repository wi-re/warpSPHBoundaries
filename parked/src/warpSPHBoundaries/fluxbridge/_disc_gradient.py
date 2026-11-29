"""Centre-directed radial magnitude of the Wendland C2 disc overlap gradient."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from .wp_func import functions


def _depth_coefficients(degree):
    # (1-sqrt(1-v))**3 = 4-3*v-(4-v)*sqrt(1-v).
    coefficient = Fraction(1)
    values = []
    for order in range(1, degree+1):
        previous = coefficient
        coefficient *= Fraction(2*order-3, 2*order)
        if order >= 3:
            values.append(float(previous-4*coefficient))
    return tuple(values)


@lru_cache(None)
def magnitude_function(precision, wide_near=False):
    """Positive unit-support gradient magnitude for a noncentric R/h >= 1 lens."""
    api = functions(precision)
    real = api.real
    fp32 = precision == 'float32'
    angular_limit, cutoff = (22, 1e-9) if fp32 else (52, 1e-18)
    if wide_near:
        angular_limit = 58 if fp32 else 134
    limit = .75 if wide_near else .5
    degree, seed_terms = (38, 8) if fp32 else (81, 19)
    coefficients = _depth_coefficients(degree)
    beta = Fraction(1, 3)
    for n in range(1, degree+1):
        beta *= Fraction(2*n, 2*n+3)
    beta_top = float(beta)
    beta_next = float(beta*Fraction(2*degree+2, 2*degree+5))

    @wp.func_native('return ::fmaf(a,b,c);' if fp32 else 'return ::fma(a,b,c);')
    def fma(a: real, b: real, c: real) -> real: ...

    @wp.func
    def local_wall(gap: real, depth2: real, eta: real):
        # Expand only the angular Jacobian sqrt(1-eta*x*x). Collect the
        # cubic radial polynomial before rounding its moment contributions.
        gap2 = gap*gap
        lower = real(0)
        if gap2 > real(0):
            chord = wp.sqrt(depth2)
            lower = gap2*api.asinh(chord/gap)/chord
        multiplier, total = real(1), real(0)
        ratio = gap2/depth2
        for j in range(wp.static(angular_limit)):
            m = real(2*(j+1))
            lower = ratio*fma(-(m-real(1)),lower,real(1))/m
            pair = (m+real(2))*(m+real(4))
            denominator = pair*(m+real(1))*(m+real(3))
            constant = fma(real(3)*fma(m,m+real(8),real(13)),gap2,real(6))/denominator
            slope = real(3)*(m+real(4)+gap2)/pair
            total = fma(multiplier,fma(-slope,lower,constant),total)
            multiplier *= eta*(real(j)-real(.5))/real(j+1)
            if wp.abs(multiplier) < real(cutoff):
                break
        return total

    @wp.func
    def grazing(depth2: real, eta: real):
        # Seed only the two top angular moments. The backward recurrence
        # uses nonnegative multipliers for every supported clipped arc.
        term, following = real(1), real(1)
        upper_sum, following_sum = real(1), real(1)
        for j in range(wp.static(seed_terms)):
            factor = eta*real(wp.static((j-.5)*(j+1.5)/(j+1)))
            term *= factor/real(wp.static(j+degree+2.5))
            following *= factor/real(wp.static(j+degree+3.5))
            upper_sum += term
            following_sum += following
        current = real(beta_top)*upper_sum
        upper = real(beta_next)*following_sum
        total = real(0)
        align = real(1)-real(2)*eta
        complement = real(1)-eta
        for j in range(wp.static(degree-2)):
            n = wp.static(degree-j)
            total = fma(total,depth2,real(wp.static(coefficients[n-3]))*current)
            low = fma(eta*real(wp.static(n+3)),upper,
                      align*real(wp.static(n+1.5))*current)/(real(wp.static(n))*complement)
            upper = current
            current = low
        return (depth2*depth2*depth2)*total

    @wp.func
    def magnitude(radius: real, distance: real, gap: real, depth: real):
        extent = depth*(real(1)+gap)
        eta = (extent/distance)/(real(4)*radius)
        value = real(0)
        if gap <= real(.6):
            value = local_wall(gap,extent,wp.min(real(limit),eta))
        else:
            value = grazing(extent,wp.min(real(.5),eta))
        return real(wp.static(280.0/pi))*(extent*wp.sqrt((extent/distance)*radius))*value

    return magnitude
