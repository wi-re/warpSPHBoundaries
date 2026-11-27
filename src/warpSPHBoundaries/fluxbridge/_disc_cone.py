"""Centre-directed gradient of the normalized linear cone over a disc."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_scalar import elliptic_seeds
from .wp_func import functions


@lru_cache(None)
def magnitude_function(precision):
    real = functions(precision).real
    fma = circle_functions(precision).fma
    seeds = elliptic_seeds(precision,separate=True)
    fp32 = precision == 'float32'
    terms, cutoff = (40,1e-9) if fp32 else (72,1e-18)
    degree,seed_terms = (40,8) if fp32 else (88,19)
    beta,binomial = Fraction(1,3),Fraction(1)
    coefficients = [1.]
    for n in range(1,degree+1):
        beta *= Fraction(2*n,2*n+3)
        binomial *= Fraction(2*n-1,2*n)
        coefficients.append(float(binomial))
    coefficients = tuple(coefficients)
    beta_top = float(beta)
    beta_next = float(beta*Fraction(2*degree+2,2*degree+5))

    @wp.func
    def grazing(extent:real,eta:real):
        # Positive radial expansion in extent*(1-x*x). Seed the two top
        # angular moments and use the same backward schedule as pressure.
        term,following = real(1.),real(1.)
        upper_sum,following_sum = real(1.),real(1.)
        for j in range(wp.static(seed_terms)):
            factor = eta*real(wp.static((j-.5)*(j+1.5)/(j+1)))
            term *= factor/real(wp.static(j+degree+2.5))
            following *= factor/real(wp.static(j+degree+3.5))
            upper_sum += term
            following_sum += following
        current,upper = real(beta_top)*upper_sum,real(beta_next)*following_sum
        total = real(0.)
        align,complement = real(1.)-real(2.)*eta,real(1.)-eta
        for j in range(wp.static(degree)):
            n = wp.static(degree-j)
            total = fma(total,extent,real(wp.static(coefficients[n]))*current)
            lower = fma(eta*real(wp.static(n+3)),upper,align*real(wp.static(n+1.5))*current)/(real(wp.static(n))*complement)
            upper,current = current,lower
        return fma(total,extent,current)

    @wp.func
    def low_variation(mean:real,variation:real,sine:real,cosine:real,phi:real):
        # Expand only the angular variation, keeping the exact arc endpoints.
        sine_cube = sine*sine*sine
        previous,current = real(.5)*fma(-sine,cosine,phi),sine_cube/real(3.)
        weight = real(.5)*variation
        integral = fma(weight,current,previous)
        power = cosine
        for n in range(2,wp.static(terms+1)):
            order = real(n)
            moment = fma(order-real(1.),previous,sine_cube*power)/(order+real(2.))
            weight *= variation*(order-real(.5))/order
            integral = fma(weight,moment,integral)
            previous,current = current,moment
            power *= cosine
            if weight < real(cutoff):
                break
        return integral/mean

    @wp.func
    def magnitude(radius:real,distance:real,gap:real,depth:real):
        extent = depth*(real(1.)+gap)
        scale = real(4.)*radius*distance
        if gap > real(.6) and extent <= real(.5)*scale:
            return real(wp.static(6./pi))*extent*wp.sqrt((extent/distance)*radius)*grazing(extent,extent/scale)
        endpoint,phi = radius+distance,real(wp.static(pi))
        half_sine,half_cosine = real(1.),real(0.)
        sine,cosine = real(0.),real(-1.)
        tail = (wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        if tail > real(0.):
            half_sine = wp.sqrt(extent/scale)
            half_cosine = wp.sqrt((tail/scale)*(endpoint+real(1.)))
            endpoint = real(1.)
            phi = real(2.)*wp.atan2(half_sine,half_cosine)
            sine = real(2.)*half_sine*half_cosine
            cosine = half_cosine*half_cosine-half_sine*half_sine
        mean2 = fma(radius,radius,distance*distance)
        variation = (real(.5)*scale)/mean2
        prefactor = real(wp.static(6./pi))*distance*radius*radius
        if variation <= real(.5):
            return prefactor*low_variation(wp.sqrt(mean2),variation,sine,cosine,phi)

        # Reduce sin^2(u)/t to the two Carlson seeds and a boundary term.
        # The radius t is scaled so the largest value on the arc is one.
        relative = gap/endpoint
        gap2 = relative*relative
        scaled = (scale/endpoint)/endpoint
        b = real(.5)*scaled
        a = gap2+b
        radial = real(0.)
        if gap2 > real(0.):
            pair = seeds(half_sine,half_cosine,gap2,scaled)
            radial = real(2.)*half_sine*fma(-gap2*b,pair[0],(a*scaled*half_sine*half_sine/real(3.))*pair[1])
        else:
            radial = a*(real(2.)*wp.sqrt(scaled)*half_sine*half_sine/(real(1.)+half_cosine))
        return (prefactor/endpoint)*(real(2.)*fma(b,sine,radial)/(real(3.)*b*b))

    return magnitude
