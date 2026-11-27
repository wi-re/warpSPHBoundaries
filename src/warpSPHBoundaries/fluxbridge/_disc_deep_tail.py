"""Exterior C2 flux with an exact pole and a bounded residual series."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_tail import _flux_coefficients, upper_arc_moments


@lru_cache(None)
def pole_function():
    real = wp.float32
    degree = 192
    coefficients = _flux_coefficients(degree)
    pole_coefficient = Fraction(1, 14)
    residuals = tuple(float(pole_coefficient-a) for a in coefficients)
    seed = upper_arc_moments('float32', degree)

    @wp.func_native('return ::fmaf(a,b,c);')
    def fma(a: real, b: real, c: real) -> real: ...

    @wp.func
    def mass(radius: real, distance: real, gap: real, depth: real):
        extent = depth*(real(1)+gap)
        scale = real(4)*radius*distance
        anchor = -real(2)*radius*gap
        total = real(0)
        if scale >= real(2)*extent:
            eta = extent/scale
            highest = seed(eta)
            current = highest[0]
            upper = highest[1]
            for j in range(wp.static(degree)):
                n = wp.static(degree-j)
                flux = fma(anchor,current,extent*(current-upper))
                total = fma(total,extent,real(wp.static(residuals[n]))*flux)
                lower = fma(eta*real(wp.static(n+1)),upper,
                            (real(1)-real(2)*eta)*real(wp.static(n+.5))*current)/(
                                real(wp.static(n))*(real(1)-eta))
                upper = current
                current = lower
            flux = fma(anchor,current,extent*(current-upper))
            total = fma(total,extent,real(wp.static(residuals[0]))*flux)*wp.sqrt(eta)
        else:
            ratio = scale/extent
            half_ratio = real(.5)*ratio
            angle = real(pi)
            end = real(0)
            if ratio > real(1):
                end = wp.sqrt(ratio-real(1))
                angle = real(2)*wp.atan2(real(1),end)
            difference = fma(half_ratio,angle,-end)
            current = angle-difference
            total = real(wp.static(residuals[0]))*fma(anchor,angle,extent*difference)
            power = extent
            error = real(0)
            for j in range(wp.static(degree)):
                n = wp.static(j+1)
                difference = fma(real(wp.static(n))*(real(1)-ratio),difference,half_ratio*current)/real(wp.static(n+1))
                flux = fma(anchor,current,extent*difference)
                value = fma(power*real(wp.static(residuals[n])),flux,-error)
                updated = total+value
                error = (updated-total)-value
                total = updated
                current -= difference
                power *= extent
        # The pole vanishes on the full exterior arc. On a clipped arc this
        # angle difference is formed from the two chord lengths directly.
        pole = real(0)
        far_gap = (distance-real(1))+radius
        if far_gap > real(0):
            endpoint = distance+radius
            far_squared = far_gap*(endpoint+real(1))
            cross = real(2)*radius*wp.sqrt(extent*far_squared)
            dot = fma(gap,far_squared,endpoint*extent)
            pole = real(2)*wp.atan2(cross,dot)
        return real(wp.static(7/pi))*fma(real(wp.static(residuals[0])),pole,total)

    return mass
