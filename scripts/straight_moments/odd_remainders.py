"""Ordinary-precision diagnostic for the ninth odd elementary remainders."""

from fractions import Fraction
from math import comb

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


ORDER = 9
HALVINGS = 8


def rational_correction():
    """Exact coefficients of the factored correction, converted once to scalars."""
    m = ORDER
    polynomial = [Fraction(0) for _ in range(3*m-1)]
    for k in range(m):
        for j in range(2*m):
            polynomial[k+j] += Fraction(2*comb(2*m-1,j), 2*k+1)
        for j in range(2*m-1-2*k):
            polynomial[k+j] -= Fraction(2**(2*k+1)*comb(2*m-2-2*k,j), 2*k+1)
    if any(polynomial[:m]):
        raise ArithmeticError("Half-angle correction lacks its required zero")
    return [float(c / 2**(2*m+1)) for c in polynomial[m:]]


@wp.func
def normalized_odd_remainder(x: scalar_t, polarity: int, coefficients: wp.array(dtype=scalar_t)) -> scalar_t:
    """Compute integral_0^1 u^18/(1-polarity*x^2*u^2) du for 0 <= x < 1."""
    one = scalar_t(1)
    magnitude = x
    complement = one - x
    weight = one
    total = scalar_t(0)
    for _ in range(wp.static(HALVINGS)):
        radicand = one + magnitude*magnitude
        if polarity > 0:
            radicand = complement*(scalar_t(2)-complement)
        root = wp.sqrt(radicand)
        denominator = one + root
        half = magnitude / denominator
        # Retain the exact half-angle complement near x=1.
        complement = (complement+root) / denominator
        squared = scalar_t(polarity)*half*half
        polynomial = coefficients[coefficients.shape[0]-1]
        for i in range(coefficients.shape[0]-2, -1, -1):
            polynomial = polynomial*squared + coefficients[i]
        ratio = (one+squared)*scalar_t(0.5)
        total += weight * polynomial * ((one+squared)*(one+squared))
        ratio2 = ratio*ratio
        ratio4 = ratio2*ratio2
        ratio8 = ratio4*ratio4
        weight *= scalar_t(2)*ratio8*ratio8*ratio2*ratio
        magnitude = half
    return total + weight/scalar_t(19)


@wp.kernel(enable_backward=False)
def remainder_probe(points: wp.array(dtype=scalar_t), coefficients: wp.array(dtype=scalar_t),
                    values: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    values[i, 0] = normalized_odd_remainder(points[i], -1, coefficients)
    values[i, 1] = normalized_odd_remainder(points[i], 1, coefficients)
