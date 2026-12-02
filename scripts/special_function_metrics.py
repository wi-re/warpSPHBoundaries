"""Error units for independently evaluated standalone reference values."""

from fractions import Fraction
from math import inf


def binary_format(precision):
    return {"float32": (23, -126), "float64": (52, -1022)}[precision]


def ulp_width(magnitude, mantissa_bits, normal_exp):
    """Return the exact binary spacing in the reference binade."""
    exponent = normal_exp
    if magnitude >= Fraction(2)**normal_exp:
        exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
        if magnitude < Fraction(2)**exponent:
            exponent -= 1
    return Fraction(2)**(exponent-mantissa_bits)


def error_ratio(numerator, denominator):
    try:
        return float(numerator / denominator)
    except OverflowError:
        return inf
