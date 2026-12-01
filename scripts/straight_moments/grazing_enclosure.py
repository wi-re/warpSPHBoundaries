"""Grazing diagnostics. The polynomial limit is exact, and finite q is enclosed."""

from math import comb

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t


TERM_COUNT = 8
TAIL_MAJORANT = 16 * comb(TERM_COUNT + 12, 12)
bernstein_t = wp.types.vector(length=19 + 2 * TERM_COUNT, dtype=scalar_t)


def radial_coefficients():
    # [v^k] (1+v)^j / ((1-v)^(8+j) (1-v^2)). Exact integer coefficients.
    return [[sum(comb(j, t) * comb(k - t - 2*l + 7 + j, 7 + j)
                 for t in range(min(j, k) + 1) for l in range((k - t)//2 + 1))
             for j in range(5)] for k in range(TERM_COUNT)]


@wp.func
def multiply_linear(coeff: bernstein_t, degree: int, left: scalar_t, right: scalar_t) -> bernstein_t:
    """Multiply by left*(1-t)+right*t in the Bernstein basis."""
    coeff[degree + 1] = coeff[degree] * right
    for k in range(degree, 0, -1):
        right_weight = scalar_t(k) / scalar_t(degree + 1)
        left_weight = scalar_t(degree + 1 - k) / scalar_t(degree + 1)
        coeff[k] = left_weight * left * coeff[k] + right_weight * right * coeff[k - 1]
    coeff[0] *= left
    return coeff


@wp.func
def integral(coeff: bernstein_t, degree: int) -> scalar_t:
    total = scalar_t(0)
    for k in range(degree + 1):
        total += coeff[k]
    return total / scalar_t(degree + 1)


@wp.func
def pow9(value: scalar_t) -> scalar_t:
    square = value * value
    fourth = square * square
    return fourth * fourth * value


@wp.func
def positive_interval(a: scalar_t, s0: scalar_t, s1: scalar_t, chord: scalar_t, root_q: scalar_t,
                      radial: wp.array2d(dtype=wp.int32)) -> tuple[scalar_t, scalar_t, scalar_t]:
    one = scalar_t(1)
    if s0 >= s1:
        zero = scalar_t(0)
        return zero, zero, zero

    r0 = wp.sqrt(a*a + s0*s0)
    r1 = wp.sqrt(a*a + s1*s1)
    t0 = s0 / (r0 + a)
    t1 = s1 / (r1 + a)
    if s1 == chord:
        r1 = one
        t1 = root_q
    z0 = t0 / root_q
    z1 = t1 / root_q
    width = (one - t0*t1) * (s1 - s0) / (root_q * (r0 + r1))
    alpha = (one - t0*root_q) * (chord - s0) / (root_q * (one + r0))
    beta = (one - t1*root_q) * (chord - s1) / (root_q * (one + r1))
    if s0 == scalar_t(0):
        width = z1
        alpha = one

    # z(v)=z0*(1-v)+z1*v. Factor the largest endpoint of each linear
    # polynomial before evaluating its positive Bernstein coefficients.
    factor = width * pow9(alpha * (one+z1))
    rho = beta / alpha
    sigma = (one + z0) / (one + z1)
    gamma = t0 / t1
    coeff = bernstein_t()
    coeff[0] = one
    for k in range(9):
        coeff = multiply_linear(coeff, 2*k, one, rho)
        coeff = multiply_linear(coeff, 2*k+1, sigma, one)
    degree = int(18)
    moment = integral(coeff, degree)
    limit = factor * moment * (scalar_t(22)/scalar_t(3))

    p0 = scalar_t(7)/scalar_t(156)
    p1 = scalar_t(63)*a/scalar_t(156)
    p2 = scalar_t(237)*a*a/scalar_t(156)
    p3 = scalar_t(453)*a*a*a/scalar_t(156)
    p4 = scalar_t(384)*a*a*a*a/scalar_t(156)
    vmax = t1*t1
    power = one
    lower = scalar_t(0)
    for k in range(wp.static(TERM_COUNT)):
        weight = (scalar_t(radial[k, 0])*p0 + scalar_t(radial[k, 1])*p1
                  + scalar_t(radial[k, 2])*p2 + scalar_t(radial[k, 3])*p3 + scalar_t(radial[k, 4])*p4)
        lower += weight * power * moment
        coeff = multiply_linear(coeff, degree, gamma, one)
        coeff = multiply_linear(coeff, degree+1, gamma, one)
        degree += 2
        moment = integral(coeff, degree)
        power *= vmax

    complement = one - vmax
    denominator = pow9(complement) * (complement*complement) * (complement*complement)
    omitted = scalar_t(wp.static(TAIL_MAJORANT))*(p0+p1+p2+p3+p4)*power*moment / denominator
    return limit, factor*lower, factor*omitted


@wp.kernel(enable_backward=False)
def grazing_enclosure(charts: wp.array2d(dtype=scalar_t), radial: wp.array2d(dtype=wp.int32),
                      out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    one = scalar_t(1)
    a = wp.abs(charts[i, 0])
    delta = one - a
    chord = wp.sqrt(delta*(one+a))
    root_q = chord/(one+a)
    s0 = wp.max(charts[i, 1], -chord)
    s1 = wp.min(charts[i, 2], chord)
    zero = scalar_t(0)
    p0, l0, b0 = positive_interval(a, wp.max(s0, zero), s1, chord, root_q, radial)
    p1, l1, b1 = positive_interval(a, wp.max(-s1, zero), -s0, chord, root_q, radial)
    scale = scalar_t(2)*root_q*pow9(delta)*eval_C_d(2, wp.static(KernelFunctions.Wendland6.value))
    out[i, 0] = scale*(p0+p1)
    out[i, 1] = scale*(l0+l1)
    out[i, 2] = scale*(b0+b1)
