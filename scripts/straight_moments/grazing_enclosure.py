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
def scale_ninth(value: scalar_t, base: scalar_t) -> scalar_t:
    cube = base * base * base
    return (value * cube) * (cube * cube)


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
    endpoint = alpha * (one+z1)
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
    limit = scale_ninth(width*moment*(scalar_t(22)/scalar_t(3)), endpoint)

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
    square = complement*complement
    tail = width*scalar_t(wp.static(TAIL_MAJORANT))*(p0+p1+p2+p3+p4)*power*moment / (square*square)
    # Combine the endpoint power with the denominator before raising it
    # to the ninth power. Each can be tiny near a clipped endpoint.
    return limit, scale_ninth(width*lower, endpoint), scale_ninth(tail, endpoint/complement)


@wp.func
def enclosure_on_line(height: scalar_t, lower: scalar_t, upper: scalar_t,
                      radial: wp.array2d(dtype=wp.int32)) -> tuple[scalar_t, scalar_t, scalar_t]:
    one = scalar_t(1)
    zero = scalar_t(0)
    a = wp.abs(height)
    if a == zero or a >= one:
        return zero, zero, zero
    delta = one - a
    chord = wp.sqrt(delta*(one+a))
    root_q = chord/(one+a)
    s0 = wp.max(lower, -chord)
    s1 = wp.min(upper, chord)
    p0, l0, b0 = positive_interval(a, wp.max(s0, zero), s1, chord, root_q, radial)
    p1, l1, b1 = positive_interval(a, wp.max(-s1, zero), -s0, chord, root_q, radial)
    scale = scale_ninth(scalar_t(2)*root_q*eval_C_d(2, wp.static(KernelFunctions.Wendland6.value)), delta)
    return scale*(p0+p1), scale*(l0+l1), scale*(b0+b1)


@wp.kernel(enable_backward=False)
def grazing_enclosure(charts: wp.array2d(dtype=scalar_t), radial: wp.array2d(dtype=wp.int32),
                      out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    limit, lower, tail = enclosure_on_line(charts[i, 0], charts[i, 1], charts[i, 2], radial)
    out[i, 0] = limit
    out[i, 1] = lower
    out[i, 2] = tail


@wp.kernel(enable_backward=False)
def enclosure_grid(x: wp.array(dtype=scalar_t), y: wp.array(dtype=scalar_t),
                   upper: wp.array(dtype=scalar_t), radial: wp.array2d(dtype=wp.int32),
                   flux: wp.array2d(dtype=scalar_t), bound: wp.array2d(dtype=scalar_t)):
    row, column = wp.tid()
    limit, lower, tail = enclosure_on_line(y[row], -x[column], upper[column], radial)
    flux[row, column] = wp.sign(y[row])*lower
    bound[row, column] = tail
