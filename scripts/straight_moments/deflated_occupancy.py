"""Test an exact endpoint decomposition using Maple-supplied coefficients."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from straight_moments.odd_remainders import normalized_odd_remainder


low_t = wp.types.vector(length=9, dtype=scalar_t)


@wp.func
def primitive(s: scalar_t, a: scalar_t, chord: scalar_t, root_q: scalar_t, delta_power: scalar_t,
              coefficients: wp.array2d(dtype=scalar_t), row: int,
              correction: wp.array(dtype=scalar_t)) -> scalar_t:
    if s == scalar_t(0):
        return scalar_t(0)
    one = scalar_t(1)
    s_abs = wp.abs(s)
    r = wp.sqrt(a*a + s_abs*s_abs)
    if s_abs == chord:
        r = one
    angle = s_abs/(r+a)
    if s_abs == chord:
        angle = root_q
    z = angle/root_q
    u = z*z
    bernstein = low_t()
    for i in range(9):
        bernstein[i] = coefficients[row, i+2]
    for n in range(8, 0, -1):
        for i in range(n):
            bernstein[i] = (one-u)*bernstein[i] + u*bernstein[i+1]

    reciprocal = (r+a)/(scalar_t(2)*a)
    rational = coefficients[row, 22]
    for i in range(21, 10, -1):
        rational = rational*reciprocal + coefficients[row, i]
    rational *= reciprocal
    trig = normalized_odd_remainder(angle, -1, correction)
    hyper = normalized_odd_remainder(angle, 1, correction)
    remainder = rational - coefficients[row, 0]*trig + coefficients[row, 1]*hyper
    v = angle*angle
    v2 = v*v
    v4 = v2*v2
    return scalar_t(2)*wp.sign(s)*angle*(delta_power*bernstein[0] + v4*v4*v*remainder)


@wp.kernel(enable_backward=False)
def deflated_grid(x: wp.array(dtype=scalar_t), y: wp.array(dtype=scalar_t),
                  upper: wp.array(dtype=scalar_t), coefficients: wp.array2d(dtype=scalar_t),
                  correction: wp.array(dtype=scalar_t), flux: wp.array2d(dtype=scalar_t)):
    row, col = wp.tid()
    a = wp.abs(y[row])
    one = scalar_t(1)
    zero = scalar_t(0)
    flux[row, col] = zero
    if a <= zero or a >= one:
        return
    delta = one-a
    chord = wp.sqrt(delta*(one+a))
    s0 = wp.max(-x[col], -chord)
    s1 = wp.min(upper[col], chord)
    if s0 >= s1:
        return
    root_q = chord/(one+a)
    d2 = delta*delta
    d4 = d2*d2
    d9 = d4*d4*delta
    p0 = primitive(s0, a, chord, root_q, d9, coefficients, row, correction)
    p1 = primitive(s1, a, chord, root_q, d9, coefficients, row, correction)
    flux[row,col] = wp.sign(y[row])*(p1-p0)
