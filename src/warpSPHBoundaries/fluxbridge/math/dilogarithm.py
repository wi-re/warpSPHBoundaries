"""Imaginary part of the principal dilogarithm on the closed unit disk."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


# B_(2n)/(2n+1)! for n=1,...,10 with B_1=-1/2.
_BERNOULLI = (
    2.777777777777777778e-2,
    -2.777777777777777778e-4,
    4.724111866969009841e-6,
    -9.185773074661963550e-8,
    1.897886998897099908e-9,
    -4.064761645144225527e-11,
    8.921691020456452556e-13,
    -1.993929586072107568e-14,
    4.518980029619918192e-16,
    -1.035651761218124701e-17,
)
_TERMS = 5 if scalar_t == wp.float32 else 10
_SMALL_IMAG = 2.0 ** (-100 if scalar_t == wp.float32 else -1000)


@wp.func
def _imaginary_factor(real_w: scalar_t, imag_w_squared: scalar_t) -> scalar_t:
    """Imag(Li2(1-exp(-w))) / Im(w), including its real-axis limit."""
    uu = real_w * real_w
    vv = imag_w_squared
    real_square = uu - vv
    imag_square_factor = scalar_t(2) * real_w
    imag_square_product = imag_square_factor * vv
    real_poly = wp.static(scalar_t(_BERNOULLI[_TERMS - 1]))
    imag_poly_factor = scalar_t(0)
    # Keep the imaginary component divided by Im(w) through Horner.
    for n in range(wp.static(_TERMS - 2), -1, -1):
        coefficient = wp.static(scalar_t(_BERNOULLI[n]))
        next_real = coefficient + real_square * real_poly - imag_square_product * imag_poly_factor
        imag_poly_factor = imag_square_factor * real_poly + real_square * imag_poly_factor
        real_poly = next_real
    real_cube = real_w * (uu - scalar_t(3) * vv)
    imag_cube_factor = scalar_t(3) * uu - vv
    correction = imag_cube_factor * real_poly + real_cube * imag_poly_factor
    return scalar_t(1) + (correction - scalar_t(0.5) * real_w)


@wp.func
def dilog_imag(x: scalar_t, y: scalar_t) -> scalar_t:
    """Return Im(Li2(x+i*y)) on the principal branch for |x+i*y| <= 1."""
    if y == scalar_t(0):
        return y

    distance = scalar_t(1) - x
    abs_y = wp.abs(y)
    reflected = x > scalar_t(0.5)
    if abs_y < scalar_t(wp.static(_SMALL_IMAG)):
        # Take the imaginary-axis derivative before multiplying by y.
        # This avoids rounding a subnormal intermediate angle to zero.
        if reflected:
            if distance == scalar_t(0):
                return y * (scalar_t(1) - wp.log(abs_y))
            return y * (-wp.log(distance) / x)
        return y * (_imaginary_factor(-wp.log(distance), scalar_t(0)) / distance)

    reduced_x = wp.where(reflected, distance, x)
    complement = wp.where(reflected, x, distance)
    angle = wp.atan2(y, complement)
    y_squared = y * y
    radial_delta = y_squared - reduced_x * (scalar_t(1) + complement)
    radial_squared = scalar_t(1) + radial_delta
    # Restore the part lost to rounding 1 + radial_delta. It matters when
    # the reflection multiplies the log of a near-unit radius by an angle.
    lost = radial_delta - (radial_squared - scalar_t(1))
    real_w = -scalar_t(0.5) * (wp.log(radial_squared) + lost / radial_squared)
    factor = _imaginary_factor(real_w, angle * angle)
    if reflected:
        # Euler reflection, using Li2(1-x+i*y) by conjugation.
        if distance == scalar_t(0):
            log_distance = wp.log(abs_y)
        else:
            log_distance = scalar_t(0.5) * wp.log(distance * distance + y_squared)
        return angle * (factor - log_distance) - real_w * wp.atan2(y, distance)
    return angle * factor
