"""Unit-support Wendland2 solid gradient for a whole cylinder ring."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.surface import side_margin
from warpSPHBoundaries.fluxbridge.discs.factored import radial_measure
from warpSPHBoundaries.fluxbridge.math.cylinder_appell import cylinder_appell_whole
from warpSPHBoundaries.fluxbridge.math.dilogarithm import dilog_imag
from warpSPHBoundaries.fluxbridge.math.elliptic import (
    _RELATIVE_SPREAD,
    _RJ_LIMIT,
    _duplication_shift,
    _rd_rj_tail,
    _rj_rest,
    carlson_rc_roots,
    carlson_rj_cylinder,
)


_CosineMoments = wp.types.vector(length=4, dtype=scalar_t)
_Divided = wp.types.vector(length=2, dtype=scalar_t)


@wp.func
def _product(left: _Divided, right: _Divided, separation: scalar_t) -> _Divided:
    return _Divided(left[0] * right[0],
                    left[1] * right[0] + (left[0] + separation * left[1]) * right[1])


@wp.func
def _atan_difference(square: scalar_t) -> scalar_t:
    """(atan(v)/v - 1)/v² from the repeated-root Carlson RJ."""
    one = scalar_t(1)
    # The three equal roots of RJ(1,1,1,1+v²) stay at one after duplication.
    alpha = scalar_t(4) + scalar_t(3) * square
    beta = wp.sqrt(one + square) * (scalar_t(4) + square)
    first = carlson_rc_roots(alpha, beta)
    rj, unused_rounds = _rj_rest(one, one, one, one + scalar_t(0.25) * square, one, first)
    return -rj / scalar_t(3)


@wp.func
def _divided_tail(x: scalar_t, y: scalar_t, z: scalar_t, n: scalar_t, power: scalar_t) -> scalar_t:
    """Terminal contribution to ((1+n) RJ(p) - RJ(1))/(3*n)."""
    one = scalar_t(1)
    mean = (x + y + scalar_t(3) * z) / scalar_t(5)
    mean_shift = (scalar_t(2) / scalar_t(5)) * power / mean
    ratio = one + n * mean_shift
    root_ratio = wp.sqrt(ratio)
    cube_ratio = ratio * root_ratio
    shift = mean_shift / (mean * ratio)
    dx = _Divided((mean - x) / mean, x * shift)
    dy = _Divided((mean - y) / mean, y * shift)
    dz = _Divided((mean - z) / mean, z * shift)
    dp = _Divided(dz[0], dz[1] - power / (mean * ratio))
    pp = _product(dp, dp, n)
    xy = _product(dx, dy, n)
    xyz = _product(xy, dz, n)
    e2 = xy + _product(dx + dy, dz, n) - scalar_t(3) * pp
    e3 = xyz + _product(dp, scalar_t(2) * e2 + scalar_t(4) * pp, n)
    e4 = _product(scalar_t(2) * xyz + _product(dp, e2 + scalar_t(3) * pp, n), dp, n)
    e5 = _product(xyz, pp, n)
    tail = _rd_rj_tail(e2[0], e3[0], e4[0], e5[0])
    difference = (
        -(scalar_t(3) / scalar_t(14)) * e2[1] + e3[1] / scalar_t(6)
        + (scalar_t(9) / scalar_t(88)) * _product(e2, e2, n)[1]
        - (scalar_t(3) / scalar_t(22)) * e4[1]
        - (scalar_t(9) / scalar_t(52)) * _product(e2, e3, n)[1]
        + (scalar_t(3) / scalar_t(26)) * e5[1]
    )
    # Divide the prefactor difference before taking the inverse square root.
    prefactor_difference = (
        one - mean_shift * (one + root_ratio + ratio) / (one + root_ratio)
    ) / cube_ratio
    return (tail * prefactor_difference + ((one + n) / cube_ratio) * difference) / (
        scalar_t(3) * mean * wp.sqrt(mean)
    )


@wp.func
def _sine_cosine_pole(q: scalar_t, n: scalar_t) -> scalar_t:
    """Integral of sin²(theta) cos²(theta)/(1+n sin²(theta)) under dtheta/sqrt(.)."""
    one = scalar_t(1)
    x = scalar_t(0)
    y = scalar_t(q)
    z = scalar_t(1)
    power = scalar_t(1)
    shift_history = scalar_t(0)
    result = scalar_t(0)
    for step in range(wp.static(_RJ_LIMIT)):
        separation = n * power
        p = z + separation
        if p - x <= scalar_t(wp.static(_RELATIVE_SPREAD)) * p:
            break
        sx, sy, sz = wp.sqrt(x), wp.sqrt(y), wp.sqrt(z)
        sum_roots = sx + sy + sz
        root_product = sx * sy * sz
        alpha_z = z * sum_roots + root_product
        alpha_p = alpha_z + separation * sum_roots
        # beta_p²-alpha_p² = (p-x)(p-y)(p-z). Divide by n before
        # evaluating the difference of the two circular terms.
        square_per_n = (((p - x) / alpha_p) * ((p - y) / alpha_p)) * power
        circular = _atan_difference(n * square_per_n)
        difference = (
            ((shift_history * sum_roots + root_product) / alpha_z
             + (one + n) * square_per_n * circular) / alpha_p
        )
        result += power * difference
        shift = _duplication_shift(sx, sy, sz)
        quarter = scalar_t(0.25)
        shift_history = (shift_history + shift) * quarter
        x, y, z = (x + shift) * quarter, (y + shift) * quarter, (z + shift) * quarter
        power *= quarter
    return result + power * _divided_tail(x, y, z, n, power)


@wp.func
def wendland2_gradient_whole(radius: scalar_t, distance: scalar_t) -> scalar_t:
    """Positive projection toward the axis for d+R <= 1, at h=1."""
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    if distance == zero or radius == zero:
        return zero

    gap = wp.abs(distance - radius)
    far = distance + radius
    far_squared = far * far
    if far_squared == zero:
        # The contact measure is O(distance*radius²). Here its cubic scale
        # is below representability even though the bare log diverges.
        return zero
    a = gap * gap
    span = scalar_t(4) * radius * distance
    c = side_margin(radius, distance) * (one + gap)
    if c == zero:
        return zero
    root_c = wp.sqrt(c)
    far_margin = (one - wp.max(radius, distance)) - wp.min(radius, distance)
    complement = far_margin * (one + far)

    # Coefficients from the conic primitive of the axial logarithm.
    s0 = scalar_t(3.0 / 128.0) * (
        scalar_t(16) * a * (a + span + scalar_t(4))
        + span * (scalar_t(5) * span + scalar_t(32))
    )
    s1 = (span * (scalar_t(16) * a + scalar_t(5) * span + scalar_t(32))
          - scalar_t(48) * a * (a + scalar_t(4))) * scalar_t(1.0 / 64.0)
    s2_per_span = (span - scalar_t(16) * a - scalar_t(32)) * scalar_t(1.0 / 16.0)
    s3_per_span2 = scalar_t(-3.0 / 8.0)

    # After polynomial division by u=a+span*t the algebraic numerator is
    # t(1-t) times a quadratic, plus a pole with the same vanishing endpoints.
    p0 = c * (scalar_t(2) + scalar_t(13) * a) + s1 - s2_per_span * a + s3_per_span2 * a * a
    p1 = span * (scalar_t(13) * (c - a) - scalar_t(2) + s2_per_span - s3_per_span2 * a)
    p2 = span * span * (s3_per_span2 - scalar_t(13))
    scaled_pole = span * s0 - a * (s1 - a * (s2_per_span - a * s3_per_span2))

    pole = zero
    pole_per_span = scalar_t(0)
    log_weight = zero
    moment1 = scalar_t(1) / scalar_t(3)
    moment2 = scalar_t(1) / scalar_t(5)
    moment3 = scalar_t(1) / scalar_t(7)
    if far_margin == zero:
        # The algebraic weight has the elementary v=sin(theta) chart.
        if gap == zero:
            pole = one
            log_weight = scalar_t(4) * wp.static(scalar_t(0.9159655941772190151))
        else:
            if a < span:
                pole = one - (gap / root_c) * wp.atan2(root_c, gap)
            else:
                pole_per_span = -_atan_difference(c / a) / a
            ratio = wp.min(radius, distance) / wp.max(radius, distance)
            log_weight = scalar_t(4) * dilog_imag(zero, wp.sqrt(ratio))
    else:
        q = complement / c
        k, moments = radial_measure(q, zero, one, _CosineMoments())
        cos2 = moments[0]
        moment1 = half * (cos2 - moments[1])
        moment2 = scalar_t(0.25) * (cos2 - scalar_t(2) * moments[1] + moments[2])
        moment3 = scalar_t(0.125) * (
            cos2 - scalar_t(3) * (moments[1] - moments[2]) - moments[3]
        )
        if a == zero:
            pole = cos2
        elif a < span:
            # Use the reciprocal characteristic when the original pole is
            # close to the integration endpoint. The cosine moment is finite
            # even as the complementary parameter tends to zero.
            r = c
            cos_pole = k - wp.sqrt(r) * carlson_rj_cylinder(q, r) / scalar_t(3)
            b = far * far
            elementary = scalar_t(wp.pi) * half * (gap * far * root_c / span)
            pole = cos2 - elementary + (a / span) * (complement * k + b * cos_pole)
        else:
            n = span / a
            if n == zero:
                pole_per_span = moment1 / a
            else:
                pole_per_span = _sine_cosine_pole(q, n) / a
        near_fraction = gap / far
        log_weight, unused_angle0, unused_angle1 = cylinder_appell_whole(
            near_fraction * near_fraction, far_squared
        )

    # Multiply the divided-pole correction by scale/span using its exact
    # geometry, so a collapsed span never creates a large inverse width.
    normalization = eval_C_d(3, wp.static(KernelFunctions.Wendland2.value))
    scale_per_span = scalar_t(20) * radius * normalization
    algebraic = p0 * moment1 + p1 * moment2 + p2 * moment3
    if a >= span:
        endpoint = (algebraic + scaled_pole * pole_per_span) / root_c - s0 * half * log_weight
        return distance * ((scalar_t(4) * scale_per_span * radius) * endpoint)
    return scale_per_span * (
        (span * algebraic + scaled_pole * pole) / root_c - span * s0 * half * log_weight
    )
