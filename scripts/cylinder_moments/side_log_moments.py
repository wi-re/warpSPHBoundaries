"""Seven algebraic corrections to the capped-cylinder K7 logarithmic moment."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.discs.factored import carlson_s_reflection, carlson_s_update, product, quotient, root
from disc_moments.power_coefficients import carlson_coefficients, coeffs_t, radial_powers, root_coefficients
from warpSPHBoundaries.fluxbridge.math.capped_cylinder_k7 import capped_cylinder_k7, capped_cylinder_k7_whole
from warpSPHBoundaries.fluxbridge.math.elliptic import _DUPLICATION_LIMIT, carlson_rj_cap


@wp.func
def _carlson_coefficients_with_pole(x0: scalar_t, y0: scalar_t, p0: scalar_t):
    """Coefficients of RJ(x0, 1, y0*(1-t), p0)/3 through degree seven.

    The fixed pole comes from 1/u. Perturbing the third square root inserts
    the powers of the panel coordinate in a single Carlson duplication.
    """
    one = scalar_t(1)
    unit = coeffs_t()
    unit[0] = one
    x = x0 * unit
    y = unit
    z = y0 * unit
    z[1] = -y0
    pole = p0 * unit
    determinant = product(product(pole - x, pole - y), pole - z)
    scale = one
    accum = coeffs_t()
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        sx = root_coefficients(x, 7)
        sy = root(y)
        sz = root(z)
        sp = root(pole)
        denom = product(product(sp + sx, sp + sy), sp + sz)
        if step == 0:
            accum = scalar_t(.5) * denom
        else:
            reflected = carlson_s_reflection(accum, determinant, scale)
            fraction = quotient(scale * unit, denom)
            accum = carlson_s_update(reflected, determinant, fraction, scale, unit)
        shift = product(sx, sy + sz) + product(sy, sz)
        x = scalar_t(.25) * (x + shift)
        y = scalar_t(.25) * (y + shift)
        z = scalar_t(.25) * (z + shift)
        pole = scalar_t(.25) * (pole + shift)
        scale *= scalar_t(.25)
    inverse = quotient(unit, accum)
    residual = scale * product(determinant, product(inverse, inverse))
    mean = (x + y + z + scalar_t(2) * pole) / scalar_t(5)
    rf_mean = (x + y + z) / scalar_t(3)
    first_kind = quotient(unit, root(rf_mean))
    return first_kind, (product(inverse, unit - residual / scalar_t(3))
            + quotient((scale / scalar_t(3)) * unit, product(mean, root(mean))))


@wp.func
def _panel(upper: scalar_t, a: scalar_t, width: scalar_t, kappa: scalar_t,
           start: scalar_t, step: scalar_t, x: scalar_t, ratio: scalar_t,
           scale: scalar_t, tangent: bool, cap2: scalar_t):
    """Integrate the scaled derivative on T=start+step*v, 0<=v<=1."""
    one = scalar_t(1)
    raw = coeffs_t()
    moments = coeffs_t()
    delta = width * step
    forward = start == scalar_t(0) and scalar_t(0) < a and a <= delta
    if forward:
        # For division by u=a+delta*v this is the direction with multiplier <=1.
        # Reduce the zeroth pole to the reciprocal characteristic before division.
        raw = carlson_coefficients(x, one, ratio, 0, 7)
        l = wp.where(tangent, scalar_t(0), kappa * step)
        t = l * (a / delta)
        alpha = scalar_t(0)
        beta = one
        if not tangent:
            alpha = a / (a + cap2)
            beta = cap2 / (a + cap2)
        denom = one + t
        cosine2 = x / ratio
        reciprocal = ratio * (cosine2 + l * ((t + alpha) / denom))
        angle_ratio = wp.sqrt((beta / denom) * delta * x) / wp.sqrt(a)
        angle = wp.sqrt(cosine2)
        if angle_ratio > scalar_t(0):
            angle *= wp.atan2(angle_ratio, one) / angle_ratio
        moments[0] = (raw[0] - angle) / denom
        if l > scalar_t(0):
            moments[0] -= ((l / denom) * ((t + alpha) / denom) * ratio / scalar_t(3)
                           *carlson_rj_cap(x, ratio, reciprocal))
    elif a > scalar_t(0):
        # w*T/u is its value at v=0 plus a single Carlson pole.
        # v=ratio/(s+ratio) in Carlson's integration coordinate s.
        u0 = a + width * start
        u1 = a + width * (start + step)
        p = ratio * (u1 / u0)
        raw, pole = _carlson_coefficients_with_pole(x, ratio, p)
        moments = ((width * start / u0) * raw
                   + ((a / u0) * (width * step / u0) * ratio) * pole)
    else:
        raw = carlson_coefficients(x, one, ratio, 0, 7)
        moments = raw
    binomial = one
    for j in range(1, 8):
        binomial *= scalar_t(2 * j - 1) / scalar_t(2 * j)
        raw[j] /= binomial
        if forward:
            moments[j] = raw[j] - (a / delta) * moments[j - 1]
        else:
            moments[j] /= binomial
    powers = radial_powers(moments, start, step, 7)
    result = coeffs_t()
    for j in range(7):
        moment = powers[j]
        if not tangent:
            moment -= kappa * powers[j + 1]
        result[j] = (scalar_t(.5) * upper * scale) * moment
    return result, scale * radial_powers(raw, start, step, 7)


@wp.func
def side_algebraic_moments(radius: scalar_t, distance: scalar_t, c: scalar_t):
    """Logarithmic derivative corrections and algebraic cap (c/r) and sphere (z) moments."""
    zero, one = scalar_t(0), scalar_t(1)
    gap = distance - radius
    far = radius + distance
    a = gap * gap
    available = (one - wp.abs(gap)) * (one + wp.abs(gap))
    span = scalar_t(4) * radius * distance
    width = wp.min(span, available)
    upper = a + width
    kappa = width / span
    c2 = c * c
    cap = wp.clamp(available - c2, zero, width)
    end = cap / width
    corrections = coeffs_t()
    cap_moments = coeffs_t()
    sphere_moments = coeffs_t()
    if cap > zero:
        ratio = (a + c2) / (a + c2 + cap)
        x = ratio * ((span - cap) / span)
        scale = scalar_t(2) * wp.sqrt(end) * (c / wp.sqrt(a + c2 + cap))
        corrections, cap_moments = _panel(upper, a, width, kappa, zero, end, x, ratio, scale, False, c2)
    if width > cap:
        if far == one:
            # (1-T) cancels the coincident conic and sphere roots.
            scale = scalar_t(2) / wp.sqrt(width)
            whole, unused = _panel(upper, a, width, kappa, zero, one, one, one, scale, True, c2)
            corrections += whole
            if cap > zero:
                lower, unused = _panel(upper, a, width, kappa, zero, end, one, one, scale * wp.sqrt(end), True, c2)
                corrections -= lower
            # The nonlog sphere moment is 2 sqrt(w) times the integral of t^(2j)
            # from sqrt(end) to one. Factor the endpoint power difference.
            lower_root = wp.sqrt(end)
            height = scalar_t(2) * wp.sqrt(width) * ((width - cap) / width) / (one + lower_root)
            geometric_sum = one
            for j in range(7):
                sphere_moments[j] = height * geometric_sum / scalar_t(2 * j + 1)
                geometric_sum = (one + lower_root) + end * geometric_sum
        else:
            sphere = width - cap
            separation = wp.abs((one - far) * (one + far))
            root_end = separation + sphere
            ratio = separation / root_end
            scale = scalar_t(2) * wp.sqrt((sphere / width) / kappa) / wp.sqrt(root_end)
            upper_part, plain = _panel(upper, a, width, kappa, one, -sphere / width, ratio * end, ratio, scale, False, c2)
            corrections += upper_part
            for j in range(7):
                sphere_moments[j] = available * plain[j] - width * plain[j + 1]
    return corrections, cap_moments, sphere_moments


@wp.func
def side_log_moments(radius: scalar_t, distance: scalar_t, c: scalar_t, corrections: coeffs_t):
    one = scalar_t(1)
    far = radius + distance
    gap = distance - radius
    a = gap * gap
    span = scalar_t(4) * radius * distance
    available = (one - wp.abs(gap)) * (one + wp.abs(gap))
    kappa = wp.min(one, available / span)
    moments = coeffs_t()
    if far < one:
        moments[7] = capped_cylinder_k7_whole(a, far, span, available, (one - far) * (one + far), c)
    else:
        moments[7] = capped_cylinder_k7(gap, one / (one + far), c)
    for j in range(6, -1, -1):
        moments[j] = (kappa * scalar_t(j + 1) * moments[j + 1] + corrections[j]) / (scalar_t(2 * j + 1) * scalar_t(.5))
    return moments
