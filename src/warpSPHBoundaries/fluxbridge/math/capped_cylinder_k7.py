"""Direct seventh logarithmic moment on a knot-clipped cylinder rim."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from . import _cylinder_appell_coefficients as coeff
from .cylinder_appell import _B, _D, _FP32, _P, _poly_t, _TERMS, _UPPER_D, _UPPER_TERMS
from .elementary import log1p
from .hypergeometric import _beta_fraction


_P_CAP = wp.constant(_poly_t(*(coeff.P_CAP_32 if _FP32 else coeff.P_CAP_64)))


@wp.func
def _smooth_moment(poly: _poly_t, a: scalar_t, upper: scalar_t, order: scalar_t) -> scalar_t:
    """Contraction with the moments of (a+(upper-a)*s)^j s^(order-1)."""
    moment = scalar_t(1)/order
    power = scalar_t(1)
    total = poly[0]*moment
    for i in range(1, wp.static(_TERMS)):
        degree = scalar_t(i)
        power *= upper
        moment = (power+degree*a*moment)/(order+degree)
        total += poly[i]*moment
    return total


@wp.func
def _sphere_lower(a: scalar_t, width: scalar_t, kappa: scalar_t) -> scalar_t:
    """Saturated piece below u=1/2, including the exact affine log moments."""
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
    delta = half-a
    end = delta/width
    argument = kappa*end
    rho = two*delta
    forward = a <= delta
    pole = zero
    exponent = scalar_t(7.5)
    ratio = zero
    if forward:
        ratio = a/delta
        root = wp.sqrt(ratio)
        pole = two*(one-root*wp.atan2(one, root))
        for i in range(1, 8):
            pole = one/(scalar_t(i)+half)-ratio*pole
    else:
        exponent += scalar_t(wp.static(_TERMS-1))
        pole = (rho/(exponent+one))*_beta_fraction(one, exponent+two, rho)
        ratio = delta/a

    total, power = scalar_t(0), scalar_t(1)
    log_end = scalar_t(1.03972077083991796413)  # log(2/sqrt(1/2))
    for i in range(wp.static(_TERMS)):
        j = wp.where(forward, i, wp.static(_TERMS-1)-i)
        moment = (log_end+half*pole)/exponent + _smooth_moment(_P, a, half, exponent)
        if forward:
            total += _D[j]*power*moment
            power *= argument
            exponent += one
            pole = one/exponent-ratio*pole
        else:
            total = argument*total+_D[j]*moment
            pole = ratio*(one/exponent-pole)
            exponent -= one

    end2 = end*end
    return ((end2*end2)*(end2*end))*wp.sqrt(end)*total


@wp.func
def _sphere_upper(width: scalar_t, lower: scalar_t, kappa: scalar_t, tangent: bool) -> scalar_t:
    """Saturated piece above u=1/2, using incomplete beta moments."""
    half, one = scalar_t(0.5), scalar_t(1)
    extent = one-lower
    root_v, root_t = wp.sqrt(extent), wp.sqrt(lower)
    angle = wp.atan2(root_v, root_t)
    degree = scalar_t(1.5)
    moment = angle-root_v*root_t
    boundary = extent*root_v*root_t
    if tangent:
        degree = one
        # B_v(1,1/2) = 2*(1-sqrt(1-v)).
        moment = scalar_t(2)*(extent/(one+root_t))
        boundary = extent*root_t
    for i in range(7):
        p = scalar_t(i)+half
        moment = (p*moment+boundary)/(p+degree)
        boundary *= lower

    p0 = scalar_t(7.5)
    total, v_power = scalar_t(0), scalar_t(1)
    wide = kappa > half
    d_terms = wp.where(wide, wp.static(_UPPER_TERMS), wp.static(_TERMS))
    for i in range(wp.static(_TERMS)):
        part = moment
        if not tangent:
            coefficient = moment
            edge = boundary
            part = scalar_t(0)
            compensation = scalar_t(0)
            for j in range(d_terms):
                p = p0+scalar_t(j)
                weight = scalar_t(0)
                if wide:
                    weight = _UPPER_D[j]
                else:
                    weight = _D[j]
                corrected = weight*coefficient-compensation
                updated = part+corrected
                compensation = (updated-part)-corrected
                part = updated
                coefficient = kappa*((p*coefficient+edge)/(p+degree))
                edge *= kappa*lower
        total += _B[i]*v_power*part
        v_power *= width
        moment = (degree*moment-boundary)/(p0+degree)
        boundary *= extent
        degree += one
    return wp.sqrt(width)*total


@wp.func
def _high_cap_deficit(a: scalar_t, width: scalar_t, kappa: scalar_t,
                      cap: scalar_t, cap2: scalar_t, cut: scalar_t) -> scalar_t:
    """Replace the saturated logarithm below u=1-c^2 after canceling log(u)."""
    one = scalar_t(1)
    end = cut/width
    argument = kappa*end
    upper = a+cut
    base = -log1p(cap-one)
    power, total = scalar_t(1), scalar_t(0)
    for j in range(wp.static(_TERMS)):
        order = scalar_t(j)+scalar_t(7.5)
        deficit = (base/order+_smooth_moment(_P, a, upper, order)
                   -_smooth_moment(_P_CAP, a/cap2, upper/cap2, order))
        total += _D[j]*power*deficit
        power *= argument
    end2 = end*end
    return ((end2*end2)*(end2*end))*wp.sqrt(end)*total


@wp.func
def capped_cylinder_k7(g: scalar_t, q: scalar_t, c: scalar_t) -> scalar_t:
    """K7 for a knot-clipped rim, with c the nonnegative normalized cap height.

    g=(d-R)/H and q=H/(H+d+R). NaN means the chart is unresolved.
    """
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    bad = scalar_t(wp.nan)
    near = wp.abs(g)
    if not (near <= one and zero < q and q <= half and c >= zero and wp.isfinite(c)):
        return bad
    if c == zero or near == one:
        return zero
    a = near*near
    remainder = one-near
    width = remainder*(one+near)
    tangent = q == half
    kappa = one
    if not tangent:
        far_gap = (one-scalar_t(2)*q)+q*remainder
        kappa = ((width*q)*q)/(far_gap*(one-q*remainder))
        if kappa > scalar_t(0.625):
            return bad
    cap2 = c*c
    cut = width-cap2
    if cut > zero and cut+a > half*cap2:
        return bad
    lower = wp.max(zero, (half-a)/width)
    value = _sphere_upper(width, lower, kappa, tangent)
    if lower > zero:
        value += _sphere_lower(a, width, kappa)
    if cut > zero:
        value -= _high_cap_deficit(a, width, kappa, c, cap2, cut)
    if value < zero or not wp.isfinite(value):
        return bad
    return value
