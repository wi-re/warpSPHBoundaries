"""Direct seventh logarithmic moment on a knot-clipped cylinder rim."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from . import _cylinder_appell_coefficients as coeff
from .capped_cylinder_log import _asinh_ratio
from .cylinder_appell import _B, _D, _FP32, _P, _poly_t, _TERMS, _UPPER_D, _UPPER_TERMS
from .elementary import log1p
from .hypergeometric import _beta_fraction


_P_CAP = wp.constant(_poly_t(*(coeff.P_CAP_32 if _FP32 else coeff.P_CAP_64)))
_CAP_SEED_TERMS = 9 if _FP32 else 16
# Include the next represented value when normalizing an endpoint on the chart.
_CONIC_LIMIT = wp.constant(scalar_t(0.625+2.0**(-24 if _FP32 else -53)))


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
def _sphere_lower(a: scalar_t, width: scalar_t, kappa: scalar_t,
                  upper: scalar_t) -> scalar_t:
    """Saturated piece below u=1/2, including the exact affine log moments."""
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
    delta = upper-a
    if delta <= zero:
        return zero
    end = delta/width
    argument = kappa*end
    rho = delta/upper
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
    if upper < half:
        log_end -= half*log1p(two*upper-one)
    for i in range(wp.static(_TERMS)):
        j = wp.where(forward, i, wp.static(_TERMS-1)-i)
        moment = (log_end+half*pole)/exponent + _smooth_moment(_P, a, upper, exponent)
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
def _small_sphere(width: scalar_t, extent: scalar_t, cap2: scalar_t,
                  kappa: scalar_t, tangent: bool) -> scalar_t:
    """Integrate the product of the smooth endpoint factors in v=extent*x."""
    zero, one, two = scalar_t(0), scalar_t(1), scalar_t(2)
    degree = one
    ratio = zero
    scale = wp.sqrt(width)*extent
    if not tangent:
        degree = scalar_t(1.5)
        gap = one-kappa
        ratio = (extent*kappa)/gap
        scale *= wp.sqrt(extent/gap)

    # P G' = A G, G=(1-extent*x)^(13/2)/sqrt(1+ratio*x).
    p1 = ratio-extent
    p2 = -ratio*extent
    a0 = -scalar_t(0.5)*(scalar_t(13)*extent+ratio)
    a1 = scalar_t(6)*p2
    # (1-cap2*x)(2*x*P*F' + (P-2*x*A)*F) = P*G.
    q1 = p1-two*a0
    q2 = p2-two*a1
    b1, b2, b3 = p1-cap2, p2-cap2*p1, -cap2*p2
    d1, d2, d3 = q1-cap2, q2-cap2*q1, -cap2*q2
    g1, g2 = scalar_t(1), scalar_t(0)
    f1, f2, f3 = scalar_t(1), scalar_t(0), scalar_t(0)
    total = one/degree
    for i in range(1, wp.static(_TERMS)):
        n = scalar_t(i)
        g = ((a0-(n-one)*p1)*g1+(a1-(n-two)*p2)*g2)/n
        f = (g+p1*g1+p2*g2-(two*(n-one)*b1+d1)*f1
             -(two*(n-two)*b2+d2)*f2-(two*(n-scalar_t(3))*b3+d3)*f3)/(two*n+one)
        total += f/(degree+n)
        g2 = g1
        g1 = g
        f3 = f2
        f2 = f1
        f1 = f
    return scale*total


@wp.func
def _sphere_upper(width: scalar_t, lower: scalar_t, extent: scalar_t,
                  kappa: scalar_t, tangent: bool) -> scalar_t:
    """Saturated piece above u=1/2, using incomplete beta moments."""
    half, one = scalar_t(0.5), scalar_t(1)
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
def _cap_pole_seed(a: scalar_t, delta: scalar_t, p: scalar_t) -> scalar_t:
    """Product-beta moment at the top of the backward ladder, for a > delta."""
    one = scalar_t(1)
    ratio = delta/(a+delta)
    beta = one/(p+one)
    total = beta
    product, binomial = scalar_t(1), scalar_t(1)
    for i in range(1, wp.static(_CAP_SEED_TERMS)):
        n = scalar_t(i)
        binomial *= delta*(one-scalar_t(0.5)/n)
        product = ratio*product+binomial
        beta *= n/(p+one+n)
        total += product*beta
    return ratio*total


@wp.func
def _direct_cap(a: scalar_t, width: scalar_t, kappa: scalar_t,
                c: scalar_t, cap2: scalar_t, delta: scalar_t) -> scalar_t:
    """Positive cap prefix from scaled affine-root and pole moment recurrences."""
    half, one, two = scalar_t(0.5), scalar_t(1), scalar_t(2)
    end = delta/width
    argument = kappa*end
    root_a, root_delta = wp.sqrt(a), wp.sqrt(delta)
    offset = a+cap2
    log_end = half*log1p((two*c)/(one-c))
    p = scalar_t(7.5)
    wide = argument > half
    terms = wp.where(wide, wp.static(_UPPER_TERMS), wp.static(_TERMS))
    total = scalar_t(0)
    if a <= delta:
        ratio = a/delta
        root_moment, pole = one/(p-half), one/(p-half)
        if offset > scalar_t(0):
            origin = (two/root_delta)*_asinh_ratio(root_delta, wp.sqrt(offset))
            first_pole = origin
            if a > scalar_t(0):
                angle_arg = c*root_delta
                scaled_angle = one
                if angle_arg > root_a:
                    scaled_angle = (root_a/angle_arg)*wp.atan2(angle_arg, root_a)
                elif angle_arg > scalar_t(0):
                    quotient = angle_arg/root_a
                    if quotient > scalar_t(0):
                        scaled_angle = wp.atan2(angle_arg, root_a)/quotient
                first_pole -= two*scaled_angle
            if offset <= delta:
                root_moment, pole = origin, first_pole
                for i in range(1, 8):
                    root_moment = (one-(scalar_t(i)-half)*offset*root_moment)/(scalar_t(i)*delta)
                    pole = root_moment-ratio*pole
            else:
                root_moment = _beta_fraction(half, p+one, delta)/p
                previous = root_moment
                pole = root_moment
                power = scalar_t(1)
                for i in range(1, 7):
                    order = p-scalar_t(i)
                    previous = (one-(order+half)*delta*previous)/(order*offset)
                    power *= -ratio
                    pole += power*previous
                pole -= ratio*power*first_pole

        scale = kappa/width
        power, compensation = scalar_t(1), scalar_t(0)
        for i in range(terms):
            coefficient = scalar_t(0)
            if wide:
                coefficient = _UPPER_D[i]
            else:
                coefficient = _D[i]
            weighted = coefficient*((power*log_end+half*c*pole)/p)-compensation
            updated = total+weighted
            compensation = (updated-total)-weighted
            total = updated
            root_moment = scale*((power-p*offset*root_moment)/(p+half))
            pole = root_moment-(scale*a)*pole
            power *= argument
            p += one
    else:
        p += scalar_t(terms-1)
        root_moment = _beta_fraction(half, p+one, delta)/p
        pole = _cap_pole_seed(a, delta, p)
        ratio = delta/a
        for i in range(terms):
            j = terms-1-i
            coefficient = scalar_t(0)
            if wide:
                coefficient = _UPPER_D[j]
            else:
                coefficient = _D[j]
            total = argument*total+coefficient*((log_end+half*c*pole)/p)
            pole = ratio*(root_moment-pole)
            root_moment = (one-(p-half)*delta*root_moment)/((p-one)*offset)
            p -= one
    end2 = end*end
    return ((end2*end2)*(end2*end))*wp.sqrt(end)*total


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
        if kappa > _CONIC_LIMIT:
            return bad
    cap2 = c*c
    cut = width-cap2
    direct = cut > zero and cut+a > half*cap2
    lower = wp.max(zero, (half-a)/width)
    extent = one-lower
    prefix = zero
    short_sphere = False
    if direct:
        cap_end = cut/width
        if kappa*cap_end > _CONIC_LIMIT:
            return bad
        prefix = _direct_cap(a, width, kappa, c, cap2, cut)
        if cap2 > half:
            # Use B only for 1-u <= 1/2. The lower sphere chart covers the rest.
            prefix += (_sphere_lower(a, width, kappa, half)
                       - _sphere_lower(a, width, kappa, one-cap2))
        else:
            lower = cap_end
            extent = cap2/width
            short_sphere = extent <= scalar_t(0.0625)
    elif lower > zero:
        prefix = _sphere_lower(a, width, kappa, half)
    if short_sphere:
        value = prefix+_small_sphere(width, extent, cap2, kappa, tangent)
    else:
        value = prefix+_sphere_upper(width, lower, extent, kappa, tangent)
    if cut > zero and not direct:
        value -= _high_cap_deficit(a, width, kappa, c, cap2, cut)
    if value < zero or not wp.isfinite(value):
        return bad
    return value
