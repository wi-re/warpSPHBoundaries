"""Direct seventh logarithmic moment of a cylindrical rim in a knot sphere."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from . import _cylinder_appell_coefficients as coeff
from .capped_cylinder_log import _asinh_ratio
from .cylinder_appell import (
    _B, _D, _FP32, _P, _poly_t, _TERMS, _UPPER_D, _UPPER_TERMS, _upper_poly_t,
)
from .elementary import log1p
from .hypergeometric import _beta_fraction


_P_CAP = wp.constant(_poly_t(*(coeff.P_CAP_32 if _FP32 else coeff.P_CAP_64)))
_CAP_SEED_TERMS = 9 if _FP32 else 16
_SPHERE_SEED_TERMS = 10 if _FP32 else 19
_RIM_DEGREE = 7 if _FP32 else 13
_RIM_TERMS = _TERMS+_RIM_DEGREE
_rim_poly_t = wp.types.vector(length=_RIM_TERMS, dtype=scalar_t)
_rim_power_t = wp.types.vector(length=_RIM_DEGREE+1, dtype=scalar_t)
_RIM_POWER = wp.constant(_rim_power_t(*(coeff.RIM_POWER_32 if _FP32 else coeff.RIM_POWER_64)))
_PANEL_TERMS = 11 if _FP32 else 20
_PANEL_EDGES_VALUES = (.375, .4375, .5, .5625, .625, .65625, .6875, .71875,
                       .75, .84375, .9375, 1.)
_panel_edges_t = wp.types.vector(length=len(_PANEL_EDGES_VALUES), dtype=scalar_t)
_PANEL_EDGES = wp.constant(_panel_edges_t(*_PANEL_EDGES_VALUES))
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
                  upper: scalar_t, delta: scalar_t) -> scalar_t:
    """Saturated piece below u=1/2, including the exact affine log moments."""
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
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
    if upper < scalar_t(0.25):
        log_end = scalar_t(0.69314718055994530942)-half*wp.log(upper)
    elif upper < half:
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
def _root_pole_seed(a: scalar_t, delta: scalar_t, root_ratio: scalar_t, p: scalar_t) -> scalar_t:
    """Product-beta moment at the top of the backward ladder, for a > delta."""
    one = scalar_t(1)
    ratio = delta/(a+delta)
    beta = one/(p+one)
    total = beta
    product, binomial = scalar_t(1), scalar_t(1)
    terms = wp.where(root_ratio < scalar_t(0), wp.static(_SPHERE_SEED_TERMS), wp.static(_CAP_SEED_TERMS))
    for i in range(1, terms):
        n = scalar_t(i)
        binomial *= root_ratio*(one-scalar_t(0.5)/n)
        product = ratio*product+binomial
        beta *= n/(p+one+n)
        total += product*beta
    return ratio*total


@wp.func
def _direct_cap(a: scalar_t, width: scalar_t, kappa: scalar_t,
                c: scalar_t, cap2: scalar_t, delta: scalar_t, at_cap_split: bool) -> scalar_t:
    """Positive cap prefix from scaled affine-root and pole moment recurrences."""
    half, one, two = scalar_t(0.5), scalar_t(1), scalar_t(2)
    end = delta/width
    argument = kappa*end
    offset = a+cap2
    normal_delta = delta
    normal_cap = c
    log_end = scalar_t(0)
    if at_cap_split:
        log_end = half*log1p((two*c)/(one-c))
    else:
        upper = a+delta
        top = upper+cap2
        normal_delta = delta/top
        normal_cap = c/wp.sqrt(top)
        offset /= top
        log_end = _asinh_ratio(c, wp.sqrt(upper))
    root_a, root_delta = wp.sqrt(a), wp.sqrt(normal_delta)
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
            if offset <= normal_delta:
                root_moment, pole = origin, first_pole
                for i in range(1, 8):
                    root_moment = (one-(scalar_t(i)-half)*offset*root_moment)/(scalar_t(i)*normal_delta)
                    pole = root_moment-ratio*pole
            else:
                root_moment = _beta_fraction(half, p+one, normal_delta)/p
                previous = root_moment
                pole = root_moment
                power = scalar_t(1)
                for i in range(1, 7):
                    order = p-scalar_t(i)
                    previous = (one-(order+half)*normal_delta*previous)/(order*offset)
                    power *= -ratio
                    pole += power*previous
                pole -= ratio*power*first_pole

        scale = argument/normal_delta
        reverse_root = scale*offset > scalar_t(0.75)
        roots = _upper_poly_t()
        if reverse_root:
            reverse_order = p+scalar_t(terms-1)
            prior_root = _beta_fraction(half, reverse_order+one, normal_delta)/reverse_order
            for j in range(terms-1, -1, -1):
                roots[j] = prior_root
                prior_root = ((one-(reverse_order-half)*normal_delta*prior_root)
                              /((reverse_order-one)*offset))
                reverse_order -= one
        power, compensation = scalar_t(1), scalar_t(0)
        for i in range(terms):
            coefficient = scalar_t(0)
            if wide:
                coefficient = _UPPER_D[i]
            else:
                coefficient = _D[i]
            weighted = coefficient*((power*log_end+half*normal_cap*pole)/p)-compensation
            updated = total+weighted
            compensation = (updated-total)-weighted
            total = updated
            if reverse_root:
                if i+1 < terms:
                    root_moment = (power*argument)*roots[i+1]
            else:
                root_moment = scale*((power-p*offset*root_moment)/(p+half))
            pole = root_moment-(argument*ratio)*pole
            power *= argument
            p += one
    else:
        p += scalar_t(terms-1)
        root_moment = _beta_fraction(half, p+one, normal_delta)/p
        pole = _root_pole_seed(a, delta, normal_delta, p)
        ratio = delta/a
        for i in range(terms):
            j = terms-1-i
            coefficient = scalar_t(0)
            if wide:
                coefficient = _UPPER_D[j]
            else:
                coefficient = _D[j]
            total = argument*total+coefficient*((log_end+half*normal_cap*pole)/p)
            pole = ratio*(root_moment-pole)
            root_moment = (one-(p-half)*normal_delta*root_moment)/((p-one)*offset)
            p -= one
    end2 = end*end
    return ((end2*end2)*(end2*end))*wp.sqrt(end)*total


@wp.func
def _lower_sphere(a: scalar_t, width: scalar_t, near_height2: scalar_t,
                  kappa: scalar_t, delta: scalar_t) -> scalar_t:
    """Sphere prefix for T<=3/8, using the derivative of the sphere logarithm."""
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
    if delta <= zero:
        return zero
    upper = a+delta
    if upper <= half:
        return _sphere_lower(a, width, kappa, upper, delta)
    end = delta/width
    argument = kappa*end
    root_ratio = delta/near_height2
    root_end = wp.sqrt(one-root_ratio)
    root_near = wp.sqrt(near_height2)
    log_end = _asinh_ratio(wp.sqrt(near_height2-delta), wp.sqrt(upper))
    p = scalar_t(7.5)+scalar_t(wp.static(_TERMS-1))
    backward_ratio = -root_ratio/(one-root_ratio)
    root_moment = (_beta_fraction(half, p+one, backward_ratio)/p)/root_end
    total = zero
    if a > delta:
        ratio = delta/a
        pole = _root_pole_seed(a, delta, backward_ratio, p)/root_end
        for i in range(wp.static(_TERMS-1), -1, -1):
            total = argument*total+_D[i]*((log_end+half*(pole/root_near))/p)
            pole = ratio*(root_moment-pole)
            root_moment = (root_end+(p-half)*root_ratio*root_moment)/(p-one)
            p -= one
    else:
        ratio = a/delta
        root = wp.sqrt(root_ratio)
        first_pole = (two/root)*wp.atan2(root, root_end)
        if a > zero:
            root_a = wp.sqrt(a)
            first_pole -= (two*(root_a/root))*wp.atan2(root, root_a*root_end)
        moments = _poly_t()
        pole, alternating = scalar_t(0), scalar_t(1)
        for i in range(wp.static(_TERMS-1), -7, -1):
            if i >= 0:
                moments[i] = root_moment
            if i <= 0:
                pole += alternating*root_moment
                alternating *= -ratio
            root_moment = (root_end+(p-half)*root_ratio*root_moment)/(p-one)
            p -= one
        pole += alternating*first_pole
        power = scalar_t(1)
        for i in range(wp.static(_TERMS)):
            order = scalar_t(7.5)+scalar_t(i)
            total += (_D[i]*power)*((log_end+half*(pole/root_near))/order)
            power *= argument
            if i+1 < wp.static(_TERMS):
                pole = moments[i+1]-ratio*pole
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
def _rim_moments(poly: _rim_poly_t, terms: int, p0: scalar_t,
                 alpha: scalar_t, beta: scalar_t, numerator: bool) -> scalar_t:
    """Contract the polynomial with y^(p0-1) times an affine square root."""
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
    total, compensation = scalar_t(0), scalar_t(0)
    forward = alpha <= beta
    p = p0
    root_moment = zero
    if alpha > zero:
        if forward:
            if p == one:
                root_moment = two/(one+wp.sqrt(alpha))
            else:
                root_beta = wp.sqrt(beta)
                root_moment = (two/root_beta)*_asinh_ratio(root_beta, wp.sqrt(alpha))
                if p > one:
                    root_moment = (one-half*alpha*root_moment)/beta
        else:
            p += scalar_t(terms-1)
            root_moment = _beta_fraction(half, p+one, beta)/p
    for i in range(terms):
        j = wp.where(forward, i, terms-1-i)
        moment = root_moment
        if numerator:
            moment = (one+half*alpha*root_moment)/(p+half)
        elif alpha == zero:
            moment = one/(p-half)
        corrected = poly[j]*moment-compensation
        updated = total+corrected
        compensation = (updated-total)-corrected
        total = updated
        if forward:
            if alpha > zero:
                root_moment = (one-p*alpha*root_moment)/((p+half)*beta)
            p += one
        elif i+1 < terms:
            root_moment = (one-(p-half)*beta*root_moment)/((p-one)*alpha)
            p -= one
    return total


@wp.func
def _rim_log_panel(width: scalar_t, far_u: scalar_t, far_height2: scalar_t,
                   kappa: scalar_t, conic_gap: scalar_t, near_extent: scalar_t,
                   far_extent: scalar_t, c: scalar_t, sphere: bool) -> scalar_t:
    """Analytically contract a regular cap or low-u sphere interval at T>=3/8."""
    half, one = scalar_t(0.5), scalar_t(1)
    span = near_extent-far_extent
    upper = one-far_extent
    top_u = far_u-width*far_extent
    delta = width*span
    h = span/upper
    r = delta/top_u
    root = wp.sqrt(top_u+c*c)
    root_ratio = delta/(top_u+c*c)
    strength = (half*r)*(c/root)
    log_end = _asinh_ratio(c, wp.sqrt(top_u))
    if sphere:
        top_height2 = far_height2+width*far_extent
        root = wp.sqrt(top_height2)
        root_ratio = -delta/top_height2
        strength = (half*r)/root
        log_end = _asinh_ratio(root, wp.sqrt(top_u))

    # F=(1-h*y)^(13/2)*L(y), with (1-h*y)*F'=-13*h*F/2+C*Q.
    # Q=(1-h*y)^(15/2)/((1-r*y)*sqrt(1-root_ratio*y)).
    p1 = -(h+r+root_ratio)
    p2 = h*r+(h+r)*root_ratio
    p3 = -(h*r)*root_ratio
    h_power = scalar_t(7.5)*h
    a0 = r+half*root_ratio-h_power
    a1 = h_power*(r+root_ratio)-r*(h+root_ratio)-half*root_ratio*(h+r)
    a2 = -h_power*r*root_ratio+scalar_t(1.5)*h*r*root_ratio
    poly = _rim_poly_t()
    poly[0] = log_end
    f = log_end
    q1, q2, q3 = scalar_t(1), scalar_t(0), scalar_t(0)
    for i in range(1, wp.static(_PANEL_TERMS)):
        n = scalar_t(i)
        last = n-one
        f = ((h*(last-scalar_t(6.5)))*f+strength*q1)/n
        poly[i] = f
        q = ((a0-last*p1)*q1+(a1-(n-scalar_t(2))*p2)*q2
             +(a2-(n-scalar_t(3))*p3)*q3)/n
        q3 = q2
        q2 = q1
        q1 = q
    gap = conic_gap+kappa*far_extent
    conic_span = kappa*span
    edge = gap+conic_span
    upper2 = upper*upper
    weight = ((upper2*upper2)*upper2)*wp.sqrt(upper)
    return ((span*weight)/wp.sqrt(edge))*_rim_moments(
        poly, wp.static(_PANEL_TERMS), one, gap/edge, conic_span/edge, False)


@wp.func
def _rim_sphere(extent: scalar_t, width: scalar_t, far_height2: scalar_t,
                kappa: scalar_t, conic_gap: scalar_t) -> scalar_t:
    """Sphere through T=1 with the endpoint root ratio left in the moments."""
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    height_span = width*extent
    height2 = far_height2+height_span
    conic_span = kappa*extent
    edge = conic_gap+conic_span
    shifted = _poly_t()
    shifted[0] = _B[wp.static(_TERMS-1)]
    for j in range(wp.static(_TERMS-2), -1, -1):
        for n in range(wp.static(_TERMS-1)-j, 0, -1):
            shifted[n] = far_height2*shifted[n]+height_span*shifted[n-1]
        shifted[0] = _B[j]+far_height2*shifted[0]
    poly = _rim_poly_t()
    power = scalar_t(1)
    for i in range(wp.static(_RIM_DEGREE+1)):
        weighted = _RIM_POWER[i]*power
        for j in range(wp.static(_TERMS)):
            poly[i+j] += weighted*shifted[j]
        power *= extent
    scale = extent*wp.sqrt(height2/edge)
    if far_height2 > zero:
        return scale*_rim_moments(poly, wp.static(_RIM_TERMS), half,
                                  far_height2/height2, height_span/height2, True)
    return scale*_rim_moments(poly, wp.static(_RIM_TERMS), scalar_t(1.5),
                              conic_gap/edge, conic_span/edge, False)


@wp.func
def _extended_rim(a: scalar_t, upper: scalar_t, width: scalar_t, near_height2: scalar_t,
                  far_height2: scalar_t, kappa: scalar_t, conic_gap: scalar_t,
                  c: scalar_t, cap2: scalar_t) -> scalar_t:
    """Shared far-end evaluator for wide, tangent and whole rims."""
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    split = scalar_t(0.375)
    split_span = width*split
    sphere_extent = wp.clamp((cap2-far_height2)/width, zero, one)
    cap_end = one-sphere_extent
    # Keep a short cap prefix when rounding in 1-sphere_extent would lose it.
    cap_span = wp.clamp(near_height2-cap2, zero, width)
    if sphere_extent > half:
        cap_end = cap_span/width
    value = zero
    lower_cap = wp.min(cap_span, split_span)
    if lower_cap > zero:
        value = _direct_cap(a, width, kappa, c, cap2, lower_cap,
                            cap_end <= split and sphere_extent > zero)
    if cap_span < split_span:
        value += (_lower_sphere(a, width, near_height2, kappa, split_span)
                  - _lower_sphere(a, width, near_height2, kappa, cap_span))

    # The smooth sphere factor B uses u>=1/2. Below that point use the
    # logarithm directly, with the root at the sphere boundary outside the panel.
    smooth_extent = wp.min(scalar_t(0.25), sphere_extent)
    if upper > half:
        smooth_extent = wp.min(smooth_extent, (upper-half)/width)
    else:
        smooth_extent = zero
    for i in range(wp.static(len(_PANEL_EDGES_VALUES)-1)):
        near_extent, far_extent = one-_PANEL_EDGES[i], one-_PANEL_EDGES[i+1]
        cap_stop = wp.max(far_extent, sphere_extent)
        if cap_stop < near_extent:
            value += _rim_log_panel(width, upper, far_height2, kappa, conic_gap,
                                    near_extent, cap_stop, c, False)
        sphere_start = wp.min(near_extent, sphere_extent)
        sphere_stop = wp.max(far_extent, smooth_extent)
        if sphere_stop < sphere_start:
            value += _rim_log_panel(width, upper, far_height2, kappa, conic_gap,
                                    sphere_start, sphere_stop, c, True)
    if smooth_extent > zero:
        value += _rim_sphere(smooth_extent, width, far_height2, kappa, conic_gap)
    return upper*value


@wp.func
def capped_cylinder_k7_whole(a: scalar_t, far: scalar_t, span: scalar_t, near_height2: scalar_t,
                             far_height2: scalar_t, c: scalar_t) -> scalar_t:
    """Whole-rim seed with the transverse span supplied before endpoint rounding."""
    zero, one = scalar_t(0), scalar_t(1)
    cap = wp.min(c, one)
    if cap == zero:
        return zero
    upper = far*far
    if span == zero:
        beta = scalar_t(0.65807775800294008755)
        return (upper*beta)*_asinh_ratio(wp.min(cap, wp.sqrt(far_height2)), far)
    return _extended_rim(a, upper, span, near_height2, far_height2, one, zero, cap, cap*cap)


@wp.func
def capped_cylinder_k7(g: scalar_t, q: scalar_t, c: scalar_t) -> scalar_t:
    """K7 on an intersecting off-axis rim for a nonnegative cap height.

    g=(d-R)/H and q=H/(H+d+R). Geometry and height are in knot units.
    """
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    bad = scalar_t(wp.nan)
    near = wp.abs(g)
    if not (near <= one and zero < q and q < one and c >= zero and wp.isfinite(c)):
        return bad
    cap = wp.min(c, one)
    cap2 = cap*cap
    a = near*near
    remainder = one-near
    width = remainder*(one+near)
    if q > half:
        far = (one-q)/q
        far_offset = q+q-one
        gap = (one-q)-q*near
        if near > half:
            gap = q*remainder-far_offset
        if gap < zero:
            return bad
        if cap == zero:
            return zero
        far_height2 = (far_offset/q)/q
        span = (gap/q)*(far+near)
        return capped_cylinder_k7_whole(a, far, span, width, far_height2, cap)
    if cap == zero or near == one:
        return zero
    tangent = q == half
    kappa = one
    if not tangent:
        far_gap = (one-scalar_t(2)*q)+q*remainder
        kappa = ((width*q)*q)/(far_gap*(one-q*remainder))
        if kappa > _CONIC_LIMIT:
            conic_span = (width*q)*q
            conic_offset = one-(q+q)
            normalizer = conic_span+conic_offset
            return _extended_rim(a, one, width, width, zero, conic_span/normalizer,
                                 conic_offset/normalizer, cap, cap2)
    cut = width-cap2
    direct = cut > zero and cut+a > half*cap2
    lower = wp.max(zero, (half-a)/width)
    extent = one-lower
    prefix = zero
    short_sphere = False
    if direct:
        cap_end = cut/width
        if kappa*cap_end > _CONIC_LIMIT:
            return _extended_rim(a, one, width, width, zero, one, zero, cap, cap2)
        prefix = _direct_cap(a, width, kappa, cap, cap2, cut, True)
        if cap2 > half:
            # Use B only for 1-u <= 1/2. The lower sphere chart covers the rest.
            prefix += (_sphere_lower(a, width, kappa, half, half-a)
                       - _sphere_lower(a, width, kappa, one-cap2, cut))
        else:
            lower = cap_end
            extent = cap2/width
            short_sphere = extent <= scalar_t(0.0625)
    elif lower > zero:
        prefix = _sphere_lower(a, width, kappa, half, half-a)
    if short_sphere:
        value = prefix+_small_sphere(width, extent, cap2, kappa, tangent)
    else:
        value = prefix+_sphere_upper(width, lower, extent, kappa, tangent)
    if cut > zero and not direct:
        value -= _high_cap_deficit(a, width, kappa, cap, cap2, cut)
    if value < zero or not wp.isfinite(value):
        return bad
    return value
