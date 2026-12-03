"""Signed logarithmic period of a cylinder with a fixed cap and spherical knot."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .cylinder_appell import (
    _clipped_upper, _lower_log, _lower_smooth, _whole_upper, cylinder_appell_clipped, cylinder_appell_whole,
)
from .elementary import log1p


_CAP_DEGREE = 8 if scalar_t == wp.float32 else 17
_CAP_TAIL_BUDGET = 8.0*2.0**(-24 if scalar_t == wp.float32 else -53)


@wp.func
def _asinh_ratio(c: scalar_t, radius: scalar_t) -> scalar_t:
    one = scalar_t(1)
    if c <= radius:
        ratio = c/radius
        return log1p(ratio+(ratio*ratio)/(one+wp.sqrt(one+ratio*ratio)))
    ratio = radius/c
    return wp.log(c)-wp.log(radius)+log1p(wp.sqrt(one+ratio*ratio))


@wp.func
def _small_span_cap(cap: scalar_t, mid: scalar_t, radius: scalar_t, far_root: scalar_t,
                    angle: scalar_t) -> scalar_t:
    """Expand the cap logarithm directly on a short squared-radius interval."""
    half, one = scalar_t(0.5), scalar_t(1)
    root_sum, root_product = far_root-radius, -far_root*radius
    edge = wp.sqrt((scalar_t(2)*radius)*(far_root-radius))
    previous = angle
    moment = (half*root_sum)*angle-edge
    endpoint = radius*edge
    lambda_ = mid/(mid+cap*cap)
    binomial, coefficient = scalar_t(1), scalar_t(1)
    sign = scalar_t(1)
    correction = scalar_t(0)
    for i in range(1, wp.static(_CAP_DEGREE+1)):
        n = scalar_t(i)
        correction += (sign*coefficient/n)*moment
        following = (((n+half)*root_sum)*moment-(n*root_product)*previous-endpoint)/(n+one)
        previous = moment
        moment = following
        endpoint *= radius
        binomial *= lambda_*(one-half/n)
        coefficient += binomial
        sign = -sign
    return angle*_asinh_ratio(cap, wp.sqrt(mid))-(half*cap/wp.sqrt(mid+cap*cap))*correction


@wp.func
def _cap_panel(near_root: scalar_t, far_root: scalar_t, lower: scalar_t,
               upper: scalar_t, cap: scalar_t) -> scalar_t:
    """Conic integral of the centered smooth log on one half of the cap arc."""
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    mid = half*(lower+upper)
    scale = mid+cap
    radius = (half*(upper-lower))/scale
    left, right = (near_root-mid)/scale, (far_root-mid)/scale
    # The first bound controls the analytic tail, the other bounds the
    # amplification of errors in the conic moment recurrence.
    if radius > scalar_t(0.125) or wp.max(-left, right) > scalar_t(0.75):
        return scalar_t(wp.nan)
    radius2 = radius*radius
    radius4 = radius2*radius2
    radius9 = (radius4*radius4)*radius
    tail = scalar_t(5)*radius9
    if wp.static(scalar_t == wp.float64):
        tail = (scalar_t(6)*radius9)*radius9
    if tail > scalar_t(wp.static(_CAP_TAIL_BUDGET))*cap:
        return scalar_t(wp.nan)

    lo_near, lo_far = lower-near_root, far_root-lower
    hi_near, hi_far = upper-near_root, far_root-upper
    angle_lo = wp.atan2(wp.sqrt(lo_near), wp.sqrt(lo_far))
    angle_hi = wp.atan2(wp.sqrt(hi_near), wp.sqrt(hi_far))
    previous_moment = scalar_t(2)*(angle_hi-angle_lo)
    lo_cross = (wp.sqrt(lo_near)*wp.sqrt(lo_far))/scale
    hi_cross = (wp.sqrt(hi_near)*wp.sqrt(hi_far))/scale
    root_sum, root_product = left+right, left*right
    moment = (half*root_sum)*previous_moment-(hi_cross-lo_cross)
    edge_lo, edge_hi = -radius*lo_cross, radius*hi_cross

    plus_near, plus_far = mid+near_root, mid+far_root
    first, second = scale/plus_near, scale/plus_far
    p, q = first+second, first*second
    g_previous, g_older, g_oldest = scalar_t(1), scalar_t(0), scalar_t(0)
    f_previous, f_older, f_oldest = scalar_t(0), scalar_t(0), scalar_t(0)
    total = zero
    for i in range(1, wp.static(_CAP_DEGREE+1)):
        n = scalar_t(i)
        inverse = one/n
        # G=[(1+first*s)(1+second*s)]^(-1/2), F=G*log(1+s).
        g = -inverse*((n-half)*p*g_previous+(n-one)*q*g_older)
        f = inverse*(g_previous+p*g_older+q*g_oldest
                     -((n-one)*(p+one)+half*p)*f_previous
                     -((n-scalar_t(2))*(p+q)+half*p+q)*f_older
                     -(n-scalar_t(2))*q*f_oldest)
        following = (((n+half)*root_sum)*moment-(n*root_product)*previous_moment-(edge_hi-edge_lo))
        following /= n+one
        total += f*(mid*moment+scale*following)
        last_moment = moment
        moment = following
        previous_moment = last_moment
        edge_lo *= -radius
        edge_hi *= radius
        # Keep the previous orders live across Warp's dynamic loop updates.
        last_g = g_previous
        last_f = f_previous
        earlier_g = g_older
        earlier_f = f_older
        g_previous = g
        g_older = last_g
        g_oldest = earlier_g
        f_previous = f
        f_older = last_f
        f_oldest = earlier_f
    return scalar_t(2)*total/wp.sqrt(plus_near*plus_far)


@wp.func
def _saturated_log(a: scalar_t, ratio: scalar_t, far: scalar_t, clipped_fraction: scalar_t) -> scalar_t:
    if far >= scalar_t(1):
        if clipped_fraction == scalar_t(0):
            return scalar_t(wp.nan)
        log, _, _ = cylinder_appell_clipped(a, clipped_fraction)
        return log
    log, _, _ = cylinder_appell_whole(ratio*ratio, far*far)
    return log


@wp.func
def capped_cylinder_log(g: scalar_t, q: scalar_t, z: scalar_t) -> scalar_t:
    """One cap prefix per knot, in the bounded mixed chart or its exact limits.

    Inputs are g=(d-R)/H, q=H/(H+d+R) and z=c/H. NaN is an unresolved chart.
    """
    zero, half, one, two = scalar_t(0), scalar_t(0.5), scalar_t(1), scalar_t(2)
    bad = scalar_t(wp.nan)
    near = wp.abs(g)
    if not wp.isfinite(z) or not wp.isfinite(g) or not (q > zero and q <= one) or near > one:
        return bad
    far = (one-q)/q
    if far < near:
        return bad
    if z == zero or near == one:
        return zero
    sign = wp.where(z < zero, -one, one)
    cap = wp.abs(z)
    a = near*near
    remaining = (one-near)*(one+near)
    if far == near:
        if near == zero:
            return sign*scalar_t(wp.inf)
        cap = wp.min(cap, wp.sqrt(remaining))
        return sign*scalar_t(3.14159265358979323846)*_asinh_ratio(cap, near)

    span = (far-near)*(far+near)
    end = cap*cap
    clipped = far >= one
    ratio = near/far
    clipped_fraction = remaining/span
    if end >= remaining:
        return sign*_saturated_log(a, ratio, far, clipped_fraction)

    # Both the fixed-cap ring and the mixed arc use the same cap contraction.
    b = far*far
    sphere_span = (far-one)*(far+one)+end
    mixed = sphere_span > zero
    cap_span = wp.where(mixed, remaining-end, span)
    cap_radius2 = wp.where(mixed, one-end, b)
    sin_end = wp.sqrt(cap_span/span)
    far_gap = wp.max(sphere_span, zero)
    cos_end = wp.sqrt(far_gap/span)
    angle = two*wp.atan2(sin_end, cos_end)
    mid = a+half*cap_span
    radius = (half*cap_span)/mid
    far_root = (far_gap+half*cap_span)/mid
    high = mixed and end > half
    cap_part = zero
    if not high and radius <= scalar_t(0.140625) and far_root <= scalar_t(0.75):
        cap_part = _small_span_cap(cap, mid, radius, far_root, angle)
    else:
        t_near = wp.sqrt(a+end)
        t_far = wp.sqrt(b+end)
        t_limit = wp.where(mixed, one, t_far)
        t_mid = half*(t_near+t_limit)
        left = _cap_panel(t_near, t_far, t_near, t_mid, cap)
        right = _cap_panel(t_near, t_far, t_mid, t_limit, cap)
        if not wp.isfinite(left+right):
            return bad
        split_span = (t_mid-t_near)*(t_mid+t_near)
        split_angle = two*wp.atan2(wp.sqrt(split_span), wp.sqrt(wp.max(span-split_span, zero)))
        k = t_mid+cap
        normalize = two/k
        offset = (half*(t_limit-t_mid))/k
        constant = split_angle*log1p(-offset)+(angle-split_angle)*log1p(offset)
        smooth_cap = constant+left+right
        if high:
            # The cap replaces only u <= 1/2. Form the replacement with
            # the shared log(u) removed before subtracting the two pieces.
            lower_sphere, _, _ = _lower_smooth(a, cap_radius2, sin_end, cos_end, angle)
            full = _saturated_log(a, ratio, far, clipped_fraction)
            return sign*(full+(smooth_cap-(angle*wp.log(normalize)+lower_sphere)))

        base = _lower_log(cap_radius2*normalize*normalize, far*normalize, ratio, sin_end, cos_end, angle)
        cap_part = base+smooth_cap
        if cap_part <= zero or wp.abs(base)+wp.abs(constant)+wp.abs(left)+wp.abs(right) > two*cap_part:
            return bad

    if not mixed:
        return sign*cap_part
    if clipped:
        sphere_part, _, _ = _clipped_upper(clipped_fraction, remaining, end, cap_span)
    else:
        lo = (one-far)*(one+far)
        sphere_part, _, _ = _whole_upper(lo, span, end, cos_end, sin_end)
    value = cap_part+sphere_part
    if not wp.isfinite(value) or sphere_part < zero:
        return bad
    return sign*value
