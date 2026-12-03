"""The three real Appell weights of a complete physical cylinder half-arc."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from . import _cylinder_appell_coefficients as coeff
from .dilogarithm import _imaginary_factor, dilog_imag
from .elementary import log1p
from .elliptic import _rf_weighted_rd


_FP32 = scalar_t == wp.float32
_TERMS = 11 if _FP32 else 21
_poly_t = wp.types.vector(length=_TERMS, dtype=scalar_t)
_A = wp.constant(_poly_t(*(coeff.A_32 if _FP32 else coeff.A_64)))
_B = wp.constant(_poly_t(*(coeff.B_32 if _FP32 else coeff.B_64)))
_C = wp.constant(_poly_t(*(coeff.C_32 if _FP32 else coeff.C_64)))
_P = wp.constant(_poly_t(*(coeff.P_32 if _FP32 else coeff.P_64)))
_D = wp.constant(_poly_t(*(coeff.D_32 if _FP32 else coeff.D_64)))
_UPPER_TERMS = 14 if _FP32 else 29
_upper_poly_t = wp.types.vector(length=_UPPER_TERMS, dtype=scalar_t)
_UPPER_D = wp.constant(_upper_poly_t(*(coeff.UPPER_D_32 if _FP32 else coeff.UPPER_D_64)))
_conic_inverse_t = wp.types.vector(length=2 * _TERMS, dtype=scalar_t)
_CONIC_INV = wp.constant(_conic_inverse_t(*(1.0 / (2*j+1) for j in range(2 * _TERMS))))
_BETA_SEED_TERMS = 13 if _FP32 else 24
_beta_seed_t = wp.types.vector(length=_BETA_SEED_TERMS, dtype=scalar_t)
_BETA_SEED = wp.constant(_beta_seed_t(*(coeff.BETA_SEED_32 if _FP32 else coeff.BETA_SEED_64)))
_BETA_NEXT = wp.constant(_beta_seed_t(*(coeff.BETA_NEXT_32 if _FP32 else coeff.BETA_NEXT_64)))
_beta_moment_t = wp.types.vector(length=_TERMS+1, dtype=scalar_t)
_beta_complete_values = coeff.BETA_COMPLETE_32 if _FP32 else coeff.BETA_COMPLETE_64
_BETA_COMPLETE = wp.constant(_beta_moment_t(*_beta_complete_values))
_BETA_SHIFT = wp.constant(_poly_t(*(coeff.BETA_SHIFT_32 if _FP32 else coeff.BETA_SHIFT_64)))
_beta_boundary_t = wp.types.vector(length=_TERMS-1, dtype=scalar_t)
_BETA_BOUNDARY = wp.constant(_beta_boundary_t(*(
    1.0/((2*k+1)*_beta_complete_values[k-1]) for k in range(1, _TERMS)
)))
_BACKWARD_LIMIT = 0.625
_PI_HALF = 1.57079632679489661923


@wp.func
def _affine_square_root_seeds(sine: scalar_t, cosine: scalar_t, radius2: scalar_t,
                             ratio: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Integrals of 1/sqrt(t), sqrt(t) through affine t starting at ratio*radius2."""
    root = wp.sqrt(radius2)
    if ratio == scalar_t(0):
        # Exact side limit for the finite seed, with 1-cos(theta) rationalized.
        return scalar_t(wp.inf), scalar_t(2) * root * (sine / (scalar_t(1) + cosine))
    first = (ratio * cosine) * cosine
    rf, rd = _rf_weighted_rd(first, scalar_t(1), ratio, ratio)
    twice_sine = scalar_t(2) * sine
    direct = twice_sine * root * (ratio * rf + (scalar_t(1) - ratio) * rd / scalar_t(3))
    return (twice_sine / root) * rf, direct


@wp.func
def _lower_smooth(a: scalar_t, end: scalar_t, sine: scalar_t, cosine: scalar_t,
                  phi: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    """Analytically integrate P(t), A(t), and t*A(t) against the conic measure."""
    z = sine * sine
    p, v0, v1 = scalar_t(0), scalar_t(0), scalar_t(0)
    if z <= scalar_t(0.5):
        # With t=a+(end-a)*v² the conic factor is D(z*v²).
        # Integrate the product of the two fixed polynomials exactly.
        power_z = scalar_t(1)
        for j in range(wp.static(_TERMS)):
            j2 = scalar_t(2*j+1)
            moment = scalar_t(1) / j2
            power_end = end
            weight = _D[j] * power_z
            part_p, part_0, part_1 = scalar_t(0), scalar_t(0), scalar_t(0)
            for k in range(wp.static(_TERMS)):
                k2 = scalar_t(2*k+2)
                numerator = power_end + (k2*a)*moment
                if wp.static(_FP32):
                    following = numerator/(k2+j2)
                else:
                    following = numerator*_CONIC_INV[k+j+1]
                part_p += _P[k] * moment
                part_0 += _A[k] * moment
                part_1 += _A[k] * following
                moment = following
                power_end *= end
            p += weight * part_p
            v0 += weight * part_0
            v1 += weight * part_1
            power_z *= z
        scale = scalar_t(2) * sine
        return scale*p, scale*v0, scale*v1

    # Here the extrapolated root b is at most 2*end-a, so both roots
    # of the conic recurrence are bounded by one.
    b = a + (end-a) / z
    span = b-a
    bound = span * sine * cosine
    previous, moment = scalar_t(0), phi
    for k in range(wp.static(_TERMS)):
        kd = scalar_t(k)
        following = ((kd+scalar_t(0.5))*(a+b)*moment - (kd*a*b)*previous - bound) / (kd+scalar_t(1))
        p += _P[k]*moment
        v0 += _A[k]*moment
        v1 += _A[k]*following
        previous = moment
        moment = following
        bound *= end
    return p, v0, v1


@wp.func
def _lower_log(end: scalar_t, root_b: scalar_t, root_ratio: scalar_t, sine: scalar_t,
               cosine: scalar_t, phi: scalar_t) -> scalar_t:
    eta = (scalar_t(1)-root_ratio)/(scalar_t(1)+root_ratio)
    real_z = eta*(scalar_t(1)-scalar_t(2)*sine*sine)
    imag_z = scalar_t(2)*eta*sine*cosine
    if real_z > scalar_t(0.5):
        # Euler reflection combines log|1-z| with the leading endpoint
        # logarithm exactly, before either large logarithm is rounded.
        log_eta = log1p(scalar_t(2)*root_ratio/(scalar_t(1)-root_ratio))
        gap_x = scalar_t(2)*root_ratio/(scalar_t(1)+root_ratio) + scalar_t(2)*eta*sine*sine
        angle = wp.atan2(imag_z, gap_x)
        return phi*(scalar_t(0.69314718055994530942)-scalar_t(0.5)*wp.log(end)
                    + _imaginary_factor(log_eta,phi*phi))-log_eta*angle
    return phi*(scalar_t(1.38629436111989061883)-wp.log(root_b)-log1p(root_ratio))+dilog_imag(real_z,imag_z)


@wp.func
def _lower(a: scalar_t, end: scalar_t, root_b: scalar_t, root_ratio: scalar_t,
           ratio: scalar_t, sine: scalar_t, cosine: scalar_t,
           include_log: bool) -> tuple[scalar_t, scalar_t, scalar_t]:
    phi = scalar_t(2) * wp.atan2(sine, cosine)
    inv, direct = _affine_square_root_seeds(sine, cosine, end, ratio)
    log_part = scalar_t(0)
    if include_log:
        log_part = _lower_log(end,root_b,root_ratio,sine,cosine,phi)
    regular_log, regular_0, regular_1 = _lower_smooth(a, end, sine, cosine, phi)
    return log_part + regular_log, scalar_t(wp.static(_PI_HALF))*inv - regular_0, scalar_t(wp.static(_PI_HALF))*direct - regular_1


@wp.func
def _upper_moments(alpha: scalar_t, beta: scalar_t, end: scalar_t, bound: scalar_t,
                   alpha_previous: scalar_t, moment: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    log, angle0, angle1 = scalar_t(0), scalar_t(0), scalar_t(0)
    for k in range(wp.static(_TERMS)):
        kd = scalar_t(k)
        following = ((kd+scalar_t(0.5))*alpha_previous + (kd+scalar_t(1))*beta*moment - bound) / (kd+scalar_t(1.5))
        log += _B[k]*moment
        angle0 += _C[k]*moment
        angle1 += _C[k]*(moment-following)
        alpha_previous = alpha*moment
        moment = following
        bound *= end
    return log, angle0, angle1


@wp.func
def _upper_seed_moments(x: scalar_t, w: scalar_t, comp: scalar_t,
                        root: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    # The half-angle substitution puts the two Gauss seed arguments in [-1,0].
    sum_root = scalar_t(1)+root
    argument = (scalar_t(1)-root)/sum_root
    first = _BETA_SEED[wp.static(_BETA_SEED_TERMS-1)]
    second = _BETA_NEXT[wp.static(_BETA_SEED_TERMS-1)]
    for j in range(wp.static(_BETA_SEED_TERMS-2), -1, -1):
        first = _BETA_SEED[wp.static(j)] + argument*first
        second = _BETA_NEXT[wp.static(j)] + argument*second
    first = first * scalar_t(wp.static(2.0/(_TERMS+0.5))) / sum_root
    second = second * scalar_t(wp.static(2.0/(_TERMS+1.5))) / sum_root
    sqrt_w = wp.sqrt(w)
    low = (wp.atan2(sqrt_w, root)-sqrt_w*root)/(w*sqrt_w)
    current, following, reference = scalar_t(0), scalar_t(0), scalar_t(0)
    factor, boundary = scalar_t(1), root
    for j in range(wp.static(_UPPER_TERMS)):
        weight = _UPPER_D[wp.static(j)]*factor
        current += weight*first
        following += weight*second
        reference += weight*low
        degree = scalar_t(wp.static(j+0.5))
        first = (degree*first+boundary)*scalar_t(wp.static(1.0/(_TERMS+j+1)))
        second = (degree*second+boundary)*scalar_t(wp.static(1.0/(_TERMS+j+2)))
        low = (degree*low+boundary)*scalar_t(wp.static(1.0/(j+2)))
        boundary *= comp
        factor *= x
    return current, following, reference


@wp.func
def _clipped_upper_beta(x: scalar_t, y: scalar_t, end: scalar_t,
                        remaining: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    # Normalize the cubic moments by their endpoint powers and complete
    # beta values. The resulting recurrence is a near-convex blend.
    comp = remaining/y
    w = scalar_t(1)-comp
    root = wp.sqrt(comp)
    first, second, reference = _upper_seed_moments(x, w, comp, root)
    current = first/_BETA_COMPLETE[wp.static(_TERMS-1)]
    following = second/_BETA_COMPLETE[wp.static(_TERMS)]
    next_moment = second
    reciprocal = scalar_t(1)/(scalar_t(1)-x)
    ratio = x*reciprocal
    blend = w*(scalar_t(1)-comp*ratio)
    c = (w*w)*ratio
    boundary = (scalar_t(2)*root)*wp.sqrt(scalar_t(1)-x*comp)*reciprocal
    log, angle0, angle1 = scalar_t(0), scalar_t(0), scalar_t(0)
    sens_log, sens_0, sens_1 = scalar_t(0), scalar_t(0), scalar_t(0)
    # When the alternating mode can grow, normalize against the low-order
    # seed. A response with opposite signs has growing magnitude in this range.
    sense = scalar_t(1)
    alternating = w*ratio > scalar_t(1)
    next_sense = -sense
    next_response = _BETA_COMPLETE[wp.static(_TERMS)]*next_sense
    moment, response = scalar_t(0), scalar_t(0)
    for k in range(wp.static(_TERMS-1), -1, -1):
        beta = _BETA_COMPLETE[wp.static(k)]
        moment = beta*current
        log = end*log + _B[wp.static(k)]*moment
        angle0 = end*angle0 + _C[wp.static(k)]*moment
        angle1 = end*angle1 + _C[wp.static(k)]*(moment-end*next_moment)
        response = beta*sense
        sens_log = end*sens_log + _B[wp.static(k)]*response
        sens_0 = end*sens_0 + _C[wp.static(k)]*response
        sens_1 = end*sens_1 + _C[wp.static(k)]*(response-end*next_response)
        if wp.static(k > 0):
            change = _BETA_SHIFT[wp.static(k)]*following + (following-current)
            edge = boundary*_BETA_BOUNDARY[wp.static(k-1)]
            current, following = blend*current+c*change+edge, current
            next_moment = moment
            response_change = _BETA_SHIFT[wp.static(k)]*next_sense + (next_sense-sense)
            sense, next_sense = blend*sense+c*response_change, sense
            next_response = response
    correction = wp.where(alternating, reference-moment, scalar_t(0))/wp.where(alternating, response, scalar_t(1))
    log += correction*sens_log
    angle0 += correction*sens_0
    angle1 += correction*sens_1
    scale = (wp.sqrt(x)*wp.sqrt(y))*w*wp.sqrt(w)
    return scale*log, scale*angle0, scale*angle1


@wp.func
def _clipped_upper(x: scalar_t, y: scalar_t, end: scalar_t,
                   remaining: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    if x <= scalar_t(wp.static(_BACKWARD_LIMIT)):
        return _clipped_upper_beta(x, y, end, remaining)
    root_remaining = wp.sqrt(remaining)
    h = y*((scalar_t(1)-x)/x)
    alpha = y*h
    bound = wp.sqrt(end) * root_remaining * wp.sqrt(h+end)
    base, alpha_previous = scalar_t(0), scalar_t(0)
    if h == scalar_t(0):
        base = scalar_t(2)*(end/(wp.sqrt(y)+root_remaining))
    else:
        ratio = h/(h+end)
        comp = remaining/y
        sin2 = scalar_t(1)-comp
        sine = wp.sqrt(sin2)
        rf, rd = _rf_weighted_rd(ratio*comp, scalar_t(1), ratio, ratio)
        scale = (scalar_t(2)*y)*sine/wp.sqrt(h+end)
        base = scale*sin2*(rd/scalar_t(3))
        alpha_previous = (scale*h)*rf
    return _upper_moments(alpha, y-h, end, bound, alpha_previous, base)


@wp.func
def _whole_upper(lo: scalar_t, width: scalar_t, hi: scalar_t, sine: scalar_t,
                 cosine: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    inv, base = _affine_square_root_seeds(sine, cosine, hi, lo/hi)
    top = lo+width
    alpha = -lo*top
    alpha_previous = scalar_t(0)
    if lo > scalar_t(0):
        alpha_previous = alpha*inv
    bound = wp.sqrt(hi)*width*sine*cosine
    return _upper_moments(alpha, lo+top, hi, bound, alpha_previous, base)


@wp.func
def cylinder_appell_clipped(a: scalar_t, x: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    """L, H*T0, T1/H for a=(d-R)²/H² and x=(H²-(d-R)²)/(4*d*R)."""
    zero = scalar_t(0)
    if a == scalar_t(1) or x == zero:
        return zero, zero, zero
    y = scalar_t(1)-a
    # Resolve the distance to the split even when 1-a rounds to 1/2.
    remaining = wp.max(scalar_t(0.5)-a, zero)
    log, angle0, angle1 = _clipped_upper(x, y, wp.min(y, scalar_t(0.5)), remaining)
    if a < scalar_t(0.5):
        forward = remaining/y
        sqrt_x = wp.sqrt(x)
        scale = wp.sqrt(a*x+y)
        ratio = wp.sqrt(a)*sqrt_x/scale
        sine = wp.sqrt(forward)*sqrt_x
        cosine = wp.sqrt(scalar_t(1)-x*forward)
        l, a0, a1 = _lower(a, scalar_t(0.5), scale/sqrt_x, ratio, scalar_t(2)*a, sine, cosine,
                           x < scalar_t(1))
        log, angle0, angle1 = log+l, angle0+a0, angle1+a1
    if x == scalar_t(1):
        eta = y/((scalar_t(1)+wp.sqrt(a))*(scalar_t(1)+wp.sqrt(a)))
        log = scalar_t(4)*dilog_imag(zero, wp.sqrt(eta))
    return log, angle0, angle1


@wp.func
def cylinder_appell_whole(lam: scalar_t, q: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    """L, H*T0, T1/H for lam=(d-R)²/(d+R)² and q=(d+R)²/H²."""
    zero, one = scalar_t(0), scalar_t(1)
    if q == zero:
        return scalar_t(wp.inf), scalar_t(wp.inf), zero
    if lam == one:
        root_q = wp.sqrt(q)
        h = wp.sqrt(one-q)
        angle = wp.atan2(h,root_q)
        pi = scalar_t(2)*scalar_t(wp.static(_PI_HALF))
        return pi*(log1p(h)-scalar_t(0.5)*wp.log(q)), pi*angle/root_q, pi*root_q*angle

    a = lam*q
    width = q*(one-lam)
    split_gap = width+(scalar_t(0.5)-q)
    log, angle0, angle1 = zero, zero, zero
    if split_gap > zero:
        end = wp.min(q,scalar_t(0.5))
        ratio = lam
        z = one
        cosine = zero
        if q > scalar_t(0.5):
            ratio = scalar_t(2)*a
            z = split_gap/width
            cosine = wp.sqrt((q-scalar_t(0.5))/width)
        log, angle0, angle1 = _lower(a, end, wp.sqrt(q), wp.sqrt(lam), ratio, wp.sqrt(z), cosine, q < one)
    if q > scalar_t(0.5):
        lo = one-q
        top = lo+width
        hi = wp.min(top,scalar_t(0.5))
        full = split_gap <= zero
        sine, cosine = one, zero
        if not full:
            sine = wp.sqrt((q-scalar_t(0.5))/width)
            cosine = wp.sqrt(split_gap/width)
        l, a0, a1 = _whole_upper(lo, width, hi, sine, cosine)
        log, angle0, angle1 = log+l, angle0+a0, angle1+a1
    if q == one:
        root_a = wp.sqrt(lam)
        eta = (one-lam)/((one+root_a)*(one+root_a))
        log = scalar_t(4)*dilog_imag(zero, wp.sqrt(eta))
    return log, angle0, angle1
