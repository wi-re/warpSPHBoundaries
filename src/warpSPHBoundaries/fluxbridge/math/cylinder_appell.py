"""The three real Appell weights of a complete physical cylinder half-arc."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from . import _cylinder_appell_coefficients as coeff
from .dilogarithm import _imaginary_factor, dilog_imag
from .elliptic import _rf_weighted_rd


_FP32 = scalar_t == wp.float32
_TERMS = 11 if _FP32 else 21
_poly_t = wp.types.vector(length=_TERMS, dtype=scalar_t)
_A = wp.constant(_poly_t(*(coeff.A_32 if _FP32 else coeff.A_64)))
_B = wp.constant(_poly_t(*(coeff.B_32 if _FP32 else coeff.B_64)))
_C = wp.constant(_poly_t(*(coeff.C_32 if _FP32 else coeff.C_64)))
_P = wp.constant(_poly_t(*(coeff.P_32 if _FP32 else coeff.P_64)))
_D = wp.constant(_poly_t(*(coeff.D_32 if _FP32 else coeff.D_64)))
_UPPER_TERMS = 14 if _FP32 else 26
_upper_poly_t = wp.types.vector(length=_UPPER_TERMS, dtype=scalar_t)
_UPPER_D = wp.constant(_upper_poly_t(*(coeff.UPPER_D_32 if _FP32 else coeff.UPPER_D_64)))
_beta_inverse_t = wp.types.vector(length=_TERMS + _UPPER_TERMS, dtype=scalar_t)
_BETA_INV = wp.constant(_beta_inverse_t(*(1.0 / (j+2) for j in range(_TERMS + _UPPER_TERMS))))
_conic_inverse_t = wp.types.vector(length=2 * _TERMS, dtype=scalar_t)
_CONIC_INV = wp.constant(_conic_inverse_t(*(1.0 / (2*j+1) for j in range(2 * _TERMS))))
_PI_HALF = 1.57079632679489661923


@wp.func
def _log_plus(t: scalar_t) -> scalar_t:
    rounded = scalar_t(1) + t
    if rounded == scalar_t(1):
        return t
    return wp.log(rounded) * (t / (rounded - scalar_t(1)))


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
        log_eta = _log_plus(scalar_t(2)*root_ratio/(scalar_t(1)-root_ratio))
        gap_x = scalar_t(2)*root_ratio/(scalar_t(1)+root_ratio) + scalar_t(2)*eta*sine*sine
        angle = wp.atan2(imag_z, gap_x)
        return phi*(scalar_t(0.69314718055994530942)-scalar_t(0.5)*wp.log(end)
                    + _imaginary_factor(log_eta,phi*phi))-log_eta*angle
    return phi*(scalar_t(1.38629436111989061883)-wp.log(root_b)-_log_plus(root_ratio))+dilog_imag(real_z,imag_z)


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
def _clipped_upper_beta(x: scalar_t, y: scalar_t, end: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    # w=(1-t)/y. Expand D(x*(1-w)), whose argument never exceeds 5/8,
    # then integrate products of powers of w and (1-w) analytically.
    w = end/y
    comp = (y-end)/y
    root = wp.sqrt(w) * wp.sqrt(comp)
    base = wp.atan2(wp.sqrt(w), wp.sqrt(comp)) - root
    boundary = w * root
    y_power = scalar_t(1)
    log, angle0, angle1 = scalar_t(0), scalar_t(0), scalar_t(0)
    previous = scalar_t(0)
    previous_coeff = scalar_t(0)
    for k in range(wp.static(_TERMS + 1)):
        ka = scalar_t(k)+scalar_t(2)
        following_base = ((ka-scalar_t(0.5))*base-boundary)/ka
        moment = base
        boundary_j = boundary
        x_power = scalar_t(1)
        total = scalar_t(0)
        for j in range(wp.static(_UPPER_TERMS)):
            term = _UPPER_D[j]*x_power
            total += term*moment
            ja = scalar_t(j)
            numerator = (ja+scalar_t(0.5))*moment + boundary_j
            if wp.static(_FP32):
                moment = numerator/(ka+ja)
            else:
                moment = numerator*_BETA_INV[k+j]
            boundary_j *= comp
            x_power *= x
        weighted = y_power * total
        angle1 += previous_coeff*(previous-weighted)
        if k < wp.static(_TERMS):
            log += _B[k]*weighted
            angle0 += _C[k]*weighted
            previous_coeff = _C[k]
        previous = weighted
        base = following_base
        boundary *= w
        y_power *= y
    scale = wp.sqrt(x)*wp.sqrt(y)
    return scale*log, scale*angle0, scale*angle1


@wp.func
def _clipped_upper(x: scalar_t, y: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    end = wp.min(y, scalar_t(0.5))
    if x <= scalar_t(0.625):
        return _clipped_upper_beta(x, y, end)
    root_remaining = wp.sqrt(y-end)
    h = y*((scalar_t(1)-x)/x)
    alpha = y*h
    bound = wp.sqrt(end) * root_remaining * wp.sqrt(h+end)
    base, alpha_previous = scalar_t(0), scalar_t(0)
    if h == scalar_t(0):
        base = scalar_t(2)*(end/(wp.sqrt(y)+root_remaining))
    else:
        ratio = h/(h+end)
        sin2 = end/y
        sine = wp.sqrt(sin2)
        rf, rd = _rf_weighted_rd(ratio*((y-end)/y), scalar_t(1), ratio, ratio)
        scale = (scalar_t(2)*y)*sine/wp.sqrt(h+end)
        base = scale*sin2*(rd/scalar_t(3))
        alpha_previous = (scale*h)*rf
    return _upper_moments(alpha, y-h, end, bound, alpha_previous, base)


@wp.func
def cylinder_appell_clipped(a: scalar_t, x: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    """L, H*T0, T1/H for a=(d-R)²/H² and x=(H²-(d-R)²)/(4*d*R)."""
    zero = scalar_t(0)
    if a == scalar_t(1) or x == zero:
        return zero, zero, zero
    y = scalar_t(1)-a
    log, angle0, angle1 = _clipped_upper(x,y)
    if a < scalar_t(0.5):
        forward = (scalar_t(0.5)-a)/y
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
        return pi*(_log_plus(h)-scalar_t(0.5)*wp.log(q)), pi*angle/root_q, pi*root_q*angle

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
        inv, base = _affine_square_root_seeds(sine, cosine, hi, lo/hi)
        alpha = -lo*top
        alpha_previous = zero
        if lo > zero:
            alpha_previous = alpha*inv
        bound = wp.sqrt(hi) * width * sine * cosine
        l, a0, a1 = _upper_moments(alpha, lo+top, hi, bound, alpha_previous, base)
        log, angle0, angle1 = log+l, angle0+a0, angle1+a1
    if q == one:
        root_a = wp.sqrt(lam)
        eta = (one-lam)/((one+root_a)*(one+root_a))
        log = scalar_t(4)*dilog_imag(zero, wp.sqrt(eta))
    return log, angle0, angle1
