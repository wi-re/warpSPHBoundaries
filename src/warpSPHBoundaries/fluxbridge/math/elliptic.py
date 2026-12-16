"""Real symmetric elliptic integrals for normalized wall endpoints."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


_DUPLICATION_LIMIT = 14 if scalar_t == wp.float32 else 22
_RELATIVE_SPREAD = 2.0**-5 if scalar_t == wp.float32 else 2.0**-10
_UNIT_ROUNDOFF = 2.0**-24 if scalar_t == wp.float32 else 2.0**-53
_RJ_LIMIT = 36 if scalar_t == wp.float32 else 48
_RJ_SMALL_CYLINDER = 2.0**(-26 if scalar_t == wp.float32 else -55)


@wp.func
def _duplication_done(x: scalar_t, y: scalar_t, z: scalar_t) -> bool:
    largest = wp.max(x, wp.max(y, z))
    smallest = wp.min(x, wp.min(y, z))
    return largest - smallest <= scalar_t(wp.static(_RELATIVE_SPREAD)) * largest


@wp.func
def _duplication_shift(root_x: scalar_t, root_y: scalar_t, root_z: scalar_t) -> scalar_t:
    return root_x * (root_y + root_z) + root_y * root_z


@wp.func
def _duplication_step(
    x: scalar_t, y: scalar_t, z: scalar_t,
) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t, scalar_t]:
    root_x = wp.sqrt(x)
    root_y = wp.sqrt(y)
    root_z = wp.sqrt(z)
    shift = _duplication_shift(root_x, root_y, root_z)
    shifted_z = z + shift
    return ((x + shift) * scalar_t(0.25), (y + shift) * scalar_t(0.25),
            shifted_z * scalar_t(0.25), root_z, shifted_z)


@wp.func
def _rd_rj_tail(e2: scalar_t, e3: scalar_t, e4: scalar_t, e5: scalar_t) -> scalar_t:
    return (scalar_t(1) - scalar_t(3) * e2 / scalar_t(14) + e3 / scalar_t(6)
            + scalar_t(9) * e2 * e2 / scalar_t(88) - scalar_t(3) * e4 / scalar_t(22)
            - scalar_t(9) * e2 * e3 / scalar_t(52) + scalar_t(3) * e5 / scalar_t(26))


@wp.func
def carlson_rf_tail(x: scalar_t, y: scalar_t, z: scalar_t) -> scalar_t:
    """RF(x,y,z) of duplicated arguments by the degree-five tail of Carlson (1995), (14)."""
    mean_f = (x + y + z) / scalar_t(3)
    dx = (mean_f - x) / mean_f
    dy = (mean_f - y) / mean_f
    dz = -dx - dy
    e2 = dx * dy - dz * dz
    e3 = dx * dy * dz
    tail_f = (scalar_t(1) - e2 / scalar_t(10) + e3 / scalar_t(14)
              + e2 * e2 / scalar_t(24) - scalar_t(3) * e2 * e3 / scalar_t(44))
    return tail_f / wp.sqrt(mean_f)


@wp.func
def _rf_weighted_rd(x: scalar_t, y: scalar_t, z: scalar_t,
                    weight: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Return RF(x,y,z) and weight*RD(x,y,z) with one duplication."""
    # The largest argument is initially 1, z > 0,
    # at most one argument is zero, and 0 <= weight <= z.
    scale = scalar_t(1)
    correction = scalar_t(0)
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        if _duplication_done(x, y, z):
            break
        x, y, z, root_z, shifted_z = _duplication_step(x, y, z)
        # Divide the prefactor first when the distinguished argument is tiny.
        correction += scale * ((weight / root_z) / shifted_z)
        scale *= scalar_t(0.25)

    # Degree-five tails of Carlson (1995), equations (14) and (41).
    mean_d = (x + y + scalar_t(3) * z) / scalar_t(5)
    dx = (mean_d - x) / mean_d
    dy = (mean_d - y) / mean_d
    dz = -(dx + dy) / scalar_t(3)
    xy = dx * dy
    zz = dz * dz
    e2 = xy - scalar_t(6) * zz
    e3 = (scalar_t(3) * xy - scalar_t(8) * zz) * dz
    e4 = scalar_t(3) * (xy - zz) * zz
    e5 = xy * zz * dz
    tail_d = _rd_rj_tail(e2, e3, e4, e5)
    rd = scalar_t(3) * correction + scale * (weight / mean_d) * tail_d / wp.sqrt(mean_d)
    return carlson_rf_tail(x, y, z), rd


@wp.func
def carlson_rf_rd(x: scalar_t, y: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Return RF(x,y,1), RD(x,y,1) for 0 <= x <= y <= 1."""
    if y == scalar_t(0):
        return scalar_t(wp.inf), scalar_t(wp.inf)
    return _rf_weighted_rd(x, y, scalar_t(1), scalar_t(1))


@wp.func
def legendre_fe(sine: scalar_t, x: scalar_t, y: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Return F,E for sine=sin(phi), x=cos(phi)^2, y=1-m*sin(phi)^2.

    The real endpoint has 0 <= phi <= pi/2 and 0 <= m <= 1.
    Supply the complementary arguments directly from geometry.
    """
    if y == scalar_t(0):
        return scalar_t(wp.inf), sine

    use_positive_form = y < scalar_t(0.5)
    second = wp.where(use_positive_form, scalar_t(1), y)
    distinguished = wp.where(use_positive_form, y, scalar_t(1))
    weight = wp.where(use_positive_form, y - x, scalar_t(1))
    rf, rd = _rf_weighted_rd(x, second, distinguished, weight)

    # DLMF 19.25.10, scaled to (x,y,1). All contributions to E are
    # nonnegative, including near the corner where RF and RD diverge.
    if use_positive_form:
        complement = weight / (scalar_t(1) - x)
        e = complement * rf + (scalar_t(1) - complement) * (rd / scalar_t(3) + wp.sqrt(x / y))
        return sine * rf, sine * e
    return sine * rf, sine * (rf - (scalar_t(1) - y) * rd / scalar_t(3))


@wp.func
def carlson_rc_roots(a: scalar_t, b: scalar_t) -> scalar_t:
    """R_C(a²,b²) for the circular reduction with 0 <= a <= b."""
    if b == scalar_t(0):
        return scalar_t(wp.inf)
    # In the RJ charts beta >= alpha. Treat a reversal from rounding as equality.
    if a >= b:
        return scalar_t(1) / b
    ratio = a / b
    d = wp.sqrt(((b - a) / b) * (scalar_t(1) + ratio))
    return (wp.atan2(d, ratio) / d) / b


@wp.func
def _rj_rest(x: scalar_t, y: scalar_t, z: scalar_t, p: scalar_t,
             weight: scalar_t, first: scalar_t) -> tuple[scalar_t, int]:
    """Finish weighted RJ after the first duplication, preserving x <= y <= z."""
    quarter = scalar_t(0.25)
    scale = quarter
    correction = first
    rounds = int(1)
    for _ in range(wp.static(_RJ_LIMIT - 1)):
        largest = wp.max(z, p)
        if largest - x <= scalar_t(wp.static(_RELATIVE_SPREAD)) * largest:
            break
        sx = wp.sqrt(x)
        sy = wp.sqrt(y)
        sz = wp.sqrt(z)
        shift = _duplication_shift(sx, sy, sz)
        shifted_p = p + shift
        alpha = p * (sx + sy + sz) + sx * sy * sz
        beta = wp.sqrt(p) * shifted_p
        correction += scale * (weight * carlson_rc_roots(alpha, beta))
        x = (x + shift) * quarter
        y = (y + shift) * quarter
        z = (z + shift) * quarter
        p = shifted_p * quarter
        scale *= quarter
        rounds += 1

    mean = (x + y + z + scalar_t(2) * p) / scalar_t(5)
    dx = (mean - x) / mean
    dy = (mean - y) / mean
    dz = (mean - z) / mean
    dp = -scalar_t(0.5) * (dx + dy + dz)
    pp = dp * dp
    xyz = dx * dy * dz
    e2 = dx * dy + (dx + dy) * dz - scalar_t(3) * pp
    e3 = xyz + dp * (scalar_t(2) * e2 + scalar_t(4) * pp)
    e4 = (scalar_t(2) * xyz + dp * (e2 + scalar_t(3) * pp)) * dp
    e5 = xyz * pp
    tail = _rd_rj_tail(e2, e3, e4, e5)
    return scalar_t(3) * correction + scale * (weight / mean) * (tail / wp.sqrt(mean)), rounds


@wp.func
def _rj_cylinder(q: scalar_t, r: scalar_t) -> tuple[scalar_t, int]:
    if q == scalar_t(0) or r == scalar_t(0):
        return scalar_t(wp.inf), int(0)
    if r <= scalar_t(wp.static(_RJ_SMALL_CYLINDER)):
        rf, _unused = carlson_rf_rd(scalar_t(0), q)
        return scalar_t(3) * (rf / wp.sqrt(r) - scalar_t(1.57079632679489661923)), int(0)

    # Keep r*q factored in the first roots, even when the product underflows.
    quarter = scalar_t(0.25)
    sz = wp.sqrt(r)
    sq = wp.sqrt(q)
    shift = r * sq
    shifted_p = scalar_t(1) + shift
    first = carlson_rc_roots(sz * (scalar_t(1) + sq), shifted_p)
    x1 = shift * quarter
    return _rj_rest(x1, (r * q + shift) * quarter, (r + shift) * quarter,
                    shifted_p * quarter, scalar_t(1), first)


@wp.func
def carlson_rj_cylinder(q: scalar_t, r: scalar_t) -> scalar_t:
    """R_J(0,r*q,r,1) for q=1-m and r=a/U in (0,1]."""
    value, _rounds = _rj_cylinder(q, r)
    return value


@wp.func
def _rj_cap(x: scalar_t, y: scalar_t, p: scalar_t) -> tuple[scalar_t, int]:
    if p == scalar_t(0):
        return scalar_t(wp.inf), int(0)
    sx = wp.sqrt(x)
    sy = wp.sqrt(y)
    sp = wp.sqrt(p)
    shift = _duplication_shift(sx, sy, scalar_t(1))
    # Divide both RC roots by sqrt(p)*sqrt(y) algebraically. Accumulate
    # p*RJ so that the first correction can use the bounded factor sp/sy.
    sp_sy = sp / sy
    alpha = sp_sy * (sx + sy + scalar_t(1)) + sx / sp
    beta = p / sy + sx / sy + scalar_t(1) + sx
    first = sp_sy * carlson_rc_roots(alpha, beta)
    quarter = scalar_t(0.25)
    weighted, rounds = _rj_rest((x + shift) * quarter, (y + shift) * quarter,
                                (scalar_t(1) + shift) * quarter, (p + shift) * quarter, p, first)
    return weighted / p, rounds


@wp.func
def carlson_rj_cap(x: scalar_t, y: scalar_t, p: scalar_t) -> scalar_t:
    """R_J(x,y,1,p) on the cap chart 0 <= x <= p <= y <= 1."""
    value, _rounds = _rj_cap(x, y, p)
    return value
