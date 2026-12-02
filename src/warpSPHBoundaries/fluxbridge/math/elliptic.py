"""Real symmetric elliptic integrals for normalized wall endpoints."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


_DUPLICATION_LIMIT = 14 if scalar_t == wp.float32 else 22
_RELATIVE_SPREAD = 2.0**-5 if scalar_t == wp.float32 else 2.0**-10


@wp.func
def _duplication_done(x: scalar_t, y: scalar_t, z: scalar_t) -> bool:
    largest = wp.max(y, z)
    return largest - x <= scalar_t(wp.static(_RELATIVE_SPREAD)) * largest


@wp.func
def _duplication_step(
    x: scalar_t, y: scalar_t, z: scalar_t,
) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t, scalar_t]:
    root_x = wp.sqrt(x)
    root_y = wp.sqrt(y)
    root_z = wp.sqrt(z)
    shift = root_x * (root_y + root_z) + root_y * root_z
    shifted_z = z + shift
    return ((x + shift) * scalar_t(0.25), (y + shift) * scalar_t(0.25),
            shifted_z * scalar_t(0.25), root_z, shifted_z)


@wp.func
def _rf_weighted_rd(x: scalar_t, y: scalar_t, z: scalar_t,
                    weight: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Return RF(x,y,z) and weight*RD(x,y,z) with one duplication."""
    # x is the smallest argument. The largest is initially 1, z > 0,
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
    mean_f = (x + y + z) / scalar_t(3)
    dx = (mean_f - x) / mean_f
    dy = (mean_f - y) / mean_f
    dz = -dx - dy
    e2 = dx * dy - dz * dz
    e3 = dx * dy * dz
    tail_f = (scalar_t(1) - e2 / scalar_t(10) + e3 / scalar_t(14)
              + e2 * e2 / scalar_t(24) - scalar_t(3) * e2 * e3 / scalar_t(44))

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
    tail_d = (scalar_t(1) - scalar_t(3) * e2 / scalar_t(14) + e3 / scalar_t(6)
              + scalar_t(9) * e2 * e2 / scalar_t(88) - scalar_t(3) * e4 / scalar_t(22)
              - scalar_t(9) * e2 * e3 / scalar_t(52) + scalar_t(3) * e5 / scalar_t(26))
    rd = scalar_t(3) * correction + scale * (weight / mean_d) * tail_d / wp.sqrt(mean_d)
    return tail_f / wp.sqrt(mean_f), rd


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
