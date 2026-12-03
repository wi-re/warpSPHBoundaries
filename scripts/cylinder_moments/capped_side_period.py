"""Internal Wendland2 side-flux contractions for a capped circular cylinder."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.factored import times_linear
from disc_moments.power_coefficients import carlson_coefficients, coeffs_t, radial_powers
from warpSPHBoundaries.fluxbridge.math.capped_cylinder_log import capped_cylinder_log
from warpSPHBoundaries.fluxbridge.math.elliptic import carlson_rj_cap


SIDE_GRADIENT = 0
SIDE_OCCUPANCY = 1
SIDE_LAPLACIAN = 2


@wp.func
def _contract(coefficients: coeffs_t, moments: coeffs_t, degree: int):
    result = scalar_t(0)
    for j in range(degree + 1):
        result += coefficients[j] * moments[j]
    return result


@wp.func
def _angular_moments(base: scalar_t, width: scalar_t, conic_width: scalar_t, root_base: scalar_t,
                     sign: scalar_t, elliptic: bool, pole_base: scalar_t, pole_end: scalar_t):
    """Integrate powers of x=base+sign*width*t² from t=0 to 1."""
    one = scalar_t(1)
    fraction = width / conic_width
    cosine2 = wp.max(scalar_t(0), (conic_width - width) / conic_width)
    sine = wp.sqrt(fraction)
    root_end = one
    ratio = one
    if elliptic:
        root_end = root_base + width
        ratio = root_base / root_end
    x = ratio * cosine2
    seeds = carlson_coefficients(x, one, ratio, 0, 4)
    binomial = one
    for j in range(1, 5):
        binomial *= scalar_t(2*j - 1) / scalar_t(2*j)
        seeds[j] /= binomial
    scale = scalar_t(2) * sine / wp.sqrt(root_end)
    moments = scale * radial_powers(seeds, base, sign * width, 4)
    # Return base times the pole integral. On the cap chart p can exceed
    # one. The existing RJ first-duplication identity also holds there.
    weighted_pole = scalar_t(0)
    if pole_base > scalar_t(0):
        shift = (ratio * (sign * width)) / pole_base
        p = (ratio * pole_end) / pole_base
        weighted_pole = scale * (seeds[0] - (shift / scalar_t(3)) * carlson_rj_cap(x, ratio, p))
    return moments, weighted_pole


@wp.func
def _axial_parts(profile: coeffs_t, a: scalar_t, height2: scalar_t, slope: scalar_t):
    """Coefficients of z*even(u) + z*r*odd(u) + log*L(u)."""
    one = scalar_t(1)
    z2 = coeffs_t()
    z2[0] = height2
    z2[1] = slope
    u = coeffs_t()
    u[0] = a
    u[1] = one
    r2 = u + z2
    u2 = times_linear(u, 1, a, one)
    even = profile[2] * (u + z2 / scalar_t(3))
    even[0] += profile[0]
    even += profile[4] * (
        u2 + (scalar_t(2) / scalar_t(3)) * times_linear(z2, 1, a, one)
        + times_linear(z2, 1, height2, slope) / scalar_t(5)
    )
    odd = profile[3] * (r2 / scalar_t(4) + (scalar_t(3) / scalar_t(8)) * u)
    odd[0] += profile[1] / scalar_t(2)
    odd += profile[5] * (
        times_linear(r2, 1, a + height2, one + slope) / scalar_t(6)
        + (scalar_t(5) / scalar_t(24)) * times_linear(r2, 1, a, one)
        + (scalar_t(5) / scalar_t(16)) * u2
    )
    return even, odd


@wp.func
def _log_modes(poly: coeffs_t, span: scalar_t):
    """Reduce poly to its conic mean and d(B*sqrt(D))/du times sqrt(D)."""
    residual = poly
    primitive = coeffs_t()
    for j in range(3, -1, -1):
        mode = -residual[j + 1] / scalar_t(j + 1)
        primitive[j] = mode
        residual[j] -= mode * (scalar_t(j + 1) - scalar_t(0.5)) * span
    return residual[0], primitive


@wp.func
def _divide_at_near_wall(poly: coeffs_t, degree: int, a: scalar_t):
    """Polynomial division by x+a, where x=u-a."""
    result = coeffs_t()
    diagonal = poly[degree]
    for k in range(degree-1, -1, -1):
        result[k] = diagonal
        diagonal = poly[k] - a * diagonal
    return result, diagonal

@wp.func
def _coincident_sphere(even_and_odd: coeffs_t, primitive: coeffs_t, a: scalar_t,
                       width: scalar_t, conic_width: scalar_t):
    """When b=1, cancel the shared sphere and far-rim root before contraction."""
    zero, one, half = scalar_t(0), scalar_t(1), scalar_t(0.5)
    # Integral from u=1-width to 1 of [A+B*(u-a)/(2u)] / sqrt(u-a).
    hi = wp.sqrt(conic_width)
    lo = wp.sqrt(wp.max(zero, conic_width - width))
    width_s = width / (hi + lo)
    endpoint_powers = coeffs_t()
    endpoint_powers[0] = scalar_t(2) * width_s
    # Average s^(2j) on [lo,hi] using the divided difference of s^(2j+1).
    high_power = one
    low_power = one
    average = one
    for j in range(1, 5):
        high_power *= hi * hi
        previous_low_power = low_power
        low_power *= lo * lo
        average = hi * hi * average + hi * lo * previous_low_power + low_power
        endpoint_powers[j] = (scalar_t(2) * width_s / scalar_t(2*j+1)) * average
    quotient, remainder = _divide_at_near_wall(primitive, 3, a)
    polynomials = even_and_odd + half * (primitive - a * quotient)
    value = _contract(polynomials, endpoint_powers, 3)
    if a > zero:
        near = wp.sqrt(a)
        value -= near * remainder * wp.atan2(near * width_s, a + hi * lo)
    return value


@wp.func
def _side_profile(operator: int):
    profile = coeffs_t()
    if operator == wp.static(SIDE_GRADIENT):
        profile[0] = scalar_t(1)
        profile[2] = scalar_t(-10)
        profile[3] = scalar_t(20)
        profile[4] = scalar_t(-15)
        profile[5] = scalar_t(4)
    elif operator == wp.static(SIDE_OCCUPANCY):
        profile[0] = scalar_t(13) / scalar_t(42)
        profile[2] = scalar_t(-2)
        profile[3] = scalar_t(10) / scalar_t(3)
        profile[4] = scalar_t(-15) / scalar_t(7)
        profile[5] = scalar_t(0.5)
    else:
        profile[0] = scalar_t(-20)
        profile[1] = scalar_t(60)
        profile[2] = scalar_t(-60)
        profile[3] = scalar_t(20)
    return profile


@wp.func
def side_prefix(radius: scalar_t, distance: scalar_t, height: scalar_t, operator: int):
    """Side flux from z=0 to height>=0 at unit support, without W normalization.

    R and d are positive. Gradient uses the query-gradient sign and its
    positive transverse component points toward the axis.
    """
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    signed_gap = distance - radius
    gap = wp.abs(signed_gap)
    if height <= zero or gap >= one:
        return zero
    far = radius + distance
    log_period = capped_cylinder_log(signed_gap, one/(one+far), height)
    if wp.isnan(log_period):
        return log_period
    a = gap * gap
    span = scalar_t(4) * radius * distance
    available = (one - gap) * (one + gap)
    capped_width = wp.min(span, wp.max(zero, available - height * height))
    sphere_width = wp.min(span, available) - capped_width
    profile = _side_profile(operator)
    weight0 = -scalar_t(2) * radius * signed_gap
    weight1 = one
    if operator == wp.static(SIDE_GRADIENT):
        weight0 = scalar_t(2) * radius
        weight1 = -one / distance
    log_cubic = (scalar_t(5) / scalar_t(16)) * profile[5]
    log_quadratic = (scalar_t(3) / scalar_t(8)) * profile[3]
    log_linear = half * profile[1]
    log_poly = coeffs_t()
    log_poly[0] = log_cubic
    log_poly = times_linear(log_poly, 0, a, one)
    log_poly[0] += log_quadratic
    log_poly = times_linear(log_poly, 1, a, one)
    log_poly[0] += log_linear
    log_poly = times_linear(log_poly, 2, a, one)
    log_poly = times_linear(log_poly, 3, weight0, weight1)
    mean, primitive = _log_modes(log_poly, span)
    value = mean * log_period

    conic = times_linear(times_linear(primitive, 3, zero, one), 4, span, -one)
    quotient, unused_remainder = _divide_at_near_wall(conic, 5, a)
    reduced = half * quotient
    # The numerator x(span-x)B(x) has zero constant coefficient, so the
    # residual is -a times the quotient's constant term.
    pole_tail = -reduced[0]
    if capped_width > zero:
        height2 = height * height
        even, odd = _axial_parts(profile, a, height2, zero)
        elementary, unused_pole = _angular_moments(zero, capped_width, span, one, one, False, zero, zero)
        elliptic, cap_pole = _angular_moments(
            zero, capped_width, span, a+height2, one, True, a, a+capped_width,
        )
        even = times_linear(even, 2, weight0, weight1)
        odd = times_linear(times_linear(odd, 2, weight0, weight1), 3, a+height2, one)
        value += height * (
            _contract(even, elementary, 3) + _contract(odd+reduced, elliptic, 4) + pole_tail*cap_pole
        )
    if sphere_width > zero:
        even, odd = _axial_parts(profile, a, available, -one)
        profile_on_sphere = times_linear(even + odd, 2, weight0, weight1)
        if far == one:
            value += _coincident_sphere(profile_on_sphere, primitive, a, sphere_width, available)
        else:
            extent = wp.min(span,available)
            upper = a + extent
            root_start = wp.abs((far-one)*(far+one))
            pole_base = wp.where(a > zero, upper, zero)
            elliptic, sphere_pole = _angular_moments(
                extent, sphere_width, extent, root_start, -one, True, pole_base, a+capped_width,
            )
            weighted = times_linear(profile_on_sphere, 3, available, -one)
            value += _contract(weighted + reduced, elliptic, 4) + ((a / upper) * pole_tail) * sphere_pole
    return value
