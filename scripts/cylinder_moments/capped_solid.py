"""Occupancy, transverse gradient and direct Laplacian of a filled cylinder in support units."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer
from cylinder_moments.capped_axis import CapTail, capped_axis_occupancy, radial_tail
from cylinder_moments.capped_volume import capped_support_volume
from cylinder_moments.coaxial import coaxial_constant_laplacian
from cylinder_moments.side_log_moments import side_algebraic_moments, side_log_moments
from warpSPHBoundaries.fluxbridge.discs.factored import times_linear
from disc_moments.power_coefficients import carlson_coefficients, coeffs_t
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t

GRADIENT = 0
OCCUPANCY = 1
LAPLACIAN = 2


@wp.func
def _profile(coeff: moments_t, degree: int, term: int):
    """Side profile in r powers, with index zero for r^-1. Cap tail in (1-r) powers."""
    one = scalar_t(1)
    compact = coeff
    volume = scalar_t(0)
    if term == wp.static(OCCUPANCY):
        # div(x Q)=W. Subtract Q(1) to remove the flux on the support sphere.
        following = scalar_t(0)
        for i in range(degree + 1):
            n = degree - i
            following = (coeff[n] + scalar_t(n + 1) * following) / scalar_t(n + 3)
            compact[n] = following
        volume = scalar_t(3) * compact[0]
        compact[0] = scalar_t(0)
    power = CapTail()
    for i in range(degree + 1):
        if i > 0:
            power = times_linear(power, i - 1, one, -one)
        power[0] += compact[degree - i]
    profile = CapTail()
    tail = CapTail()
    for n in range(degree + 1):
        if term == wp.static(LAPLACIAN):
            if n > 0:
                profile[n - 1] = scalar_t(n) * power[n]
            tail[n] = -coeff[n]
        else:
            profile[n + 1] = power[n]
    if term == wp.static(OCCUPANCY):
        tail = radial_tail(one, degree, compact, CapTail())
    return profile, tail, volume


@wp.func
def _axial(profile: CapTail, degree: int, a: scalar_t, width: scalar_t,
           r2: scalar_t, slope: scalar_t):
    """Axial primitive z E(T) + z*r O(T) + asinh(z/sqrt(u)) L(T)."""
    even, odd, log = coeffs_t(), coeffs_t(), coeffs_t()
    even[0] = profile[1]
    log[0] = profile[0]
    one = scalar_t(1)
    # I_n = (z*r^n + n*u*I_(n-2))/(n+1), with I_0=z and I_-1=asinh(z/sqrt(u)).
    for parity in range(2):
        axial, radial, logarithm = coeffs_t(), coeffs_t(), coeffs_t()
        radial[0] = one
        if parity == 0:
            axial[0] = one
        else:
            logarithm[0] = one
        for n in range(2 - parity, degree + 1, 2):
            order = n // 2
            if parity == 0 or n > 1:
                radial = times_linear(radial, order - 1, r2, slope)
            factor = scalar_t(n) / scalar_t(n + 1)
            axial = factor * times_linear(axial, wp.max(0, order - 1), a, width) + radial / scalar_t(n + 1)
            if parity == 0:
                even += profile[n + 1] * axial
            else:
                odd += profile[n + 1] * axial
                logarithm = factor * times_linear(logarithm, order, a, width)
                log += profile[n + 1] * logarithm
    return even, odd, log


@wp.func
def _algebraic_flux(r: scalar_t, d: scalar_t, c: scalar_t, profile: CapTail, degree: int, term: int,
                    cap_r: coeffs_t, sphere_z: coeffs_t):
    one = scalar_t(1)
    gap = d - r
    a = gap * gap
    available = (one - wp.abs(gap)) * (one + wp.abs(gap))
    span = scalar_t(4) * r * d
    width = wp.min(span, available)
    eta = wp.sqrt(width / span)
    cap = wp.clamp(available - c * c, scalar_t(0), width)
    v0, v1 = -gap * (scalar_t(2) * r * eta), width * eta
    if term == wp.static(GRADIENT):
        v0 = scalar_t(2) * r * eta
        v1 = -scalar_t(2) * (width / span) * v0
    value = scalar_t(0)
    if cap > scalar_t(0):
        even, odd, log = _axial(profile, degree, a, width, a + c * c, width)
        end = cap / width
        angular = carlson_coefficients((span - cap) / span, one, one, 0, 6)
        scale = scalar_t(2) * wp.sqrt(end) * c
        for j in range(7):
            angular[j] *= scale
            scale *= end * scalar_t(2 * j + 2) / scalar_t(2 * j + 1)
        odd_r2 = times_linear(odd, degree // 2, a + c * c, width)
        for j in range(degree // 2 + 1):
            value += even[j] * (v0 * angular[j] + v1 * angular[j + 1])
        for j in range(degree // 2 + 2):
            value += odd_r2[j] * (v0 * cap_r[j] + v1 * cap_r[j + 1])
    even, odd, log = _axial(profile, degree, a, width, one, scalar_t(0))
    for j in range(degree // 2 + 1):
        value += (even[j] + odd[j]) * (v0 * sphere_z[j] + v1 * sphere_z[j + 1])
    return value, log, v0, v1, a + width


@wp.func
def _prefix(r: scalar_t, d: scalar_t, c: scalar_t, profile: CapTail, degree: int, term: int):
    corrections, cap_r, sphere_z = side_algebraic_moments(r, d, c)
    logs = side_log_moments(r, d, c, corrections)
    value, log, v0, v1, upper = _algebraic_flux(r, d, c, profile, degree, term, cap_r, sphere_z)
    # K_j includes the factor U. Keep the two weight factors beside it for small U.
    for j in range((degree + 1) // 2 + 1):
        value += log[j] * ((v0 * logs[j] + v1 * logs[j + 1]) / upper)
    return value


@wp.func
def _side(r: scalar_t, d: scalar_t, lo: scalar_t, hi: scalar_t,
          profile: CapTail, degree: int, term: int):
    zero, one = scalar_t(0), scalar_t(1)
    gap = wp.abs(d - r)
    if gap >= one:
        return zero
    limit = wp.sqrt((one - gap) * (one + gap))
    if lo >= limit or hi <= -limit:
        return zero
    lower = wp.where(lo <= -limit, -one, lo)
    upper = wp.where(hi >= limit, one, hi)
    if lower == -upper:
        return scalar_t(2) * _prefix(r, d, upper, profile, degree, term)
    result = scalar_t(0)
    if upper != zero:
        result = wp.sign(upper) * _prefix(r, d, wp.abs(upper), profile, degree, term)
    if lower != zero:
        result -= wp.sign(lower) * _prefix(r, d, wp.abs(lower), profile, degree, term)
    return result


@wp.func
def _cap(r: scalar_t, d: scalar_t, z: scalar_t, degree: int, tail: CapTail):
    c = wp.abs(z)
    if c == scalar_t(0) or c >= scalar_t(1):
        return scalar_t(0)
    delta, gap, far_xy, near, far = _cap_geometry(r, d, c)
    value, unused_rf, unused_moments, unused_pole, unused_whole = _cap_layer(
        r, d, c, delta, gap, far_xy, near, far, scalar_t(1), degree, tail,
        scalar_t(0), CapTail(), scalar_t(0), False)
    return z * value


@wp.func
def capped_solid(r: scalar_t, d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, term: int):
    """One integral per call. Positive transverse gradient points toward the axis."""
    zero, one = scalar_t(0), scalar_t(1)
    if term != wp.static(GRADIENT) and term != wp.static(OCCUPANCY) and term != wp.static(LAPLACIAN):
        return scalar_t(wp.nan)
    if r <= zero or hi <= lo or hi <= -one or lo >= one or d - r >= one:
        return zero
    if d == zero or r - d >= one:
        active_radius = wp.min(one, r)
        if r - d >= one:
            active_radius = one
        if term == wp.static(OCCUPANCY):
            if active_radius == one and lo <= -one and hi >= one:
                return one
            return capped_axis_occupancy(active_radius, lo, hi, kernel)
        if term == wp.static(LAPLACIAN):
            return coaxial_constant_laplacian(active_radius, lo, hi, kernel)
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for i in range(layers.count):
        knot = layers.radii[i]
        if d - r >= knot or hi <= -knot or lo >= knot:
            continue
        # Each layer is evaluated in its own knot units.
        coeff = layers.coefficients[i]
        power = one
        for j in range(layers.degree + 1):
            coeff[j] *= power
            power *= knot
        profile, tail, volume = _profile(coeff, layers.degree, term)
        radius, distance, lower, upper = r / knot, d / knot, lo / knot, hi / knot
        degree = layers.degree
        if term == wp.static(LAPLACIAN):
            degree -= 2
        value = _side(radius, distance, lower, upper, profile, degree, term)
        scale = knot * knot
        if term != wp.static(GRADIENT):
            tail_degree = layers.degree
            if term == wp.static(OCCUPANCY):
                tail_degree += 2
                value += volume * capped_support_volume(radius, distance, lower, upper)
                scale *= knot
            else:
                scale = knot
            top = _cap(radius, distance, upper, tail_degree, tail)
            if lower == -upper:
                value += scalar_t(2) * top
            else:
                value += top - _cap(radius, distance, lower, tail_degree, tail)
        total += scale * value
    return eval_C_d(3, kernel) * total
