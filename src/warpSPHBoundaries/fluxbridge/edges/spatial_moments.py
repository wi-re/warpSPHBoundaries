"""Elementary compact edge shares in the query-centred unit-support chart.

The compact radial moments add to the occupied-direction moment at the query.
The first mass flux instead uses a regular potential and sums with the edge normal.
Spatial powers are in the edge tangent and outward-normal axes. The caller
supplies physical scaling and Core's kernel normalization.
"""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers, moments_t
from .line_moments import integrate_layer, inverse_radius_interval, signed_chord_angle
from .occupancy import directed_edge_chart
from ..types.geometry import vec2


@wp.struct
class LineInterval:
    d: scalar_t
    lo: scalar_t
    hi: scalar_t
    r0: scalar_t
    r1: scalar_t
    inverse: scalar_t
    signed_angle: scalar_t


@wp.func
def clipped_line(d: scalar_t, lo: scalar_t, hi: scalar_t, radius: scalar_t) -> LineInterval:
    line = LineInterval()
    line.d = d
    if wp.abs(d) < radius:
        chord = wp.sqrt((radius-wp.abs(d))*(radius+wp.abs(d)))
        line.lo = wp.max(lo, -chord)
        line.hi = wp.min(hi, chord)
        if line.hi > line.lo:
            line.r0 = wp.sqrt(d*d + line.lo*line.lo)
            line.r1 = wp.sqrt(d*d + line.hi*line.hi)
            if d != scalar_t(0):
                line.inverse = inverse_radius_interval(line.lo, line.hi, line.r0, line.r1, wp.abs(d))
                line.signed_angle = signed_chord_angle(d, line.lo, line.hi)
    return line


@wp.func
def radius_power(line: LineInterval, exponent: int) -> scalar_t:
    # Integral of r^exponent for nonzero height.
    even = exponent % 2 == 0
    power = int(0)
    value = line.hi-line.lo
    if not even:
        power = -1
        value = line.inverse
    elif exponent < 0:
        power = -2
        value = line.signed_angle / line.d
    d2 = line.d*line.d
    while power < exponent:
        power += 2
        boundary = line.hi*wp.pow(line.r1,scalar_t(power))-line.lo*wp.pow(line.r0,scalar_t(power))
        value = (boundary + scalar_t(power)*d2*value)/scalar_t(power+1)
    while power > exponent:
        boundary = line.hi*wp.pow(line.r1,scalar_t(power))-line.lo*wp.pow(line.r0,scalar_t(power))
        value = (scalar_t(power+1)*value-boundary)/(scalar_t(power)*d2)
        power -= 2
    return value


@wp.func
def line_monomial(line: LineInterval, tangent: int, exponent: int) -> scalar_t:
    # Expand s^(2k)=(r^2-d^2)^k. Odd powers retain s ds = r dr.
    k = tangent // 2
    total = scalar_t(0)
    factor = scalar_t(1)
    for j in range(k+1):
        power = exponent + 2*(k-j)
        if tangent % 2 == 0:
            term = radius_power(line, power)
        elif power == -2:
            term = wp.log(line.r1/line.r0)
        else:
            n = scalar_t(power+2)
            term = (wp.pow(line.r1,n)-wp.pow(line.r0,n))/n
        total += factor*term
        factor *= -line.d*line.d*scalar_t(k-j)/scalar_t(j+1)
    return total


@wp.func
def radial_coefficients(radius: scalar_t, degree: int, coeff: moments_t) -> moments_t:
    # Horner translation of the finite polynomial in R-r into powers of r.
    poly = moments_t()
    for step in range(degree+1):
        for offset in range(step):
            j = step-offset
            poly[j] = radius*poly[j]-poly[j-1]
        poly[0] = radius*poly[0]+coeff[degree-step]
    return poly


@wp.func
def compact_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                   tangent: int, normal: int, radial_shift: int,
                   constant: int, linear: int, quadratic: int) -> scalar_t:
    """Map each radial power r^j to (constant + linear*j + quadratic*j²) r^(j+radial_shift)."""
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    if d != scalar_t(0) and hi > lo:
        degree = tangent+normal
        for layer in range(layers.count):
            radius = layers.radii[layer]
            line = clipped_line(d, lo, hi, radius)
            if line.hi > line.lo:
                poly = radial_coefficients(radius,layers.degree,layers.coefficients[layer])
                angular = line_monomial(line,tangent,-degree-2)
                for j in range(layers.degree+1):
                    factor = constant + j*(linear + j*quadratic)
                    if factor != 0:
                        power = j+radial_shift
                        n = degree+2+power
                        total += scalar_t(factor)*poly[j]*(
                            line_monomial(line,tangent,power)-wp.pow(radius,scalar_t(n))*angular
                        )/scalar_t(n)
    return total*d*wp.pow(d,scalar_t(normal))


@wp.func
def mass_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    return compact_moment(d,lo,hi,kernel,t,n,0,1,0,0)


@wp.func
def gradient_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    return compact_moment(d,lo,hi,kernel,t,n,-2,0,-1,0)


@wp.func
def radial_second_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    return compact_moment(d,lo,hi,kernel,t,n,-2,0,-1,1)


# Integrating q*w(q) adds two powers to the maximum kernel degree of eleven.
potential_coefficients_t = wp.types.vector(length=14, dtype=scalar_t)


@wp.func
def first_mass_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """Scalar line integral of J(q) = -∫_q^1 v w(v) dv. Multiply by the outward normal."""
    if wp.abs(d) >= scalar_t(1) or hi <= lo:
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if wp.abs(d) < radius:
            coeff = potential_coefficients_t()
            for k in range(layers.degree + 1):
                weight = layers.coefficients[layer, k]
                coeff[k+1] -= radius * weight / scalar_t(k+1)
                coeff[k+2] += weight / scalar_t(k+2)
            total += integrate_layer(d*d, lo, hi, radius, layers.degree+2, coeff)
    return total


@wp.func
def segment_first_mass_flux(query: vec2, a: vec2, b: vec2, support: scalar_t,
                           kernel: wp.int32) -> vec2:
    d, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    return first_mass_flux(d, lo, hi, kernel) * vec2(tangent[1], -tangent[0])
