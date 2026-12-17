"""Wendland C2/C4 fifth-power line trace in support coordinates.

Contract the positive Bernstein factors on the clipped Euler interval,
or combine endpoint primitives from the foot when its ratio exceeds 32.
The two central Euler moments use fixed Stieltjes fractions. Long
prefixes start at the elementary logarithm. See the bounds in
docs/derivations/triangle-polygon-moments.md.
"""

import math
from fractions import Fraction

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2
from .occupancy import directed_edge_chart


# Ordinary coefficients of (1-r)^30 (1+6r+35r²/3)^5 would cancel near the rim.
# Instead multiply the *homogeneous* Bernstein coefficients on [d,R].
_degree = 41  # r w(r)^5, including the radial Jacobian
_coeff = wp.types.vector(length=22, dtype=scalar_t)
_moments = wp.types.vector(length=42, dtype=scalar_t)
_inv_binomial = wp.constant(_moments([1 / math.comb(_degree, i) for i in range(42)]))


# x1/x0 <= 32 gives v = (rho-1)^2/(4 rho) < 1, rho = sqrt(x1/x0).
_EULER_RATIO = 32
_fraction = wp.types.vector(length=12, dtype=scalar_t)


def _stieltjes_coefficients(j):
    """Extract the fixed S-fraction of the beta-product moments exactly."""
    series = [Fraction(1)]
    for n in range(12):
        series.append(series[-1] * Fraction(1+2*n, 2*(1+j+n))
                      * Fraction(1+4*j+2*n, 85+2*j+2*n))
    coefficients = []
    while len(series) > 1:
        # G = 1/(1 - alpha * t * H), so G * H = (G - 1)/(alpha * t).
        alpha = series[1]
        coefficients.append(float(alpha))
        quotient = [Fraction(1)]
        for n in range(1, len(series)-1):
            quotient.append(series[n+1]/alpha - sum(quotient[i]*series[n-i] for i in range(n)))
        series = quotient
    return wp.constant(_fraction(coefficients))


_center = _stieltjes_coefficients(0)
_adjacent = _stieltjes_coefficients(1)


@wp.func
def _chord_weights(kappa: scalar_t, z: scalar_t) -> _moments:
    # Integral of B_i^41(t) / sqrt(t*(kappa+z*t)), z=1-kappa.
    one, half = scalar_t(1), scalar_t(.5)
    weights = _moments()
    if kappa == scalar_t(0):
        # The i=0 coefficient of r w^5 vanishes on the centre line.
        for i in range(1, 42):
            weights[i] = one / scalar_t(i)
        return weights
    # H_j = integral (1-t)^j / sqrt(t*(kappa+z*t)). Advance
    # H_j and D_j=H_{j-1}-H_j from the elementary logarithm.
    root = wp.sqrt(z)
    h = scalar_t(2) * wp.log((one + root) / wp.sqrt(kappa)) / root
    delta = (one - half*kappa*h) / z
    for j in range(1, 41):
        h -= delta
        delta = (scalar_t(j)*delta - half*kappa*h) / (scalar_t(j+1)*z)
    weights[0] = h - delta
    weights[1] = scalar_t(41) * delta
    for i in range(40):
        a = kappa*scalar_t(41-i)*(scalar_t(i)+half)
        b = scalar_t(i+1)*(scalar_t(i+1)+kappa*(scalar_t(i)-scalar_t(40.5)))
        weights[i+2] = (a*weights[i] + b*weights[i+1]) / scalar_t((i+1)*(i+2))
    return weights


@wp.func
def _log_prefix(d: scalar_t, s: scalar_t, radius: scalar_t, rim_gap: scalar_t, c2: bool) -> scalar_t:
    # r=d+(R-d)t, ds=(s/(R+d)) r dt / sqrt(t*(kappa+z*t)).
    one = scalar_t(1)
    ratio = s/(radius+d)
    weights = _chord_weights(scalar_t(2)*d/(radius+d), ratio*ratio)
    c = scalar_t(0) if c2 else scalar_t(35)/scalar_t(3)
    linear = scalar_t(4) if c2 else scalar_t(6)
    q0 = one + d*(linear+c*d)
    q1 = scalar_t(2)*(one+(linear/scalar_t(2))*(d+radius)+c*d*radius)
    q2 = one + radius*(linear+c*radius)
    p = _coeff()
    p[0] = d
    p[1] = radius
    for k in range(5):
        for j in range(2*k+4):
            i = 2*k+3-j
            v = q0*p[i]
            if i > 0:
                v += q1*p[i-1]
            if i > 1:
                v += q2*p[i-2]
            p[i] = v
    # C2 has ten fewer deficit factors. Elevate its residual polynomial
    # with (t + (1-t))^10 to use the same degree-41 chord moments.
    power = 20 if c2 else 30
    if c2:
        for k in range(10):
            for j in range(12+k):
                i = 12+k-j
                p[i] += p[i-1]
    # (1-r)^power on [d,R]. Its Bernstein coefficients are pure products
    # of the two endpoint deficits. On a full half-chord only j=0 lives.
    total = scalar_t(0)
    outer = wp.pow(one-d, scalar_t(power//2))
    factor = outer
    step = rim_gap / (one-d)
    for j in range(power+1):
        contraction = scalar_t(0)
        for i in range(42-power):
            contraction += p[i]*(_inv_binomial[i+j]*weights[i+j])
        total += factor*contraction
        if rim_gap == scalar_t(0):
            break
        factor *= step*scalar_t(power-j)/scalar_t(j+1)
    return (ratio*total)*outer


_euler_weights = wp.types.vector(length=83, dtype=scalar_t)
_quartic = wp.types.vector(length=5, dtype=scalar_t)
_v3 = wp.types.vector(length=3, dtype=scalar_t)


@wp.func
def _euler_trace(width: scalar_t, x0: scalar_t, x1: scalar_t, r0: scalar_t, r1: scalar_t,
                 gap0: scalar_t, gap1: scalar_t, c2: bool) -> scalar_t:
    # Euler coordinate x=r+s. With x=x0*(1+e*t), both r and (1-r)
    # are quadratics divided by D=1+e*t, ds=e*r/D dt. Integrate the
    # resulting Bernstein polynomial of degree 82 against D^-42.
    one, two = scalar_t(1), scalar_t(2)
    # x1-x0 = (s1-s0)(x0+x1)/(r0+r1) has no cancellation on either side.
    e = width*((x0+x1)/(r0+r1))/x0
    right = one+e
    rho = wp.sqrt(right)
    bend = x0*e*e/scalar_t(4)
    # Scale the i-th Bernstein coefficient by rho^-i and the i-th moment
    # by rho^i. Each quadratic factor then ends at its values at x0 and x1,
    # and no moment underflows for the large e of a long interval.
    rad = _v3(r0, (r0+x0*e/two)/rho, r1)
    gap = _v3(gap0, ((gap0+gap1*right)/two+bend)/rho, gap1)
    den = _v3(one, (one+e/two)/rho, one)
    gscale = wp.max(gap[0], wp.max(gap[1], gap[2]))
    if gscale == scalar_t(0):
        return scalar_t(0)
    gap /= gscale
    # Homogeneous coefficients of the quadratic factor, scaled by D².
    linear = scalar_t(4) if c2 else scalar_t(6)
    quadratic = scalar_t(0) if c2 else scalar_t(35)/scalar_t(3)
    q = _quartic()
    for i in range(3):
        for j in range(3):
            multiplicity = scalar_t((1+int(i==1))*(1+int(j==1)))
            q[i+j] += multiplicity*(den[i]*den[j]+linear*rad[i]*den[j]
                                     +quadratic*rad[i]*rad[j])
    # The quadratic and Pfaff transformations give a common scale and
    # two Stieltjes fractions. All their denominators are at least one.
    weights = _euler_weights()
    v = (rho-one)*(rho-one)/(scalar_t(4)*rho)
    center, adjacent = scalar_t(1), scalar_t(1)
    for j in range(wp.static(12)):
        center = one/(one + v*_center[11-j]*center)
        adjacent = one/(one + v*_adjacent[11-j]*adjacent)
    common = wp.pow(one+v, scalar_t(-41.5))/(scalar_t(83)*rho)
    weights[40] = common*(one + v*(scalar_t(3)/scalar_t(170))*adjacent)
    weights[41] = common*center
    # Pearson multiplier (i-40)(2+e), divided by rho for the scaled moments.
    step = rho+one/rho
    for i in range(40,81):
        weights[i+2] = (scalar_t(82-i)*weights[i]+scalar_t(i-40)*step*weights[i+1])/scalar_t(i+2)
    for j in range(40):
        i = 39-j
        weights[i] = (scalar_t(i+2)*weights[i+2]+scalar_t(40-i)*step*weights[i+1])/scalar_t(82-i)
    # Contract the radial Jacobian, the deficit factors and the five quartics.
    # Rescale the deficit first to avoid losing small rim contributions.
    for k in range(31):
        n = 82-2*k
        p = gap
        if k==0:
            p = rad
        elif c2 and k > 20:
            # Elevate by (D/D)^10 in the rational chart.
            p = den
        inv_norm = one/scalar_t(n*(n-1))
        left, middle, far = p[0]*inv_norm, p[1]*(two*inv_norm), p[2]*inv_norm
        for i in range(n-1):
            weights[i] = (left*scalar_t((n-i)*(n-i-1))*weights[i]
                          +middle*scalar_t((i+1)*(n-i-1))*weights[i+1]
                          +far*scalar_t((i+1)*(i+2))*weights[i+2])
    for k in range(5):
        n = 20-4*k
        scaled_q = q*(one/scalar_t(n*(n-1)*(n-2)*(n-3)))
        for i in range(n-3):
            total = scalar_t(0)
            for j in range(5):
                coeff = scalar_t(1)
                for b in range(j):
                    coeff *= scalar_t(i+j-b)
                for b in range(4-j):
                    coeff *= scalar_t(n-i-j-b)
                total += scaled_q[j]*coeff*weights[i+j]
            weights[i] = total
    scale = wp.pow(gscale,scalar_t(10) if c2 else scalar_t(15))
    return (weights[0]*scale)*scale*e


@wp.func
def _prefix(d: scalar_t, s: scalar_t, radius: scalar_t, gap: scalar_t, c2: bool) -> scalar_t:
    if s == scalar_t(0):
        return scalar_t(0)
    if radius+s <= scalar_t(_EULER_RATIO)*d:
        return _euler_trace(s, d, radius+s, d, radius, scalar_t(1)-d, gap, c2)
    return _log_prefix(d, s, radius, gap, c2)


@wp.func
def tensile_edge_flux(query: vec2, a: vec2, b: vec2, support: scalar_t, c2: bool) -> vec2:
    height, lower, upper, tangent = directed_edge_chart(query, a, b, support)
    d = wp.abs(height)
    one = scalar_t(1)
    if d >= one or lower >= upper:
        return vec2(scalar_t(0))
    chord = wp.sqrt((one-d)*(one+d))
    lo, hi = wp.max(-chord, lower), wp.min(chord, upper)
    if lo >= hi:
        return vec2(scalar_t(0))
    normal = vec2(tangent[1], -tangent[0])
    # The trace is even in s. Reflect an interval on the negative side.
    if hi <= scalar_t(0):
        lo, hi = -hi, -lo
    r0, r1 = wp.sqrt(d*d+lo*lo), wp.sqrt(d*d+hi*hi)
    u = (chord-wp.abs(lo))*(chord+wp.abs(lo))/(one+r0)
    v = (chord-hi)*(chord+hi)/(one+r1)
    x0 = r0+lo
    if lo < scalar_t(0):
        x0 = d*(d/(r0-lo))
    x1 = r1+hi
    if x1 <= scalar_t(_EULER_RATIO)*x0:
        return normal*_euler_trace(hi-lo, x0, x1, r0, r1, u, v, c2)
    left = _prefix(d, wp.abs(lo), r0, u, c2)
    right = left
    if wp.abs(lo) != hi:
        right = _prefix(d, hi, r1, v, c2)
    return normal * (right - wp.sign(lo)*left)
