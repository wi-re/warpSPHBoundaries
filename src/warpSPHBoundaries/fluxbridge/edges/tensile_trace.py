"""Wendland C2/C4 fifth-power line trace in support coordinates.

Use the archived Bernstein/Pearson reduction for the unweighted gradient.
Only two Gauss moments seed the degree-41 recurrence. All other moments
follow by finite algebra at Core precision.
"""

import math
from typing import Any

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.hypergeometric import hyp2f1
from ..types.geometry import vec2
from .occupancy import directed_edge_chart


# Ordinary coefficients of (1-r)^30 (1+6r+35r²/3)^5 would cancel near the rim.
# Instead multiply the *homogeneous* Bernstein coefficients on [d,R].
_degree = 41  # r w(r)^5, including the radial Jacobian
_coeff = wp.types.vector(length=22, dtype=scalar_t)
_moments = wp.types.vector(length=42, dtype=scalar_t)
_inv_binomial = wp.constant(_moments([1 / math.comb(_degree, i) for i in range(42)]))


def beta_weights(degree):
    moments = wp.types.vector(length=degree+1, dtype=scalar_t)
    return wp.constant(moments([
        math.comb(degree, i) * math.exp(math.lgamma(i+.5) + math.lgamma(degree+1-i)
                                         - math.lgamma(degree+1.5))
        for i in range(degree+1)]))


_beta = beta_weights(_degree)
_weight_vector = wp.types.vector(length=Any, dtype=scalar_t)


@wp.func
def chord_weights(kappa: scalar_t, z: scalar_t, beta: _weight_vector, degree: int):
    # Integral of B_i^N(t) / sqrt(t*(kappa+z*t)), z=1-kappa.
    one = scalar_t(1)
    half = scalar_t(.5)
    n = scalar_t(degree)
    center = int(0)
    weights = type(beta)()
    if kappa == scalar_t(0):
        # The i=0 coefficient of r w^5 vanishes on the centre line.
        for i in range(1, degree+1):
            weights[i] = one / scalar_t(i)
        return weights
    if kappa < one / scalar_t(16):
        # H_j = integral (1-t)^j / sqrt(t*(kappa+z*t)). Advance
        # H_j and D_j=H_{j-1}-H_j from the elementary logarithm.
        root = wp.sqrt(z)
        h = scalar_t(2) * wp.log((one + root) / wp.sqrt(kappa)) / root
        delta = (one - half*kappa*h) / z
        for j in range(1, degree):
            h -= delta
            delta = (scalar_t(j)*delta - half*kappa*h) / (scalar_t(j+1)*z)
        weights[0] = h - delta
        weights[1] = n * delta
    else:
        center = wp.max(0, int(wp.ceil((kappa*(n-half)-one)/(one+kappa))))
        for j in range(2):
            i = center + j
            weights[i] = beta[i] * hyp2f1(half, scalar_t(degree+1-i), (n+scalar_t(1.5)), z)
    for j in range(center):
        i = center - j - 1
        a = kappa*scalar_t(degree-i)*(scalar_t(i)+half)
        b = scalar_t(i+1)*(scalar_t(i+1)+kappa*(scalar_t(i)-n+half))
        weights[i] = (scalar_t((i+1)*(i+2))*weights[i+2] - b*weights[i+1]) / a
    for i in range(center, degree-1):
        a = kappa*scalar_t(degree-i)*(scalar_t(i)+half)
        b = scalar_t(i+1)*(scalar_t(i+1)+kappa*(scalar_t(i)-n+half))
        weights[i+2] = (a*weights[i] + b*weights[i+1]) / scalar_t((i+1)*(i+2))
    return weights


@wp.func
def _prefix(d: scalar_t, s: scalar_t, rim_gap: scalar_t, c2: bool) -> scalar_t:
    # r=d+(R-d)t, ds=(s/(R+d)) r dt / sqrt(t*(kappa+z*t)).
    if s == scalar_t(0):
        return scalar_t(0)
    one = scalar_t(1)
    radius = wp.sqrt(d*d+s*s)
    ratio = s/(radius+d)
    weights = chord_weights(scalar_t(2)*d/(radius+d), ratio*ratio, _beta, 41)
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
    # with (t + (1-t))^10 to use the same degree-41 Gauss moments.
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


_tail_weights = wp.types.vector(length=83, dtype=scalar_t)
_quartic = wp.types.vector(length=5, dtype=scalar_t)
_v3 = wp.types.vector(length=3, dtype=scalar_t)


@wp.func
def _tail_piece(d: scalar_t, lo: scalar_t, hi: scalar_t, gap0: scalar_t, gap1: scalar_t, c2: bool) -> scalar_t:
    # Euler coordinate x=r+s. With x=x0*(1+e*t), both r and (1-r)
    # are quadratics divided by D=1+e*t, ds=e*r/D dt. Integrate the
    # resulting Bernstein polynomial of degree 82 against D^-42.
    one, two = scalar_t(1), scalar_t(2)
    r0, r1 = wp.sqrt(d*d+lo*lo), wp.sqrt(d*d+hi*hi)
    x0 = r0+lo
    e = (hi-lo)*(one+(hi+lo)/(r0+r1))/x0
    right = one+e
    bend = x0*e*e/scalar_t(4)
    rad = _v3(r0, r0+x0*e/two, r1*right)
    gap = _v3(gap0, (gap0+gap1*right)/two+bend, gap1*right)
    den = _v3(one, one+e/two, right)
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
    # Euler beta integral and Gauss's quadratic transformation at the
    # middle pair. All outward Pearson updates have positive multipliers.
    weights = _tail_weights()
    z = e/(two+e)
    for j in range(2):
        a = scalar_t(41+j)
        weights[40+j] = (wp.pow(one+e/two, -a)/scalar_t(83)
                         * hyp2f1(a/two,(a+one)/two,scalar_t(42.5),z*z))
    for i in range(40,81):
        m = e*scalar_t(i-40)+scalar_t(2*i-80)
        weights[i+2] = (scalar_t(82-i)*weights[i]+m*weights[i+1])/(scalar_t(i+2)*right)
    for j in range(40):
        i = 39-j
        m = e*scalar_t(i-40)+scalar_t(2*i-80)
        weights[i] = (scalar_t(i+2)*right*weights[i+2]-m*weights[i+1])/scalar_t(82-i)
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
        for i in range(n-1):
            weights[i] = (p[0]*scalar_t((n-i)*(n-i-1))*weights[i]
                          +p[1]*scalar_t(2*(i+1)*(n-i-1))*weights[i+1]
                          +p[2]*scalar_t((i+1)*(i+2))*weights[i+2])/scalar_t(n*(n-1))
    for k in range(5):
        n = 20-4*k
        norm = scalar_t(n*(n-1)*(n-2)*(n-3))
        for i in range(n-3):
            total = scalar_t(0)
            for j in range(5):
                coeff = scalar_t(1)
                for b in range(j):
                    coeff *= scalar_t(i+j-b)
                for b in range(4-j):
                    coeff *= scalar_t(n-i-j-b)
                total += q[j]*coeff/norm*weights[i+j]
            weights[i] = total
    scale = wp.pow(gscale,scalar_t(10) if c2 else scalar_t(15))
    return (weights[0]*scale)*scale*e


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
    u = (chord-wp.abs(lo))*(chord+wp.abs(lo))/(one+wp.sqrt(d*d+lo*lo))
    v = (chord-wp.abs(hi))*(chord+wp.abs(hi))/(one+wp.sqrt(d*d+hi*hi))
    normal = vec2(tangent[1], -tangent[0])
    if lo*hi > scalar_t(0):
        a0, a1 = wp.min(wp.abs(lo),wp.abs(hi)), wp.max(wp.abs(lo),wp.abs(hi))
        g0, g1 = wp.max(u,v), wp.min(u,v)
        x0 = wp.sqrt(d*d+a0*a0)+a0
        x1 = wp.sqrt(d*d+a1*a1)+a1
        # In a short interval two centre-line primitives can agree to
        # machine precision. Integrate the interval itself in that chart.
        if x1 <= scalar_t(4)*x0:
            # Keep each Gauss argument (e/(2+e))² below 0.06,
            # within the shared finite Gauss evaluator's convergence bound.
            if x1 > scalar_t(1.6)*x0:
                stretch = wp.pow(x1/x0, one/scalar_t(3))
                xa, xb = x0*stretch, x1/stretch
                sa = (xa-d)*(xa+d)/(scalar_t(2)*xa)
                sb = (xb-d)*(xb+d)/(scalar_t(2)*xb)
                ga = (chord-sa)*(chord+sa)/(one+wp.sqrt(d*d+sa*sa))
                gb = (chord-sb)*(chord+sb)/(one+wp.sqrt(d*d+sb*sb))
                return normal*(_tail_piece(d,a0,sa,g0,ga,c2)+_tail_piece(d,sa,sb,ga,gb,c2)
                               +_tail_piece(d,sb,a1,gb,g1,c2))
            return normal*_tail_piece(d,a0,a1,g0,g1,c2)
    left = _prefix(d, wp.abs(lo), u, c2)
    right = left
    if wp.abs(lo) != wp.abs(hi):
        right = _prefix(d, wp.abs(hi), v, c2)
    return normal * (wp.sign(hi)*right - wp.sign(lo)*left)
