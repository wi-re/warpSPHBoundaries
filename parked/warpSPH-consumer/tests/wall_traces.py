"""Closed-form wall references for solver tests. All inputs are physical lengths."""
from functools import lru_cache

import mpmath as mp

from warpSPHBoundaries.kernels import kernel as profile, ppow


@lru_cache(maxsize=None)
def _pieces(kernel, power):
    return [(lo, hi, ppow(coefficients, power))
            for lo, hi, coefficients in profile(kernel).pieces]


def _rational(value):
    return mp.mpf(value.numerator) / value.denominator


def _primitive(s, z, degree):
    """Primitives of (s² + z²)^(k/2), k=0..degree, from Maple 10."""
    radius = mp.hypot(s, z)
    moments = [s]
    if degree:
        tail = z*z*mp.asinh(s/abs(z)) if z else 0
        moments.append((s*radius + tail)/2)
    for k in range(2, degree + 1):
        moments.append((s*radius**k + k*z*z*moments[k-2])/(k+1))
    return moments


@lru_cache(maxsize=8192)
def edge_trace(distance, left, right, support, kernel='w2', power=1, normal_derivative=False):
    """Integral of W^power (or its normal derivative) along a straight face.

    Tangent endpoints are relative to the query's projection onto the face.
    Signed distance is face minus query along the outward normal.
    """
    if right <= left or abs(distance) >= support:
        return 0.
    with mp.workdps(50):
        h = mp.mpf(support)
        z = mp.mpf(distance)/h
        total = 0
        for lo, hi, coeffs in _pieces(kernel, power):
            # Difference of two clipped intervals gives the radial shell.
            for knot, sign in ((hi, 1), (lo, -1)):
                radius = _rational(knot)
                if abs(z) >= radius:
                    continue
                chord = mp.sqrt(radius**2 - z*z)
                a = max(mp.mpf(left)/h, -chord)
                b = min(mp.mpf(right)/h, chord)
                if a >= b:
                    continue
                A = _primitive(a, z, len(coeffs)-1)
                B = _primitive(b, z, len(coeffs)-1)
                if normal_derivative:
                    # The Wendland and cubic profiles have zero linear coefficient
                    # at the origin. A cubic outer piece can have a linear term.
                    for n, c in enumerate(coeffs[1:], 1):
                        if c and z:
                            moment = (mp.asinh(b/abs(z))-mp.asinh(a/abs(z))
                                      if n == 1 else B[n-2]-A[n-2])
                            total += sign*_rational(c)*n*z*moment/h
                else:
                    total += sign*mp.fsum(_rational(c)*(v-u) for c,u,v in zip(coeffs,A,B))
        return float(h*total/(mp.pi*h*h)**power)


@lru_cache(maxsize=1024)
def half_plane_occupancy(distance, support, kernel):
    """Dimensionless kernel mass beyond a plane, from Maple 11's clipped disk."""
    if abs(distance) >= support:
        return float(distance < 0)
    with mp.workdps(50):
        d = abs(mp.mpf(distance))/support
        mass = 0
        for block in profile(kernel).blocks:
            radius = _rational(block.R)
            if d >= radius:
                continue
            angle = mp.acos(d/radius)
            moments = _primitive(mp.sqrt(radius**2-d**2), d, len(block.coeffs)-1)
            for n, c in enumerate(block.coeffs):
                mass += 2*_rational(c)*(radius**(n+2)*angle-d*moments[n])/(n+2)
        mass /= mp.pi
        return float(1-mass if distance < 0 else mass)


def rectangle_gradient(q, support, lower, upper, power=1):
    """Gradient for the exterior of a rectangle, by its four signed traces."""
    result = []
    for axis in range(2):
        other = 1-axis
        left, right = lower[other]-q[other], upper[other]-q[other]
        low = edge_trace(lower[axis]-q[axis], left, right, support, power=power)
        high = edge_trace(upper[axis]-q[axis], left, right, support, power=power)
        result.append(high-low)
    return tuple(result)


@lru_cache(maxsize=8192)
def disc_gradient(distance, radius, support):
    """Signed C2 occupancy derivative along the centre-to-query radius.

    With t equal to half the angle from the nearest boundary point, r²/h² =
    a+b sin²(t). Maple 24 checks the two elliptic seeds and endpoint recurrence.
    The reflected half of the arc contributes the same radial component.
    """
    if distance == 0 or abs(distance-radius) >= support:
        return 0.
    with mp.workdps(50):
        d, R, h = map(mp.mpf, (distance, radius, support))
        a, b = ((d-R)/h)**2, 4*d*R/h**2
        u = mp.pi/2 if d+R <= h else mp.asin(mp.sqrt((1-a)/b))
        sn, cs = mp.sin(u), mp.cos(u)
        r = mp.sqrt(a+b*sn**2)
        moments = {0: u}
        if a:
            moments[-1] = mp.ellipf(u, -b/a)/mp.sqrt(a)
            moments[1] = mp.sqrt(a)*mp.ellipe(u, -b/a)
        else:
            moments[1] = mp.sqrt(b)*(1-cs)
        coeffs = _pieces('w2', 1)[0][2]
        for k in range(len(coeffs)):
            lower = k*a*(a+b)*moments[k-2] if k and a else 0
            moments[k+2] = ((k+1)*(2*a+b)*moments[k] - lower - b*sn*cs*r**k)/(k+2)
        trace = mp.fsum(_rational(c)*((2*a+b)*moments[k]-2*moments[k+2])/b
                        for k,c in enumerate(coeffs))
        return float(-4*R*trace/(mp.pi*h*h))
