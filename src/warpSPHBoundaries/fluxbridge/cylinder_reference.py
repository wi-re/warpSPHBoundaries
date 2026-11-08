"""Independent infinite-cylinder volume-shell reference, never a runtime fallback.

Axial integrals use arbitrary-precision elementary monomial primitives. Outer
volume-shell integration uses scipy's adaptive vector quadrature in fp64, with
an explicit error estimate. This is not an arbitrary-precision final integral.
"""
import mpmath as mp
import numpy as np
from scipy.integrate import quad_vec

from ..curvbound.kernels import KERNELS as SHAPES
from ..edge.kernels import KERNELS
from .radial_reference import _mp


def projected(s, kernel='w2', dps=50):
    """Return axial integrals of W, z² W, L and Q at unit support."""
    with mp.workdps(dps):
        s = _mp(s)
        result = [mp.mpf(0) for _ in range(4)]
        ratio = _mp(SHAPES[kernel].c3_pi/SHAPES[kernel].c2_pi)/mp.pi
        for lo, hi, coefficients in KERNELS[kernel].pieces:
            lo, hi = _mp(lo), _mp(hi)
            if s >= hi:
                continue
            za, zb = mp.sqrt(max(0, lo*lo-s*s)), mp.sqrt(hi*hi-s*s)

            def primitives(z):
                r = mp.sqrt(s*s+z*z)
                values = {-3: z/(s*s*r), -2: mp.atan(z/s)/s,
                          -1: mp.asinh(z/s), 0: z}
                for n in range(1, len(coefficients)+2):
                    values[n] = (z*r**n+n*s*s*values[n-2])/(n+1)
                return values

            a, b = primitives(za), primitives(zb)
            integral = {n: 2*(b[n]-a[n]) for n in a}
            for n, c in enumerate(coefficients):
                c = _mp(c)*ratio
                if not c:
                    continue
                result[0] += c*integral[n]
                result[1] += c*(integral[n+2]-s*s*integral[n])
                if n:
                    result[2] += n*c*integral[n-2]
                if n and n != 2:
                    result[3] += n*(n-2)*c*integral[n-4]
        return np.array([float(v) for v in result])


def invariants(distance, radius, kernel='w2', *, tolerance=2e-12, dps=50):
    """Ten unit-support invariants and the adaptive outer error estimate.

    Slots match round.RoundBatch.work. The axial G entry equals occupancy and
    the axial Hessian vanishes by integration by parts over the infinite axis.
    """
    d, R = float(distance), float(radius)
    if not np.isfinite([d, R]).all() or R <= 0 or d < -R:
        raise ValueError('positive cylinder radius and distance >= -radius required')
    D = R+d
    total, error = np.zeros(10), 0.
    for lo, hi, _ in KERNELS[kernel].pieces:
        lo, hi = float(lo), float(hi)
        intervals = [(lo, min(hi, max(0., -d)), True),
                     (max(lo, abs(d)), min(hi, 2*R+d), False)]
        for left, right, full in intervals:
            if right <= left:
                continue

            def integrand(s):
                if full:
                    a0, a1, at, an = 2*np.pi, 0., np.pi, np.pi
                else:
                    # Factored triangle discriminant keeps near-contact shells.
                    cosine = (s*s+d*(2*R+d))/(2*D*s)
                    sine = np.sqrt(max(0., ((s-abs(d))*(s+abs(d)) *
                        (2*R+d-s)*(2*R+d+s))))/(2*D*s)
                    theta = np.arctan2(sine, cosine)
                    a0, a1 = 2*theta, 2*sine
                    at, an = theta-cosine*sine, theta+cosine*sine
                w, z2w, ell, q = projected(s, kernel, dps)
                return np.array([s*w*a0, -s*s*w*a1,
                    s**3*w*at, s**3*w*an, s*s*ell*a1,
                    -s**3*ell*at, -s**3*ell*an,
                    s*ell*a0+s**3*q*at, s*ell*a0+s**3*q*an,
                    s*z2w*a0])

            value, estimate = quad_vec(integrand, left, right, epsabs=tolerance,
                                        epsrel=tolerance, norm='max')
            total += value
            error += estimate
    return total, float(error)
