"""Reusable one-dimensional profiles for an infinite circular cylinder.

Only kernel profiles are approximated here, never completed particle integrals.
Preparation is host fp64; runtime coefficients use the requested precision.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev as cheb

from ..curvbound.kernels import KERNELS as SHAPES
from ..edge.kernels import KERNELS
from .radial_plan import factored_profiles


@lru_cache(None)
def projected_profiles(kernel, degree=24):
    """Return piecewise Chebyshev [Wbar, Phibar, M/r², A/r², Lbar].

    Phibar = -integral z² W dz. M'=r Wbar, A'=r Phibar, M(0)=A(0)=0.
    Graded intervals resolve the origin's logarithmic higher derivatives.
    The regular potentials are integrated from zero without cancellation.
    """
    bounds = np.array([0., 1e-5, 1e-4, 1e-3, .01, .05, .15, .35,
                       .5, .75, .9, .99, .999, 1.])
    if kernel == 'cubic':
        bounds = np.sort(np.r_[bounds, .45, .49, .499, .95, .9999])
    axial_nodes, axial_weights = np.polynomial.legendre.leggauss(48)
    rows = factored_profiles(kernel)
    ratio = float(SHAPES[kernel].c3_pi / SHAPES[kernel].c2_pi)

    def project(s):
        # Positive half-axis, split at radial knots and at the near-origin scale.
        end = np.sqrt((1.-s)*(1.+s))
        cuts = [0., end]
        if kernel == 'cubic' and s < .5:
            cuts.append(np.sqrt((.5-s)*(.5+s)))
        scale = s
        while 0. < scale < end:
            cuts.append(scale)
            scale *= 4.
        cuts = np.unique(cuts)
        half = np.diff(cuts) / 2.
        z = (cuts[1:]+cuts[:-1])[:, None]/2. + half[:, None]*axial_nodes
        weights = 2.*half[:, None]*axial_weights
        r = np.hypot(s, z)
        w, ell = np.zeros_like(r), np.zeros_like(r)
        for profile, power, shifted, lo, hi, coefficient in rows:
            if profile not in (0, 1, 3):
                continue
            mask = (r >= float(lo)) & (r < float(hi))
            v = float(coefficient)*ratio/np.pi*r[mask]**power*(float(hi)-r[mask])**shifted
            if profile == 0:
                w[mask] += v
            else:
                ell[mask] += v if profile == 1 else v/r[mask]
        return np.array([np.sum(weights*w), -np.sum(weights*z*z*w),
                         np.sum(weights*ell)])

    # Interpolation at roots of T_(degree+1), with an orthogonal cosine transform.
    theta = np.pi*(np.arange(degree+1)+.5)/(degree+1)
    roots = np.cos(theta)
    transform = 2.*np.cos(np.arange(degree+1)[:, None]*theta)/(degree+1)
    transform[0] *= .5
    coefficients = np.zeros((len(bounds)-1, 5, degree+1))
    for p, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        samples = np.array([project(s) for s in (lo+hi)/2.+(hi-lo)/2.*roots])
        coefficients[p, [0, 1, 4]] = (transform @ samples).T

    # Integrate the interpolants with Gauss (exact for these polynomials), using
    # local intervals even at r=0, rather than subtracting nearly equal tails.
    nodes, weights = np.polynomial.legendre.leggauss((degree+4)//2)
    accumulated = np.zeros(2)
    for p, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        samples = []
        for s in (lo+hi)/2.+(hi-lo)/2.*roots:
            r = (lo+s)/2.+(s-lo)/2.*nodes
            x = (2.*r-lo-hi)/(hi-lo)
            integrals = np.array([np.dot(weights, r*cheb.chebval(x, coefficients[p, j]))
                                  for j in (0, 1)])*(s-lo)/2.
            samples.append((accumulated+integrals)/(s*s))
        coefficients[p, [2, 3]] = (transform @ np.array(samples)).T
        r = (lo+hi)/2.+(hi-lo)/2.*nodes
        accumulated += np.array([np.dot(weights, r*cheb.chebval(nodes, coefficients[p, j]))
                                  for j in (0, 1)])*(hi-lo)/2.

    variance = float(sum(c*(hi**(n+5)-lo**(n+5))/(n+5)
                         for lo, hi, cs in KERNELS[kernel].pieces
                         for n, c in enumerate(cs))*SHAPES[kernel].c3_pi/
                     SHAPES[kernel].c2_pi*4/3)
    constants = np.array([1/(2*np.pi), -variance/(2*np.pi), variance])
    if not np.allclose(accumulated, constants[:2], rtol=0., atol=2e-14):
        raise ArithmeticError('cylinder profile normalization failed')
    bounds.setflags(write=False)
    coefficients.setflags(write=False)
    constants.setflags(write=False)
    return bounds, coefficients, constants
