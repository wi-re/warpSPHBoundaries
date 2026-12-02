"""Evaluate Maple-checked cylinder identities with exact Taylor coefficients.

The reference is offline only. It uses mpmath Legendre primitives for
the seeds and a truncation bound of 2**-95 on the smooth axial factors.
"""

from decimal import Decimal
from functools import cache

import mpmath as mp


_ORDER = 96


@cache
def axial_series():
    with mp.workdps(95):
        central = [mp.mpf(1)]
        for k in range(1, _ORDER):
            central.append(central[-1] * (mp.mpf(2*k-1)/(2*k)))
        a = [c/(2*k+1) for k,c in enumerate(central)]
        b = [1/mp.mpf(2*k+1) for k in range(_ORDER)]
        c = [mp.fsum(a[j]*central[k-j] for j in range(k+1)) for k in range(_ORDER)]
        p = [mp.mpf(0), *(-central[k]/(2*k) for k in range(1,_ORDER))]
    return a, b, c, p


def lower_moments(a, b, t):
    a_coeff, _, _, p_coeff = axial_series()
    span = b-a
    half = mp.mpf(1)/2
    theta = mp.asin(mp.sqrt((t-a)/span))
    phi = 2*theta
    root_a, root_b = mp.sqrt(a), mp.sqrt(b)
    eta = (root_b-root_a)/(root_b+root_a)
    dilog = mp.im(mp.polylog(2,eta*mp.expj(phi))) if t<b else mp.mpf(0)
    log = phi*mp.log(4/(root_b+root_a))+dilog
    if a:
        inverse = 2*mp.ellipf(theta,-span/a)/root_a
        direct = 2*root_a*mp.ellipe(theta,-span/a)
    else:
        inverse = mp.inf
        direct = 2*mp.sqrt(span)*(1-mp.cos(theta))
    angle0 = mp.pi*inverse/2
    angle1 = mp.pi*direct/2
    j0,j1 = mp.mpf(0),phi
    boundary = mp.sqrt((t-a)*(b-t))
    for k,(pc,ac) in enumerate(zip(p_coeff,a_coeff,strict=True)):
        next_j = ((k+half)*(a+b)*j1-k*a*b*j0-boundary)/(k+1)
        log += pc*j1
        angle0 -= ac*j1
        angle1 -= ac*next_j
        j0,j1 = j1,next_j
        boundary *= t
    return log,angle0,angle1


def upper_moments(r, alpha, beta, j0_alpha, j1, boundary):
    _, b_coeff, c_coeff, _ = axial_series()
    half = mp.mpf(1)/2
    log = angle0 = angle1 = mp.mpf(0)
    for k,(bc,cc) in enumerate(zip(b_coeff,c_coeff,strict=True)):
        next_j = ((k+half)*j0_alpha+(k+1)*beta*j1-boundary)/(k+3*half)
        log += bc*j1
        angle0 += cc*j1
        angle1 += cc*(j1-next_j)
        j0_alpha,j1 = alpha*j1,next_j
        boundary *= r
    return log,angle0,angle1


def whole_moments(lam, q):
    a = q*lam
    span = q-a
    half = mp.mpf(1)/2
    if not q:
        return mp.inf,mp.inf,mp.mpf(0)
    if not span:
        angle = mp.acos(mp.sqrt(q))
        return mp.pi*mp.acosh(1/mp.sqrt(q)),mp.pi*angle/mp.sqrt(q),mp.pi*angle*mp.sqrt(q)
    values = lower_moments(a,q,min(q,half)) if a<half else (0,0,0)
    if q<=half:
        return values

    lo,hi = 1-q,1-a
    r = min(hi,half)
    which = mp.asin(mp.sqrt((r-lo)/span))
    if lo:
        j0_alpha = -2*hi*mp.sqrt(lo)*mp.ellipf(which,-span/lo)
        j1 = 2*mp.sqrt(lo)*mp.ellipe(which,-span/lo)
    else:
        j0_alpha = mp.mpf(0)
        j1 = 2*(mp.sqrt(hi)-mp.sqrt(hi-r))
    extra = upper_moments(r,-lo*hi,lo+hi,j0_alpha,j1,mp.sqrt(r*(r-lo)*(hi-r)))
    return tuple(x+y for x,y in zip(values,extra,strict=True))


def clipped_near_tangent(a, x):
    if a==1:
        return (0,0,0)
    if x==1:
        return whole_moments(a,mp.mpf(1))
    y = 1-a
    h = y*(1/x-1)
    half = mp.mpf(1)/2
    r = min(y,half)
    theta = mp.asin(mp.sqrt(r/y))
    j0_alpha = 2*y*mp.sqrt(h)*mp.ellipf(theta,-y/h)
    j1 = 2*mp.sqrt(h)*mp.ellipe(theta,-y/h)-j0_alpha/y
    upper = upper_moments(r,y*h,y-h,j0_alpha,j1,mp.sqrt(r*(y-r)*(h+r)))
    if a>=half:
        return upper
    lower = lower_moments(a,1+h,half)
    return tuple(v+w for v,w in zip(lower,upper,strict=True))


def reference_moments(points, regime):
    function = whole_moments if regime=="whole" else clipped_near_tangent
    with mp.workdps(85):
        return [
            tuple(Decimal(mp.nstr(value,46)) if value!=mp.inf else Decimal("Infinity") for value in
                  function(mp.mpf(a),mp.mpf(b)))
            for a,b in points
        ]
