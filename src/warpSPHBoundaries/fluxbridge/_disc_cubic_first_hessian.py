"""Cubic linear Hessians on resolved discs with an analytic half-support correction."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_tensile import _beta,cubic_function,magnitude_function
from .wp_func import functions


@lru_cache(None)
def cubic_linear_factors(precision):
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    degree,terms=(42,10) if fp32 else (91,23)
    near_degree=25 if fp32 else 55
    trace=magnitude_function(precision,'cubic_first_hessian_trace',resolved=True)
    gradient=cubic_function(precision)
    beta=.5*_beta(Fraction(3,2),degree)
    upper_beta=.5*_beta(Fraction(3,2),degree+1)
    coefficients=[Fraction(1)]
    for i in range(1,degree):
        coefficients.append(coefficients[-1]*Fraction(2*i+1,2*i))
    series=tuple(map(float,coefficients))

    @wp.func
    def near(gap:real,extent:real,eta:real):
        a=gap*gap
        weighted=real(0.)
        if gap>real(0.):
            chord=wp.sqrt(extent)
            weighted=(a/chord)*api.asinh(chord/gap)
        previous=(real(1.)-weighted)/(real(2.)*extent)
        current=fma(-real(3.)*a,previous,real(1.))/(real(4.)*extent)
        coefficient,ans=real(1.),real(0.)
        for j in range(wp.static(near_degree)):
            n=real(j)
            high=real(2.)*n+real(5.)
            difference=fma(high-real(2.),previous,-high*current)/extent
            ans=fma(coefficient,difference,ans)
            previous,current=current,fma(-high*a,current,real(1.))/((high+real(1.))*extent)
            coefficient*=eta*(n-real(1.5))/(n+real(1.))
        return ans

    @wp.func
    def outer(extent:real,eta:real):
        a=real(2.5)
        t,u,first,second=real(1.),real(1.),real(1.),real(1.)
        for j in range(wp.static(terms)):
            n=real(j)
            factor=eta*(n-real(1.5))*(n+a)/(n+real(1.))
            denominator=n+a+real(wp.static(degree+1))
            t*=factor/denominator
            u*=factor/(denominator+real(1.))
            first+=t
            second+=u
        current,following=real(beta)*first,real(upper_beta)*second
        ans=real(0.)
        complement=real(1.)-eta
        for j in range(wp.static(degree)):
            n=real(wp.static(degree-j))
            ans=fma(extent,ans,real(wp.static(series[degree-j-1]))*current)
            middle=fma(real(1.)-real(2.)*eta,n,real(2.5)-real(5.)*eta)
            next=fma(middle,current,eta*(n+real(5.))*following)/(n*complement)
            following,current=current,next
        return ans

    @wp.func
    def cross(radius:real,distance:real,absolute:real,depth:real):
        extent=depth*(real(1.)+absolute)
        eta=wp.min(real(.5),extent/(real(4.)*radius*distance))
        value=real(0.)
        if absolute<real(.5):
            value=near(absolute,extent,eta)
        else:
            value=outer(extent,eta)
        ratio=radius/distance
        return real(wp.static(160./(7*pi)))*(extent*extent*extent)*ratio*wp.sqrt(extent*ratio)*value

    @wp.func
    def factors(radius:real,distance:real,gap:real,depth:real):
        absolute=wp.abs(gap)
        axial=trace(radius,distance,absolute,depth)
        tangent=cross(radius,distance,absolute,depth)
        inner=fma(real(-2.),absolute,real(1.))
        if inner>real(0.):
            r,d,g=real(2.)*radius,real(2.)*distance,real(2.)*absolute
            axial=fma(real(-.25),trace(r,d,g,inner),axial)
            tangent=fma(real(-.25),cross(r,d,g,inner),tangent)
        return vec(axial,tangent,-gradient(radius,distance,absolute,depth))

    return factors
