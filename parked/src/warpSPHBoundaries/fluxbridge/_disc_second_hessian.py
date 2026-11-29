"""Quadratic Hessian boundary moments on resolved circular supports."""
from fractions import Fraction
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_gradient import _depth_coefficients
from ._disc_hessian import cubic_radial_moment
from ._disc_tensile import _beta
from .wp_func import functions


@lru_cache(None)
def cubic_boundary_moments(precision):
    api=functions(precision)
    real,fma=api.real,circle_functions(precision).fma
    fp32=precision=='float32'
    vec5=wp.types.vector(length=5,dtype=real)
    radial=cubic_radial_moment(precision)
    degree,seed_terms=(38,10) if fp32 else (81,22)
    limit,cutoff=(24,1e-9) if fp32 else (56,1e-18)
    coefficients=_depth_coefficients(degree)
    seeds=tuple(.5*_beta(Fraction(2*m-1,2),degree) for m in range(5))
    following_seeds=tuple(.5*_beta(Fraction(2*m-1,2),degree+1) for m in range(5))

    @wp.func
    def near(gap:real,extent:real,eta:real):
        a=gap*gap
        lower=real(0.)
        if a>real(0.):
            chord=wp.sqrt(extent)
            lower=a*api.asinh(chord/gap)/chord
        ratio=a/extent
        state,answer=vec5(real(0.)),vec5(real(0.))
        state[0]=radial(real(0.),a,lower)
        for j in range(1,5):
            m=real(2*j)
            lower=ratio*fma(real(1.)-m,lower,real(1.))/m
            state[j]=radial(m,a,lower)
        coefficient=real(1.)
        j=int(0)
        while j<wp.static(limit) and coefficient>=real(cutoff):
            answer+=coefficient*state
            coefficient*=eta*(real(j)+real(.5))/real(j+1)
            m=real(2*(j+5))
            lower=ratio*fma(real(1.)-m,lower,real(1.))/m
            for k in range(4):
                state[k]=state[wp.static(k+1)]
            state[4]=radial(m,a,lower)
            j+=1
        return answer

    @wp.func
    def grazing(extent:real,eta:real):
        index=vec5(real(.5),real(1.5),real(2.5),real(3.5),real(4.5))
        here,there=vec5(real(1.)),vec5(real(1.))
        term,following=vec5(real(1.)),vec5(real(1.))
        for j in range(wp.static(seed_terms)):
            n=real(j)
            numerator=(eta*(n+real(.5))/(n+real(1.)))*(index+vec5(n))
            denominator=index+vec5(n+real(wp.static(degree+1)))
            term=wp.cw_mul(term,wp.cw_div(numerator,denominator))
            following=wp.cw_mul(following,wp.cw_div(numerator,denominator+vec5(real(1.))))
            here+=term
            there+=following
        previous,current=vec5(real(0.)),vec5(real(0.))
        for j in range(5):
            current[j]=here[j]*real(wp.static(seeds[j]))
            previous[j]=there[j]*real(wp.static(following_seeds[j]))
        answer=vec5(real(0.))
        complement=real(1.)-eta
        for j in range(wp.static(degree-2)):
            n=real(wp.static(degree-j))
            answer=extent*answer+real(wp.static(coefficients[degree-j-3]))*current
            middle=complement*index+vec5((real(1.)-real(2.)*eta)*n-real(.5)*eta)
            upper=eta*(index+vec5(n+real(.5)))
            lower=(wp.cw_mul(middle,current)+wp.cw_mul(upper,previous))/(n*complement)
            previous,current=current,lower
        return extent*extent*extent*answer

    @wp.func
    def moments(gap:real,extent:real,eta:real):
        if gap<=real(.6):
            return near(gap,extent,eta)
        return grazing(extent,eta)

    return moments


@lru_cache(None)
def quadratic_boundary(precision,kernel="w2",*,value_profile=False):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    vec4=wp.vec4 if precision=='float32' else wp.vec4d
    normal={'w2':280./pi,'w4':336./pi,'w6':3432./(7*pi),'cubic':480./(7*pi)}[kernel]
    if value_profile:
        normal={'w2':14./pi,'w4':18./pi,'w6':156./(7*pi),'cubic':160./(7*pi)}[kernel]
        from ._disc_quadratic_boundary_moments import slope_moments
        contracted=slope_moments(precision,kernel+'_value')
    elif kernel=='w2':
        contracted=cubic_boundary_moments(precision)
    else:
        from ._disc_quadratic_boundary_moments import slope_moments
        contracted=slope_moments(precision,kernel)

    @wp.func
    def boundary(radius:real,distance:real,gap:real,depth:real):
        absolute=wp.abs(gap)
        extent=depth*(real(1.)+absolute)
        spread=extent/distance
        eta=wp.min(real(.5),spread/(real(4.)*radius))
        if wp.static(kernel=='w2' and not value_profile):
            moments=contracted(absolute,extent,eta)
        else:
            moments=contracted(radius,distance,absolute,extent)
        axial=real(.5)*spread
        transverse=radius*spread
        g2,a2=gap*gap,axial*axial
        c0,c1,c2,c3=g2*gap,real(3.)*g2*axial,real(3.)*gap*a2,a2*axial
        e0=fma(real(2.)*eta,fma(c0,moments[1],fma(c1,moments[2],fma(c2,moments[3],c3*moments[4]))),
               -fma(c0,moments[0],fma(c1,moments[1],fma(c2,moments[2],c3*moments[3]))))
        b0=fma(-eta,moments[2],moments[1])
        b1=fma(-eta,moments[3],moments[2])
        b2=fma(-eta,moments[4],moments[3])
        e2=transverse*fma(real(2.)*eta,fma(gap,b1,axial*b2),-fma(gap,b0,axial*b1))
        t1=spread*fma(g2,b0,fma(real(2.)*gap*axial,b1,a2*b2))
        t3=(spread*transverse)*fma(-eta,b2,b1)
        scale=real(wp.static(-normal))*wp.sqrt(transverse)
        return scale*vec4(e0,e2,t1,t3)

    return boundary
