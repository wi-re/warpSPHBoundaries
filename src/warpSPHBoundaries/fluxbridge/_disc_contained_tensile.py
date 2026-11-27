"""Whole-disc kernel gradients from positive beta weights."""
from fractions import Fraction
from functools import lru_cache
from math import comb,factorial,log,pi,prod

import warp as wp

from ._disc_circle import circle_functions
from ._disc_tensile import near_seed_function
from .wp_func import functions


@lru_cache(None)
def whole_arc_function(precision,kind='w2_power5'):
    api=functions(precision)
    real,power=api.real,api.power
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    depth_order,normal,profile_coefficients={
        'w2_power5':(19,(1400./pi)*(7./pi)**4,(0.,1.,16.,96.,256.,256.)),
        'w4':(5,336./pi,(0.,1.,5.)),
        'w6':(7,3432./(7*pi),(0.,1.,7.,16.)),
    }[kind]
    count=len(profile_coefficients)
    shifted=tuple(tuple(profile_coefficients[j]*comb(j,i) for j in range(i,count)) for i in range(count))
    right_order=19 if fp32 else 36
    order=depth_order+right_order
    high=order+1
    b=high+1.5
    cutoff=1e-10 if fp32 else 1e-20
    near_seed=near_seed_function(precision,b,72 if fp32 else 112,cutoff)
    near_beta=tuple(float(Fraction(factorial(s-1),1)/prod(Fraction(2*high+3,2)+j for j in range(s)))
                    for s in (2,3))
    shifts=tuple(-4*log(2.)+sum(1/(j+.5) for j in range(s-1))+
                 sum(1/(j+.5) for j in range(s+high+1))-sum(1/j for j in range(1,s+1)) for s in (2,3))
    coefficients=tuple(float(Fraction((-1)**(s+1),factorial(s))*prod(Fraction(2*j-1,2) for j in range(s)))
                       for s in (2,3))
    outer_beta=tuple(pi*float(prod(Fraction(2*j+1,2) for j in range(l+1))*
                              prod(Fraction(2*j+1,2) for j in range(high+1))/
                              factorial(l+high+2)) for l in range(count+1))
    weights=wp.types.vector(length=count+1,dtype=real)
    power_polynomial=wp.types.vector(length=depth_order+1,dtype=real)
    radial_polynomial=wp.types.vector(length=right_order+1,dtype=real)
    lanes=wp.types.vector(length=count,dtype=real)

    @wp.func
    def high_seeds(k:real,delta:real):
        j=weights(real(0.))
        if delta<=real(.12):
            j[0]=real(wp.static(near_beta[0]))
            j[1]=real(wp.static(near_beta[1]))
            if delta>real(0.):
                ln=wp.log(delta)
                j[0]=near_seed(delta,ln,0,j[0],real(wp.static(coefficients[0])),real(wp.static(shifts[0])))
                j[1]=near_seed(delta,ln,1,j[1],real(wp.static(coefficients[1])),real(wp.static(shifts[1])))
            for i in range(wp.static(count-1)):
                m=real(wp.static(i))
                coefficient=fma(m+real(3.),k,-(m+real(wp.static(b+1.5)))*delta)
                j[wp.static(i+2)]=fma((m+real(1.5))*delta,j[i],coefficient*j[wp.static(i+1)])/(
                    (m+real(wp.static(b+3.)))*k)
        else:
            # One binomial numerator feeds the seven neighbouring beta rows.
            total,term=weights(real(1.)),weights(real(1.))
            i=int(1)
            while i<216:
                m=real(i)
                numerator=k*(m-real(1.5))*(m+real(wp.static(b-1.)))/m
                for l in range(wp.static(count+1)):
                    term[l]*=numerator/(m+real(wp.static(b+l+.5)))
                    total[l]+=term[l]
                if wp.abs(term[0])<real(cutoff):
                    break
                i+=1
            for l in range(wp.static(count+1)):
                j[l]=real(wp.static(outer_beta[l]))*total[l]
        return j

    @wp.func
    def depth_polynomial(a:real,b:real):
        # Anchor at the larger endpoint coefficient to keep the recurrence positive.
        p=power_polynomial(real(0.))
        if b>a:
            p[wp.static(depth_order)]=power(b,wp.static(depth_order))
            ratio=a/b
            for j in range(wp.static(depth_order)):
                i=wp.static(depth_order-j)
                p[wp.static(i-1)]=p[i]*ratio*real(wp.static(i/(depth_order+1.-i)))
        else:
            p[0]=power(a,wp.static(depth_order))
            ratio=b/a
            for j in range(wp.static(depth_order)):
                i=wp.static(j+1)
                p[i]=p[j]*ratio*real(wp.static((depth_order+1.-i)/i))
        return p

    @wp.func
    def whole(radius:real,distance:real,gap:real,depth:real,remaining:real):
        span=real(2.)*wp.min(radius,distance)
        outer=radius+distance
        k=span/(outer+gap)
        delta=real(2.)*gap/(outer+gap)
        mu=span/(real(2.)*outer)
        p=depth_polynomial(remaining/depth,span/depth)
        root=radial_polynomial(real(0.))
        root[0]=real(1.)
        for j in range(1,wp.static(right_order+1)):
            root[j]=mu*real(wp.static((j-1.5)/j))*root[wp.static(j-1)]

        seeds=high_seeds(k,delta)
        current,difference,total,beta=lanes(real(0.)),lanes(real(0.)),lanes(real(0.)),lanes(real(0.))
        for l in range(wp.static(count)):
            a=real(wp.static(high+1.5))
            b=real(wp.static(l+1.5))
            beta[l]=real(wp.static(outer_beta[l]))
            current[l]=seeds[l]/beta[l]
            difference[l]=wp.max(real(0.),fma(a+b,seeds[wp.static(l+1)],-b*seeds[l])/(a*beta[l]))
        # Descend in beta-normalized adjacent differences. Both update
        # terms are nonnegative and stay scaled when k approaches one.
        for step in range(wp.static(order+1)):
            n=wp.static(order-step)
            coefficient=real(0.)
            for j in range(wp.static(max(0,n-right_order)),wp.static(min(n,depth_order)+1)):
                coefficient=fma(p[j],root[wp.static(n-j)],coefficient)
            a=real(wp.static(n+1.5))
            for l in range(wp.static(count)):
                b=real(wp.static(l+1.5))
                ab=a+b
                ratio=k/(ab*(ab+real(1.)))
                difference[l]=ratio*fma((ab+real(1.5))*(a+real(1.)),difference[l],real(.5)*b*current[l])
                current[l]+=difference[l]
                beta[l]*=ab/a
                total[l]=fma(coefficient,beta[l]*current[l],total[l])
        profile=real(0.)
        if wp.static(kind=='w2_power5'):
            c=fma(real(4.),gap,real(1.))
            d=real(4.)*span
            for j in range(wp.static(5)):
                weight=real(wp.static(comb(4,j)))*power(c,wp.static(4-j))*power(d,wp.static(j))
                profile=fma(weight,fma(gap,total[j],span*total[wp.static(j+1)]),profile)
        else:
            physical_scale=real(1.)
            for i in range(wp.static(count)):
                weight=real(0.)
                for j in range(wp.static(count-i)):
                    coefficient_index=wp.static(count-i-j-1)
                    weight=fma(weight,gap,real(wp.static(shifted[i][coefficient_index])))
                profile=fma(physical_scale*weight,total[i],profile)
                physical_scale*=span
        scale=(span/(real(2.)*distance))*span*wp.sqrt((outer+gap)*(real(2.)*outer))
        return real(wp.static(normal))*scale*power(depth,wp.static(depth_order))*profile

    return whole
