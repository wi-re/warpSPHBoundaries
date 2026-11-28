"""Resolved C4/C6 circular flux with separate lower and support charts."""
from fractions import Fraction
from functools import lru_cache
from math import comb,pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_scalar import short_arc_function
from ._disc_tail import radial_flux_coefficients,upper_arc_moments
from .wp_func import functions


def _coefficients(kernel,degree):
    extra=0
    if kernel.endswith(('_radial4','_radial6')):
        extra=int(kernel[-1])-2
        kernel=kernel[:-1]+'2'
    order,p,normal = {
        'w2':(4,(1,4),Fraction(7)),
        'cubic_alpha_trace':(2,(1,),Fraction(240,7)),
        'cubic_alpha_radial2':(2,(0,1),Fraction(240,7)),
        'w4_alpha_radial2':(5,(0,0,1,5),Fraction(168)),
        'w6_alpha_radial2':(7,(0,0,1,7,16),Fraction(1716,7)),
        'w4_alpha':(5,(1,5),Fraction(168)),
        'w6_alpha':(7,(1,7,16),Fraction(1716,7)),
        'w2_morris_trace':(3,(0,0,1),Fraction(70)),
        'w2_radial2':(4,(0,0,1,4),Fraction(7)),
        'w4_radial2':(6,(0,0,1,6,Fraction(35,3)),Fraction(9)),
        'w6_radial2':(8,(0,0,1,8,25,32),Fraction(78,7)),
        'cubic_radial2':(3,(0,0,1),Fraction(80,7)),
        'w4':(6,(1,6,Fraction(35,3)),Fraction(9)),
        'w6':(8,(1,8,25,32),Fraction(78,7)),
    }[kernel]
    p=(0,)*extra+p
    terms = tuple(sum((-1)**(i-j)*comb(order,i-j)*p[j]
                      for j in range(len(p)) if 0<=i-j<=order)
                  for i in range(order+len(p)))
    offset=-1 if kernel=='cubic_alpha_trace' else 0
    radial = tuple(float(value/Fraction(i+2+offset)) for i,value in enumerate(terms))
    q = radial_flux_coefficients(degree,tuple(Fraction(i+offset,2) for i in range(len(terms))),terms)
    pole = sum(Fraction(value,i+2+offset) for i,value in enumerate(terms))
    regular = tuple(float(pole-value) for value in q)
    centred = tuple(float((-1)**n*sum(p[j]*comb(j+1,n) for j in range(len(p)) if j+1>=n)
                          /Fraction(order+n+1)) for n in range(len(p)+1))
    return order,float(normal),float(2*normal*pole),radial,tuple(map(float,q)),regular,centred


@lru_cache(None)
def mass_functions(precision,kernel, *, support_deficit=False):
    api = functions(precision)
    real = api.real
    power = api.power
    fma = circle_functions(precision).fma
    fp32 = precision=='float32'
    split = .34375 if fp32 else .5625
    endpoint = .625 if fp32 else .75
    edge = 1.-endpoint*endpoint
    degree = 37 if fp32 else 60
    tail_degree = 112 if fp32 else 80
    seed_limit = 52 if fp32 else 115
    seed_cutoff = 1e-9 if fp32 else 1e-18
    order,normal,full,radial,q,regular,centred = _coefficients(kernel,tail_degree)
    short = short_arc_function(precision,len(radial)+2,endpoint)
    tail_seeds = upper_arc_moments(precision,tail_degree)
    pair = wp.vec2 if fp32 else wp.vec2d

    @wp.func
    def upper_seeds(alpha:real,beta:real):
        # The two endpoint weights share their analytic Taylor coefficients.
        prev,curr=real(0),real(1)
        i0=real(wp.static(1./(degree+1)))
        i1=real(wp.static(1./(degree+2)))
        ab=alpha*beta
        step=int(1)
        while step<wp.static(seed_limit):
            n=real(step)
            following=fma((alpha-beta)*(n-real(.5)),curr,ab*(n-real(1))*prev)/n
            i0+=following/(n+real(wp.static(degree+1)))
            i1+=following/(n+real(wp.static(degree+2)))
            if following<real(seed_cutoff):
                break
            prev,curr=real(1)*curr,following
            step+=1
        return pair(i0,i1)

    @wp.func
    def upper_flux(scale:real,extent:real,cut_z:real,kappa:real):
        v=real(wp.static(edge))
        eta=extent/scale
        alpha,beta=v/extent,v/(scale-extent)
        seed=upper_seeds(alpha,beta)
        cur,nxt=seed[0],seed[1]
        complement=real(1)-eta
        align=real(1)-real(2)*eta
        boundary=complement*(cut_z/wp.sqrt(extent))*wp.sqrt(real(1)+beta)
        total=real(0)
        for step in range(wp.static(degree)):
            i=wp.static(degree-step)
            n=real(wp.static(i))
            flux=fma(kappa+real(1),cur,-v*nxt)
            total=fma(total,v,real(wp.static(regular[i]))*flux)
            previous=fma(align*(n+real(.5))*alpha,cur,
                         fma(eta*(n+real(1))*alpha*alpha,nxt,boundary))/(n*complement)
            nxt,cur=real(1)*cur,previous
        flux=fma(kappa+real(1),cur,-v*nxt)
        return (alpha*wp.sqrt(eta/complement))*fma(total,v,real(wp.static(regular[0]))*flux)

    @wp.func
    def tail(radius:real,distance:real,signed_gap:real,depth:real):
        extent=depth*(real(1)+wp.abs(signed_gap))
        eta=extent/(real(4)*radius*distance)
        complement=real(1)-eta
        align=real(1)-real(2)*eta
        anchor=-real(2)*radius*signed_gap
        seed=tail_seeds(eta)
        a,b=seed[0],seed[1]
        total=real(0)
        for step in range(wp.static(tail_degree-order)):
            i=wp.static(tail_degree-step)
            n=real(wp.static(i))
            flux=fma(anchor,a,extent*(a-b))
            total=fma(total,extent,real(wp.static(q[i]))*flux)
            previous=fma(eta*(n+real(1)),b,align*(n+real(.5))*a)/(n*complement)
            b,a=real(1)*a,previous
        correction=(-real(wp.static(normal/pi))*total)*power(extent,wp.static(order+1))*wp.sqrt(eta)
        if wp.static(support_deficit):
            return -correction
        if signed_gap<real(0):
            correction+=real(full)
        return correction

    if kernel=='cubic_alpha_trace':
        return None,tail

    @wp.func
    def mass(radius:real,distance:real,signed_gap:real,depth:real):
        if distance==real(0):
            if radius<real(.625):
                regular_value=real(0)
                for i in range(wp.static(len(radial))):
                    regular_value=fma(radius,regular_value,real(wp.static(radial[len(radial)-1-i])))
                return real(wp.static(2*normal))*radius*radius*regular_value
            polar=real(0)
            for i in range(wp.static(len(centred))):
                polar=fma(depth,polar,real(wp.static(centred[len(centred)-1-i])))
            return fma(-real(wp.static(2*normal))*power(depth,wp.static(order+1)),polar,real(full))
        gap=wp.abs(signed_gap)
        if gap>=real(split):
            return tail(radius,distance,signed_gap,depth)
        scale=real(4)*radius*distance
        extent=depth*(real(1)+gap)
        kappa=-signed_gap*(radius+distance)
        stop=real(endpoint)
        cut_z=wp.sqrt((stop-gap)*(stop+gap))
        low=short(cut_z,gap,scale)
        lower=real(0)
        for i in range(wp.static(len(radial))):
            lower=fma(real(wp.static(radial[i])),fma(kappa,low[i],low[wp.static(i+2)]),lower)
        high=upper_flux(scale,extent,cut_z,kappa)
        theta=wp.atan2(wp.sqrt(extent*(scale-extent)),real(1)-kappa)
        return fma(real(normal),lower+high,real(full)*theta)/real(pi)

    return mass,tail
