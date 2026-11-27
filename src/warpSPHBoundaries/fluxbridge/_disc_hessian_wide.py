"""Positive split-arc FP32 traces for the wide small-disc Hessian."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def depth_coefficients(precision, kernel_profile):
    real = functions(precision).real
    pair = wp.vec2 if precision=='float32' else wp.vec2d
    fma = circle_functions(precision).fma

    @wp.func
    def seeds(endpoint:real):
        gap = real(1.)-endpoint
        cube = gap*gap*gap
        if wp.static(kernel_profile):
            return pair(cube*gap*(real(1.)+real(4.)*endpoint),real(10.)*endpoint*endpoint*cube)
        return pair(cube,real(1.5)*endpoint*gap*gap)

    @wp.func
    def following(order:int,endpoint:real,root:real):
        degree = order
        if wp.static(kernel_profile):
            degree = order-1
        gap = real(1.)-endpoint
        weight = real(0.)
        next_root = real(1.)*root
        if degree == 1:
            weight = real(1.5)*endpoint*gap*gap
        elif degree == 2:
            weight = real(.375)*endpoint*gap*(real(1.)+endpoint)
        else:
            n = real(degree)
            weight = endpoint*root*fma(real(-1.5)/n,real(3.)+endpoint*endpoint,real(3.))
            next_root = root*(n-real(1.5))/n
        if wp.static(kernel_profile):
            weight *= real(10.)*endpoint*endpoint/real(order)
        return pair(weight,next_root)

    return seeds,following


@lru_cache(None)
def split_function(precision, kernel_profile=False):
    api = functions(precision)
    real,vec = api.real,api.vec
    fma = circle_functions(precision).fma
    seeds,following_coefficient = depth_coefficients(precision,kernel_profile)
    normalization = (-14. if kernel_profile else -280.)/pi
    degree = 26 if precision=='float32' else 55

    @wp.func
    def profile_moment(order:real,gap2:real,lower:real,endpoint:real):
        # Split the cubic depth into nonnegative powers of 1 - radius/endpoint.
        a,b,c,d = order+real(1.),order+real(2.),order+real(3.),order+real(4.)
        pair = b*d
        zeroth = real(1.)/a
        first = fma(-a,lower,real(1.))/(a*b)
        second = real(2.)*fma(-a*c,lower,fma(b,gap2,real(1.)))/(a*b*c)
        constant = fma(real(3.)*fma(order,order+real(8.),real(13.)),gap2,real(6.))/(pair*a*c)
        cubic = fma(-real(3.)*(d+gap2)/pair,lower,constant)
        remainder = real(1.)-endpoint
        if wp.static(kernel_profile):
            e,g = order+real(5.),order+real(6.)
            odd = a*c*e
            normal4 = fma(gap2,fma(real(8.)*pair,gap2,
                       fma(order,fma(order,real(4.)*order+real(52.),real(236.)),real(332.))),
                       real(24.))/(odd*pair)
            fourth = fma(-real(4.)*(real(3.)*gap2+d)/pair,lower,normal4)
            coefficient2 = fma(order,fma(order,real(25.)*order+real(345.),real(1415.)),real(1695.))
            coefficient1 = fma(order,fma(order,fma(order,real(5.)*order+real(95.),real(685.)),
                               real(2305.)),real(2910.))
            normal5 = fma(gap2,fma(coefficient2,gap2,coefficient1),real(120.))/(odd*pair*g)
            fifth = fma(-real(5.)*fma(gap2,fma(real(3.),gap2,real(6.)*g),d*g)/(pair*g),
                        lower,normal5)
            u2 = endpoint*endpoint
            u3 = endpoint*u2
            u4 = u2*u2
            s4 = fma(u4,fourth,remainder*fma(real(4.)*u3,cubic,
                    remainder*fma(real(6.)*u2,second,
                    remainder*fma(real(4.)*endpoint,first,remainder*zeroth))))
            s5 = fma(endpoint*u4,fifth,remainder*fma(real(5.)*u4,fourth,
                    remainder*fma(real(10.)*u3,cubic,remainder*fma(real(10.)*u2,second,
                    remainder*fma(real(5.)*endpoint,first,remainder*zeroth)))))
            return fma(real(-4.),s5,real(5.)*s4)
        return fma(endpoint*endpoint*endpoint,cubic,
                   remainder*fma(real(3.)*endpoint*endpoint,second,
                       remainder*fma(real(3.)*endpoint,first,remainder*zeroth)))

    @wp.func
    def first_arc(radius:real,distance:real,gap:real):
        # u in [0,pi/2], sin^2(u/2) = x^2/2. Largest arc radius is sqrt(A).
        spread = real(2.)*radius*distance
        endpoint = wp.sqrt(fma(gap,gap,spread))
        normalized_gap = wp.abs(gap)/endpoint
        gap2 = normalized_gap*normalized_gap
        extent = real(1.)-gap2
        seed = real(0.)
        if normalized_gap > real(0.):
            root = wp.sqrt(extent)
            seed = gap2*api.asinh(root/normalized_gap)/root
        ratio = gap2/extent
        current = profile_moment(real(0.),gap2,seed,endpoint)
        normal,normal2,tangent = real(0.),real(0.),real(0.)
        inverse,direct = real(1.),real(1.)
        for j in range(wp.static(degree)):
            order = real(2*(j+1))
            seed = ratio*fma(real(1.)-order,seed,real(1.))/order
            following = profile_moment(order,gap2,seed,endpoint)
            normal = fma(inverse,current,normal)
            normal2 = fma(inverse,following,normal2)
            tangent = fma(direct,following,tangent)
            current = following
            scale = real(.5)/real(j+1)
            inverse *= scale*(real(j)+real(.5))
            direct *= scale*(real(j)-real(.5))
        factor = real(wp.static(normalization))*wp.sqrt((spread/distance)*radius)
        return vec(factor*fma(distance,normal2,-gap*normal),
                   factor*(spread/distance)*tangent,real(0.))

    @wp.func
    def second_arc(radius:real,distance:real,endpoint:real,sine:real,cosine:real,phi:real):
        # u in [pi/2,phi], z = (B/endpoint^2)*(cos(u)-cos(phi)).
        # z is in [0,1/2], so depth powers are analytic and well scaled.
        k = real(2.)*(radius/endpoint)*(distance/endpoint)
        ck = cosine*k
        high = -ck
        ss = sine*sine
        fk = ss*k*k
        start = phi-real(wp.static(pi/2))
        normal0 = start
        next_normal = k*fma(-cosine,start,sine-real(1.))
        tangent0 = real(.5)*fma(-sine,cosine,start)
        next_tangent = (k/real(3.))*fma(-real(3.)*cosine,tangent0,sine*ss-real(1.))
        seed = seeds(endpoint)
        weight0, weight1 = seed[0],seed[1]
        normal_weight = fma(-distance,cosine,radius)
        slope = distance/k
        trace = weight0*fma(-slope,next_normal,normal_weight*normal0)
        tangent = fma(weight1,next_tangent,weight0*tangent0)
        power,coefficient = real(1.)*high,real(.125)
        previous_weight = real(1.)*weight1
        for j in range(wp.static(degree)):
            n = real(j+2)
            normal_n = fma(real(1.)-real(2.)*n,ck*next_normal,
                        fma((n-real(1.))*fk,normal0,-k*power))/n
            tangent_n = fma(-real(2.)*n-real(1.),ck*next_tangent,
                         fma((n-real(1.))*fk,tangent0,-k*power))/(n+real(2.))
            weights = following_coefficient(j+2,endpoint,coefficient)
            tangent = fma(weights[0],tangent_n,tangent)
            trace = fma(previous_weight,fma(-slope,normal_n,normal_weight*next_normal),trace)
            previous_weight,coefficient = weights[0],weights[1]
            normal0,next_normal = next_normal,normal_n
            tangent0,next_tangent = next_tangent,tangent_n
            power *= high
        factor = real(wp.static(normalization))*radius
        return vec(factor*trace,factor*radius*tangent,real(0.))

    @wp.func
    def split(radius:real,distance:real,gap:real,endpoint:real,sine:real,cosine:real,phi:real):
        result = first_arc(radius,distance,gap)+second_arc(radius,distance,endpoint,sine,cosine,phi)
        return vec(result[0],result[1],-distance*result[1])

    return split
