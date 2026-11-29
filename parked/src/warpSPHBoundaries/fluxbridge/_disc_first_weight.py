"""Joint radial traces for first Wendland C2 moments and gradients."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_hessian import boundary_function
from ._disc_hessian_wide import depth_coefficients,split_function
from .wp_func import functions


@lru_cache(None)
def traces(precision, *, covariance):
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    short=boundary_function(precision,kernel_profile=True,trace=covariance)
    split=split_function(precision,True)
    seeds,following_coefficient=depth_coefficients(precision,True)
    terms,cutoff=(51,1e-9) if precision=='float32' else (104,1e-18)

    @wp.func
    def low_variation(radius:real,distance:real,mean:real,variation:real,
                      sine:real,cosine:real,phi:real):
        # Expand W2 against powers of b*cos(u), and contract each angular
        # moment with the normal or tangential weight as needed.
        sine_cube=sine*sine*sine
        previous,current=real(.5)*fma(-sine,cosine,phi),sine_cube/real(3.)
        normal,next_normal=real(1.)*sine,real(.5)*fma(sine,cosine,phi)
        starts=seeds(mean)
        first_weight=variation*starts[1]
        tangent=fma(first_weight,current,starts[0]*previous)
        trace=real(0.)
        if wp.static(covariance):
            trace=fma(first_weight,fma(-distance,next_normal,radius*normal),
                  starts[0]*fma(-distance,normal,radius*phi))
        cosine_power=real(1.)*cosine
        variation_power,root=variation*variation,real(.125)
        for n in range(2,wp.static(terms+1)):
            order=real(n)
            moment=fma(order-real(1.),previous,sine_cube*cosine_power)/(order+real(2.))
            coefficients=following_coefficient(n,mean,root)
            weight=variation_power*coefficients[0]
            root=coefficients[1]
            tangent=fma(weight,moment,tangent)
            if wp.static(covariance):
                next=fma(order,normal,sine*cosine_power*cosine)/(order+real(1.))
                trace=fma(weight,fma(-distance,next,radius*next_normal),trace)
                normal,next_normal=next_normal,next
            previous,current=current,moment
            variation_power *= variation
            cosine_power *= cosine
            if variation_power<real(cutoff):
                break
        factor=real(wp.static(-14./pi))*radius
        tangential=factor*radius*tangent
        return vec(factor*trace,tangential,-distance*tangential)

    @wp.func
    def boundary(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        scale=real(4.)*radius*distance
        extent=depth*(real(1.)+gap)
        if radius>=real(1.) or extent<=real(.5)*scale:
            return short(radius,distance,signed_gap,depth)
        endpoint=radius+distance
        phi,sine,cosine=real(wp.static(pi)),real(0.),real(-1.)
        tail=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        if tail>real(0.):
            a=wp.sqrt(extent/scale)
            b=wp.sqrt((tail/scale)*(endpoint+real(1.)))
            phi=real(2.)*wp.atan2(a,b)
            sine=real(2.)*a*b
            cosine=fma(b,b,-a*a)
            endpoint=real(1.)
        mean2=fma(radius,radius,distance*distance)
        variation=(real(.5)*scale)/mean2
        if variation<=real(.65):
            return low_variation(radius,distance,wp.sqrt(mean2),variation,sine,cosine,phi)
        return split(radius,distance,signed_gap,endpoint,sine,cosine,phi)

    return boundary
