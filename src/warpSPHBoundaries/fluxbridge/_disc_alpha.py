"""C2 projected viscosity tensor on circular overlaps."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_scalar import elliptic_arc_powers,elliptic_seeds,mass_function,short_arc_function
from ._disc_tail import tail_function
from ._disc_wide_arc import wide_function
from .wp_func import functions


@lru_cache(None)
def tensor_function(precision):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    pair=wp.vec2 if fp32 else wp.vec2d
    scalar=mass_function(precision,cubic_basis=True)
    wide_scalar=wide_function(precision,'cubic_basis',occupancy=True,gradient=False,hessian=False)
    scalar_tail=tail_function(precision,cubic_basis=True,exterior_degree=96 if fp32 else None)
    powers=short_arc_function(precision,8)
    complete_powers=elliptic_arc_powers(precision,8)
    radial_vector=wp.types.vector(length=8,dtype=real)
    odd=elliptic_seeds(precision)
    short_coefficients=(1.,-3.,3.,-1.)
    threshold=.375 if fp32 else .45
    interior_threshold=.28125 if fp32 else .45
    mass_threshold=.375 if fp32 else .75
    degree=26 if fp32 else 38
    vec4=wp.vec4 if fp32 else wp.vec4d
    near_constant_degree=96 if fp32 else 76
    variation_limit=.86 if fp32 else .65
    small_outer_start=.1875 if fp32 else .3125

    @wp.func
    def anisotropy(radius:real,distance:real,signed_gap:real,sine:real,cosine:real,
                   radial:radial_vector,inverse:real):
        gap=wp.abs(signed_gap)
        gap2=gap*gap
        outer=radius+distance
        weighted0,weighted1=radial[0],radial[1]
        if gap>real(0.):
            weighted0-= (real(2.)*gap/outer)*wp.atan2(outer*sine,gap*cosine)
            weighted1=fma(-gap2,inverse,weighted1)
        moment=real(0.)
        a=real(2.)*radius*outer
        b=(signed_gap*outer)*(outer*outer)
        for j in range(wp.static(4)):
            lower=real(0.)
            if wp.static(j==0):
                lower=weighted0
            elif wp.static(j==1):
                lower=weighted1
            else:
                lower=fma(-gap2,radial[wp.static(j-2)],radial[j])
            mid=fma(-gap2,radial[j],radial[wp.static(j+2)])
            top=fma(-gap2,radial[wp.static(j+2)],radial[wp.static(j+4)])
            term=fma(a,mid,fma(b,lower,-top))
            moment=fma(real(wp.static(short_coefficients[j])),term,moment)
        return real(wp.static(-35./pi))*moment/distance/distance

    @wp.func
    def near_arc(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        width=real(4.)*radius*distance
        z=wp.sqrt(depth*(real(1.)+gap))
        sine=z/wp.sqrt(width)
        cosine=wp.sqrt(real(1.)-sine*sine)
        inverse=real(0.)
        if gap>real(0.):
            inverse=odd(sine,cosine,gap*gap,width)[0]
        return anisotropy(radius,distance,signed_gap,sine,cosine,powers(z,gap,width),inverse)

    @wp.func
    def nearly_constant(radius:real,distance:real,mean2:real,variation:real,
                        sine:real,cosine:real,phi:real):
        # Integrate (1-rho)^3/rho^2 against (R cos(u)-D) sin^2(u).
        # rho^2 = mean2 * (1 - variation*cos(u)); recurse on cosine moments.
        mean=wp.sqrt(mean2)
        gap=real(1.)-mean
        ss=sine*sine
        sin3=sine*ss
        first=real(.5)*fma(-sine,cosine,phi)
        if phi<real(.25):
            square=phi*phi
            end=fma(square,real(wp.static(2./155925.)),real(wp.static(-1./2835.)))
            end=fma(square,end,real(wp.static(2./315.)))
            end=fma(square,end,real(wp.static(-1./15.)))
            first=(phi*square)*fma(square,end,real(wp.static(1./3.)))
        second=sin3/real(3.)
        endpoint=sin3*cosine
        inverse,root,power=real(1.),real(1.),real(1.)
        ans=real(0.)
        for i in range(wp.static(near_constant_degree+1)):
            n=real(i)
            coefficient=real(0.)
            if i==0:
                coefficient=gap*gap*gap
            elif i==1:
                coefficient=(gap*gap)*fma(real(.5),mean,real(1.))
            elif i==2:
                coefficient=gap*fma(-real(.125)*mean,real(1.)+mean,real(1.))
            else:
                coefficient=fma(-mean*mean2,root,fma(-real(3.)*mean,inverse,real(1.)))
            ans=fma(coefficient*power,fma(radius,second,-distance*first),ans)
            following=fma(n+real(1.),first,endpoint)/(n+real(4.))
            first,second=second,following
            endpoint*=cosine
            power*=variation
            inverse*= (n+real(.5))/(n+real(1.))
            root*= (n-real(.5))/(n+real(1.))
            if power<real(wp.static(1e-9 if fp32 else 1e-17)):
                break
        return real(wp.static(280./pi))*radius*radius*(distance/mean2)*ans

    @wp.func
    def outer_arc(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        outer=radius+distance
        half=real(.5)*depth
        mid=real(1.)-half
        # Recenter z=(1+x)/2. The endpoint at x=-1 may be close even on a
        # resolved interior arc. Each normalized factor then has slope < .562.
        right=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        a=half/(right+half)
        b=half/(outer+mid)
        k=half/(mid+gap)
        s=half/mid
        # C=(1-kz)(1+az)(1-bz), D=(1-sz)C. The root product Q satisfies
        # D Q'=(D'/2+3sC/2)Q. Only four adjacent coefficients survive.
        c1=a-k-b
        c2=fma(-a,k+b,k*b)
        c3=a*k*b
        den=vec4(c1-s,fma(-s,c1,c2),fma(-s,c2,c3),-s*c3)
        factor=real(1.5)*s
        num=vec4(fma(real(.5),den[0],factor),fma(factor,c1,den[1]),
                 fma(factor,c2,real(1.5)*den[2]),fma(factor,c3,real(2.)*den[3]))
        coefficient=vec4(real(1.),real(0.),real(0.),real(0.))
        beta=real(wp.static(32./315.))
        next_beta=beta*real(wp.static(2.5/5.5))
        constant=fma(signed_gap,outer,mid*mid)
        total=constant*beta
        n=int(1)
        while n<wp.static(degree+1):
            order=real(n)
            value=real(0.)
            for j in range(4):
                value=fma(fma(real(wp.static(j+1))-order,den[j],num[j]),coefficient[j],value)
            next=value/order
            following_beta=fma(real(2.5),next_beta,order*beta)/(order+real(5.5))
            beta=next_beta
            next_beta=following_beta
            profile=fma(constant,next,fma(-depth*mid,coefficient[0],half*half*coefficient[1]))
            total=fma(beta,profile,total)
            coefficient=vec4(next,coefficient[0],coefficient[1],coefficient[2])
            n+=1
        factors=((right+half)*(outer+mid))/(real(4.)*radius*distance)
        square=depth*depth
        scale=square*square*wp.sqrt((depth/distance)*radius*(mid+gap)*factors)
        return real(wp.static(-140./pi))*scale*total/(distance*mid)

    @wp.func
    def small_arc(radius:real,distance:real,gap:real,depth:real):
        mean=fma(radius,radius,distance*distance)
        outer=radius+distance
        absolute=wp.abs(gap)
        overflow=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        trace=real(0.)
        if mean<real(1.):
            trace=real(-14.)*wide_scalar(radius,distance,gap,depth)[0]
        elif absolute>=real(mass_threshold):
            trace=real(-14.)*scalar_tail(radius,distance,absolute,depth)
        else:
            trace=real(-14.)*scalar(radius,distance)
        if absolute>=real(small_outer_start) and overflow>=real(.5)*depth:
            return pair(trace,outer_arc(radius,distance,gap,depth))
        if mean>=real(1.) and absolute<=real(.45):
            return pair(trace,near_arc(radius,distance,gap,depth))
        width=real(4.)*radius*distance
        sine,cosine,tip=real(1.),real(0.),outer
        if overflow>real(0.):
            sine=wp.sqrt(depth*(real(1.)+absolute)/width)
            cosine=wp.sqrt((overflow*(outer+real(1.)))/width)
            tip=real(1.)
        variation=(real(.5)*width)/mean
        if variation<=real(variation_limit):
            s=real(2.)*sine*cosine
            c=fma(cosine,cosine,-sine*sine)
            phi=real(2.)*wp.atan2(sine,cosine)
            return pair(trace,nearly_constant(radius,distance,mean,variation,s,c,phi))
        radial,inverse=complete_powers(absolute,width,tip,sine,cosine)
        return pair(trace,anisotropy(radius,distance,gap,sine,cosine,radial,inverse))

    @wp.func
    def tensor(radius:real,distance:real,gap:real,depth:real):
        trace=real(0.)
        difference=real(0.)
        if distance==real(0.):
            trace=real(-14.)*scalar(radius,real(0.))
        elif radius<real(1.):
            return small_arc(radius,distance,gap,depth)
        else:
            if wp.abs(gap)>=real(mass_threshold):
                trace=real(-14.)*scalar_tail(radius,distance,wp.abs(gap),depth)
            else:
                trace=real(-14.)*scalar(radius,distance)
            if gap>=real(threshold) or gap<=-real(interior_threshold):
                difference=outer_arc(radius,distance,gap,depth)
            else:
                difference=near_arc(radius,distance,gap,depth)
        return pair(trace,difference)

    return tensor
