"""Circular occupancy and boundary derivatives on wide polynomial arcs."""
from fractions import Fraction
from functools import lru_cache
from math import comb, pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_contained_tensile import whole_arc_function
from ._disc_scalar import elliptic_arc_powers, short_arc_function
from ._disc_tail import _flux_coefficients
from ._disc_wendland_mass import _coefficients
from .wp_func import functions


def _radial_series(coefficients, powers, degree):
    current = coefficients
    series = []
    for n in range(degree+1):
        series.append(float(sum(current)))
        current = tuple(value*(n-power)/(n+1) for value,power in zip(current,powers))
    return tuple(series)


def _expanded_power(order, polynomial):
    return tuple(sum((-1)**(i-j)*comb(order,i-j)*polynomial[j]
                     for j in range(len(polynomial)) if 0<=i-j<=order)
                 for i in range(order+len(polynomial)))


def _centred_series(coefficients, degree):
    # Exact conversion from the radius polynomial to Bernstein coefficients
    # for each Taylor row in (1-rho²/mean²).
    count=len(coefficients)
    powers=tuple(Fraction(i,2) for i in range(count))
    current=coefficients
    series=[]
    for n in range(degree+1):
        series.append(tuple(float(sum(current[i]*Fraction(comb(j,i),comb(count-1,i))
                                      for i in range(j+1))) for j in range(count)))
        current=tuple(value*(n-power)/(n+1) for value,power in zip(current,powers))
    return tuple(series)


@lru_cache(None)
def wide_function(precision,kernel, *, occupancy, gradient, hessian, first=False, covariance=False):
    api=functions(precision)
    real,vec=api.real,api.vec
    out=wp.types.vector(length=5,dtype=real) if first else vec
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    cubic=kernel=='cubic'
    cubic_basis=kernel=='cubic_basis'
    support_trace=kernel=='cubic_alpha_trace'
    if cubic or cubic_basis:
        degree=58 if fp32 else 94
        cut=.5
        normal,full,slope_normal=80./7.,1.,240./(7*pi)
        radial_exact=(Fraction(1,4),Fraction(0),Fraction(-3,4),Fraction(3,5))
        radial=tuple(map(float,radial_exact))
        coefficients=_flux_coefficients(degree,cubic_basis=True)
        tail=tuple(map(float,coefficients))
        pole=Fraction(7,160)
        if cubic_basis:
            normal=10.
            pole=Fraction(1,20)
            radial_exact=(Fraction(1,2),Fraction(-1),Fraction(3,4),Fraction(-1,5))
            radial=tuple(map(float,radial_exact))
        regular=tuple(float(pole-a) for a in coefficients)
        slopes=(2,-3)
        slope_series=_radial_series((1,-2,1),(Fraction(-1,2),Fraction(0),Fraction(1,2)),degree)
        odd_degree=24 if fp32 else 40
        odd_limit=.625 if fp32 else .5
        profiles=(Fraction(1,2),0,-3,3)
        outer_profiles=(1,-3,3,-1)
    else:
        degree=96 if fp32 else 100
        cut=.359375 if fp32 else .5
        radial_order,normal,full,radial,tail,regular,_=_coefficients(kernel,degree)
        order,polynomial,slope_normal={
            'w2':(3,(1,),140./pi),
            'w4_alpha_radial2':(5,(0,0,1,5),0.),'w6_alpha_radial2':(7,(0,0,1,7,16),0.),
            'w4_alpha':(5,(1,5),168./pi),'w6_alpha':(7,(1,7,16),1716./(7*pi)),
            'w2_morris_trace':(3,(0,0,1),0.),'cubic_alpha_radial2':(2,(0,1),0.),
            'cubic_alpha_trace':(2,(1,),0.),
            'w4':(5,(1,5),168./pi),
            'w6':(7,(1,7,16),1716./(7*pi)),
        }[kernel]
        slopes=_expanded_power(order,polynomial)
        slope_series=_radial_series(slopes,tuple(Fraction(i,2) for i in range(len(slopes))),degree)
        profile_poly={'cubic_alpha_trace':(1,), 'cubic_alpha_radial2':(0,1),'w4_alpha_radial2':(0,0,1,5),'w6_alpha_radial2':(0,0,1,7,16),'w4_alpha':(1,5),'w6_alpha':(1,7,16),'w2':(1,4),'w2_morris_trace':(0,0,1),'w4':(1,6,Fraction(35,3)),
                      'w6':(1,8,25,32)}[kernel]
        profiles=_expanded_power(radial_order,profile_poly)
        outer_profiles=profiles
        radial_exact=tuple(Fraction(a,i+2) for i,a in enumerate(profiles))
    derivatives=gradient or hessian
    if first:
        profile_series=_radial_series(outer_profiles,tuple(Fraction(i,2) for i in range(len(outer_profiles))),degree)
    profile_radial=tuple(map(float,profiles))
    count=max(len(radial)+2 if occupancy else 0,
              len(slopes)+4 if derivatives else 0,
              len(profiles)+4 if first else 0)
    power_vector=wp.types.vector(length=count,dtype=real)
    complete_powers=elliptic_arc_powers(precision,count)
    short=short_arc_function(precision,count,cut)
    whole_gradient=whole_arc_function(precision,kernel) if derivatives and not cubic else None
    centred_degree=36 if fp32 else 26
    centred_limit=.8 if fp32 else .25
    centred_mass=_centred_series(radial_exact,centred_degree) if occupancy else ()
    centred_slope=_centred_series(tuple(map(Fraction,slopes)),centred_degree) if derivatives else ()
    centred_profile=_centred_series(tuple(map(Fraction,profiles)),centred_degree) if first else ()
    moments=tuple(pi*float(Fraction(comb(n,n//2),2**n)) if n%2==0 else 0.
                  for n in range(centred_degree+2))

    def bernstein_function(size):
        weights=wp.types.vector(length=size,dtype=real)

        @wp.func
        def bernstein(r:real):
            out=weights(real(0.))
            complement=real(1.)-r
            if r <= real(.5):
                out[0]=api.power(complement,wp.static(size-1))
                fraction=r/complement
                for i in range(wp.static(size-1)):
                    out[wp.static(i+1)]=out[i]*fraction*real(wp.static((size-1-i)/(i+1)))
            else:
                out[wp.static(size-1)]=api.power(r,wp.static(size-1))
                fraction=complement/r
                for i in range(wp.static(size-1)):
                    z=wp.static(size-1-i)
                    out[wp.static(z-1)]=out[z]*fraction*real(wp.static(z/(size-z)))
            return out

        return bernstein

    mass_bernstein=bernstein_function(len(radial)) if occupancy else None
    slope_bernstein=bernstein_function(len(slopes)) if derivatives else None
    profile_bernstein=bernstein_function(len(profiles)) if first else None

    @wp.func
    def output(mass:real,trace:real,tangent:real,first_trace:real,first_tangent:real):
        if wp.static(first):
            return out(mass,trace,tangent,first_trace,first_tangent)
        else:
            return out(mass,trace,tangent)

    @wp.func
    def nearly_constant(radius:real,mean2:real,span:real):
        mean=wp.sqrt(mean2)
        m=real(2.)*radius*radius
        variation=span/mean2
        power=real(1.)
        mass,trace,tangent=real(0.),real(0.),real(0.)
        first_trace,first_tangent=real(0.),real(0.)
        if wp.static(occupancy):
            radial_weights=mass_bernstein(mean)
        if wp.static(derivatives):
            slope_weights=slope_bernstein(mean)
        if wp.static(first):
            profile_weights=profile_bernstein(mean)
        for i in range(wp.static(centred_degree+1)):
            a=real(wp.static(moments[i]))
            next=real(wp.static(moments[i+1]))
            flux=fma(m,a,-span*next)*power
            if wp.static(occupancy):
                coefficient=real(0.)
                for j in range(wp.static(len(radial))):
                    coefficient=fma(real(wp.static(centred_mass[i][j])),radial_weights[j],coefficient)
                mass=fma(coefficient,flux,mass)
            if wp.static(derivatives):
                coefficient=real(0.)
                if wp.static(i==0):
                    if wp.static(cubic):
                        coefficient=fma(real(-3.),mean,real(2.))
                    else:
                        profile=real(1.)+real(5.)*mean
                        if wp.static(kernel=='w6'):
                            profile=fma(mean,fma(real(16.),mean,real(7.)),real(1.))
                        coefficient=api.power(real(1.)-mean,wp.static(order))*profile
                else:
                    for j in range(wp.static(len(slopes))):
                        coefficient=fma(real(wp.static(centred_slope[i][j])),slope_weights[j],coefficient)
                if wp.static(hessian):
                    trace=fma(coefficient,flux,trace)
                tangent=fma(coefficient,power*(a/real(wp.static(i+2))),tangent)
            if wp.static(first):
                coefficient=real(0.)
                if wp.static(i==0):
                    if wp.static(cubic):
                        coefficient=fma(mean*mean,fma(real(3.),mean,real(-3.)),real(.5))
                    else:
                        if wp.static(kernel=='w4'):
                            shape=fma(mean,fma(real(wp.static(35./3.)),mean,real(6.)),real(1.))
                        else:
                            shape=fma(mean,fma(mean,fma(real(32.),mean,real(25.)),real(8.)),real(1.))
                        coefficient=api.power(real(1.)-mean,wp.static(radial_order))*shape
                else:
                    for j in range(wp.static(len(profiles))):
                        coefficient=fma(real(wp.static(centred_profile[i][j])),profile_weights[j],coefficient)
                if wp.static(covariance):
                    first_trace=fma(coefficient,flux,first_trace)
                first_tangent=fma(coefficient,power*(a/real(wp.static(i+2))),first_tangent)
            power*=variation
        profile_scale=real(wp.static(-normal/pi))
        return output(real(wp.static(normal/pi))*mass,-real(slope_normal)*trace,
                      -real(slope_normal)*real(2.)*radius*radius*tangent,
                      profile_scale*first_trace,profile_scale*m*first_tangent)

    @wp.func
    def lower_powers(gap:real,scale:real,endpoint:real,sine:real,cosine:real):
        if endpoint==real(cut) and sine*sine<=real(.5) and gap*gap<=scale:
            return short(sine*wp.sqrt(scale),gap,scale)
        powers,inverse=complete_powers(gap,scale,endpoint,sine,cosine)
        return powers

    @wp.func
    def angle_minus_sine(angle:real,sine:real):
        if angle>=real(.25):
            return angle-sine
        square=angle*angle
        poly=fma(square,real(wp.static(1./39916800.)),real(wp.static(-1./362880.)))
        poly=fma(square,poly,real(wp.static(1./5040.)))
        poly=fma(square,poly,real(wp.static(-1./120.)))
        return angle*square*fma(square,poly,real(wp.static(1./6.)))

    def cubic_tangent(for_profile):
        odd=Fraction(3,2) if for_profile else Fraction(1,2)
        odd_coefficients=_radial_series((1,),(odd,),odd_degree)

        @wp.func
        def contract(powers:power_vector,mean2:real,span:real,sine:real,cosine:real):
            s=real(2.)*sine*cosine
            c=fma(cosine,cosine,-sine*sine)
            twice_angle=real(4.)*wp.atan2(sine,cosine)
            even=real(.25)*angle_minus_sine(twice_angle,real(2.)*s*c)
            odd=real(0.)
            if span>real(odd_limit)*mean2:
                index=wp.static(3 if for_profile else 1)
                diff=fma(-mean2,powers[index],powers[wp.static(index+2)])
                square=fma(-mean2,diff,fma(-mean2,powers[wp.static(index+2)],powers[wp.static(index+4)]))
                odd=fma(-real(1.)/(span*span),square,powers[index])
            else:
                variation=span/mean2
                beta0,beta1=real(1.)*even,s*s*s/real(3.)
                endpoint=s*s*s*c
                power=real(1.)
                for n in range(wp.static(odd_degree+1)):
                    order=real(wp.static(n))
                    odd=fma(real(wp.static(odd_coefficients[n]))*power,beta0,odd)
                    following=fma(order+real(1.),beta0,endpoint)/(order+real(4.))
                    beta0,beta1=beta1,following
                    endpoint*=c
                    power*=variation
                odd*=wp.sqrt(mean2)
                if wp.static(for_profile):
                    odd*=mean2
            if wp.static(for_profile):
                even_two=fma(mean2,even,-span*s*s*s/real(3.))
                return fma(real(3.),odd,fma(real(-3.),even_two,real(.5)*even))
            return fma(-real(3.),odd,real(2.)*even)
        return contract

    cubic_lower_tangent=cubic_tangent(False) if cubic and derivatives else None
    cubic_lower_profile=cubic_tangent(True) if cubic and first else None

    @wp.func
    def upper_flux(start:real,end:real,s0:real,c0:real,s1:real,c1:real,
                   mean:real,span:real,normal_base:real,tail_only:bool,closed:bool):
        # v = 1-rho^2 = mean + span*cos(u), with span = 2 R D.
        sine_delta=fma(s1,c0,-s0*c1)
        cosine_delta=fma(c1,c0,s1*s0)
        angle_delta=real(2.)*wp.atan2(sine_delta,cosine_delta)
        sin0,sin1=real(2.)*s0*c0,real(2.)*s1*c1
        delta_sine=real(2.)*sine_delta*fma(c1,c0,-s1*s0)
        previous,current=real(1.)*angle_delta,fma(mean,angle_delta,span*delta_sine)
        first_flux=span*sin0
        last_flux=span*sin1
        product=fma(span,span,-mean*mean)
        mass=real(0.)
        trace=real(0.)
        tangent=real(0.)
        first_trace,first_tangent=real(0.),real(0.)
        ip,ic=real(0.),real(0.)
        left_tangent,right_tangent=real(0.),real(0.)
        if wp.static(derivatives or first):
            if wp.static(cubic or first) or not closed:
                sin_delta=real(2.)*sine_delta*cosine_delta
                sin_half_sum=fma(s0,c1,s1*c0)
                difference=angle_minus_sine(angle_delta,sin_delta)
                ip=fma(sin_half_sum*sin_half_sum,sin_delta,real(.5)*difference)
                cubes=delta_sine*fma(sin0,sin0,fma(sin0,sin1,sin1*sin1))
                ic=fma(mean,ip,(span/real(3.))*cubes)
                left_tangent=first_flux*sin0*sin0
                right_tangent=last_flux*sin1*sin1
        m0=real(0.)
        if wp.static(occupancy):
            if not tail_only:
                m0=real(wp.static(regular[0]))
            mass=m0*fma(normal_base,previous,-span*delta_sine)
        for j in range(wp.static(degree)):
            n=real(wp.static(j+1))
            first_flux*=start
            last_flux*=end
            following=fma(real(2.)*n+real(1.),mean*current,
                       fma(n*product,previous,last_flux-first_flux))/(n+real(1.))
            flux=fma(normal_base,current,fma(mean,current,-following))
            if wp.static(occupancy):
                coefficient=real(wp.static(regular[j+1]))
                if tail_only:
                    coefficient=real(wp.static(-tail[j+1]))
                mass=fma(coefficient,flux,mass)
            if wp.static(hessian):
                trace=fma(real(wp.static(slope_series[j+1])),flux,trace)
            if wp.static(derivatives):
                if wp.static(cubic) or not closed:
                    tangent=fma(real(wp.static(slope_series[j+1])),ic,tangent)
            if wp.static(first):
                shape=real(wp.static(profile_series[j+1]))
                if wp.static(covariance):
                    first_trace=fma(shape,flux,first_trace)
                first_tangent=fma(shape,ic,first_tangent)
            if wp.static(derivatives or first):
                if wp.static(cubic or first) or not closed:
                    left_tangent*=start
                    right_tangent*=end
                    it=fma(real(2.)*n+real(3.),mean*ic,
                           fma(n*product,ip,right_tangent-left_tangent))/(n+real(3.))
                    ip,ic=ic,it
            previous,current=current,following
        return output(mass,trace,tangent,first_trace,first_tangent)

    @wp.func
    def angular_power(powers:power_vector,m:real,span:real,n:int):
        diff=fma(-m,powers[n],powers[n+2])
        weighted=fma(-m,diff,fma(-m,powers[n+2],powers[n+4]))
        return fma(-real(1.)/(span*span),weighted,powers[n])

    @wp.func
    def arc(radius:real,distance:real,signed_gap:real,depth:real,omit_full:bool=False):
        gap=wp.abs(signed_gap)
        span=real(2.)*radius*distance
        scale=real(2.)*span
        outer=radius+distance
        kappa=-signed_gap*outer
        far=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        closed=far<=real(0.)
        radial_mean=fma(radius,radius,distance*distance)
        if wp.static(not support_trace) and not omit_full and closed and span<=real(centred_limit)*radial_mean and (wp.static(not cubic) or outer<=real(cut)):
            if wp.static(not occupancy):
                return nearly_constant(radius,radial_mean,span)
            elif signed_gap<real(cut):
                return nearly_constant(radius,radial_mean,span)
        hi=outer
        if not closed:
            hi=real(1.)
        s1,c1=real(1.),real(0.)
        tail_only=wp.static(support_trace) or gap>=real(cut)
        extent=depth*(real(1.)+gap)
        if not closed:
            s1=wp.sqrt(extent/scale)
            c1=wp.sqrt(far*(outer+real(1.))/scale)
        low_mass,low_trace,low_tangent=real(0.),real(0.),real(0.)
        low_first_trace,low_first_tangent=real(0.),real(0.)
        s0,c0=real(0.),real(1.)
        upper_start=extent
        if not tail_only:
            endpoint=wp.min(real(cut),hi)
            s0,c0=s1,c1
            if hi>real(cut):
                large,small=wp.max(radius,distance),wp.min(radius,distance)
                cap_cosine=fma(small,small,(large-endpoint)*(large+endpoint))/span
                if wp.abs(cap_cosine)<=real(.75):
                    s0=wp.sqrt(real(.5)*(real(1.)-cap_cosine))
                    c0=wp.sqrt(real(.5)*(real(1.)+cap_cosine))
                else:
                    sq=(endpoint-gap)*(endpoint+gap)
                    s0=wp.sqrt(sq/scale)
                    c0=wp.sqrt(((outer-endpoint)*(outer+endpoint))/scale)
            powers=lower_powers(gap,scale,endpoint,s0,c0)
            if wp.static(occupancy):
                for n in range(wp.static(len(radial))):
                    value=fma(kappa,powers[n],powers[wp.static(n+2)])
                    low_mass=fma(real(wp.static(radial[n])),value,low_mass)
            if wp.static(derivatives):
                m=fma(gap,gap,span)
                if wp.static(cubic):
                    low_tangent=cubic_lower_tangent(powers,m,span,s0,c0)
                for n in range(wp.static(len(slopes))):
                    coefficient=real(wp.static(slopes[n]))
                    if wp.static(hessian):
                        value=fma(kappa,powers[n],powers[wp.static(n+2)])
                        low_trace=fma(coefficient,value,low_trace)
                    if wp.static(not cubic):
                        if not closed:
                            angular=angular_power(powers,m,span,wp.static(n))
                            low_tangent=fma(coefficient,angular,low_tangent)
            if wp.static(first):
                m=fma(gap,gap,span)
                if wp.static(cubic):
                    low_first_tangent=cubic_lower_profile(powers,m,span,s0,c0)
                for n in range(wp.static(len(profiles))):
                    coefficient=real(wp.static(profile_radial[n]))
                    if wp.static(covariance):
                        value=fma(kappa,powers[n],powers[wp.static(n+2)])
                        low_first_trace=fma(coefficient,value,low_first_trace)
                    if wp.static(not cubic):
                        angular=angular_power(powers,m,span,wp.static(n))
                        low_first_tangent=fma(coefficient,angular,low_first_tangent)
            upper_start=real(wp.static(1.-cut*cut))
        high=out(real(0.))
        if hi>real(cut):
            end=wp.max(real(0.),-far*(outer+real(1.)))
            mean=fma(-radius,radius,fma(-distance,distance,real(1.)))
            high=upper_flux(upper_start,end,s0,c0,s1,c1,mean,span,real(2.)*radius*radius,tail_only,closed)
        mass=real(0.)
        trace=real(0.)
        tangent=real(0.)
        if wp.static(occupancy):
            angle=real(0.)
            if tail_only:
                if signed_gap<real(0.) and not omit_full:
                    angle=real(pi)
            elif not closed:
                angle=wp.atan2(wp.sqrt(extent*far*(outer+real(1.))),real(1.)-kappa)
            mass=real(wp.static(1./pi))*fma(real(normal),low_mass+high[0],real(full)*angle)
        if wp.static(hessian):
            trace=-real(slope_normal)*(low_trace+high[1])
        if wp.static(derivatives):
            if wp.static(cubic):
                tangent=-real(slope_normal)*real(2.)*radius*radius*(low_tangent+high[2])
            else:
                if closed:
                    tangent=-whole_gradient(radius,distance,gap,depth,-far)/distance
                else:
                    tangent=-real(slope_normal)*real(2.)*radius*radius*(low_tangent+high[2])
        first_trace,first_tangent=real(0.),real(0.)
        if wp.static(first):
            profile_scale=real(wp.static(-normal/pi))
            if wp.static(covariance):
                first_trace=profile_scale*(low_first_trace+high[3])
            first_tangent=profile_scale*real(2.)*radius*radius*(low_first_tangent+high[4])
        return output(mass,trace,tangent,first_trace,first_tangent)

    return arc
