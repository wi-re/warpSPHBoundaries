"""Wendland C2 gradient dispatch with a wide-arc continuation."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_gradient import _depth_coefficients, magnitude_function
from ._disc_scalar import elliptic_seeds
from .wp_func import functions


@lru_cache(None)
def gradient_function(precision, *, hessian=False):
    api = functions(precision)
    real, vec = api.real, api.vec
    pair_type = wp.vec2 if precision == 'float32' else wp.vec2d
    fp32 = precision == 'float32'
    if hessian:
        from ._disc_hessian import boundary_function
        short = boundary_function(precision, wide_near=fp32)
        if fp32:
            from ._disc_hessian_wide import split_function
            wide = split_function(precision)
    else:
        short = magnitude_function(precision, wide_near=fp32)
    seeds = elliptic_seeds(precision, separate=True)
    terms, cutoff = (86, 1e-9) if fp32 else (56, 1e-18)
    variation_limit = .85 if fp32 else .5
    degree = 38 if fp32 else 81
    coefficients = _depth_coefficients(degree)

    @wp.func_native('return ::fmaf(a,b,c);' if fp32 else 'return ::fma(a,b,c);')
    def fma(a: real,b: real,c: real)->real: ...

    @wp.func
    def low_variation(radius: real, distance: real, mean_radius: real, variation: real,
                      initial: real, following: real, sine: real, cosine: real, phi: real):
        # The analytic expansion in variation*cos(u) has a small ratio.
        z = real(1)-mean_radius
        weight0, weight1 = z*z*z, real(1.5)*mean_radius*z*z*variation
        total = fma(weight1,following,weight0*initial)
        trace = real(0)
        sine_cube = sine*sine*sine
        normal, next_normal = real(1)*sine, real(.5)*fma(sine,cosine,phi)
        if wp.static(hessian):
            trace = fma(weight1,fma(-distance,next_normal,radius*normal),
                        weight0*fma(-distance,normal,radius*phi))
        cosine_power = cosine
        variation_power = variation*variation
        previous, current = initial, following
        root_power = real(-.5)
        mean2 = mean_radius*mean_radius
        for n in range(2,wp.static(terms+1)):
            order = real(n)
            moment = fma(order-real(1),previous,sine_cube*cosine_power)/(order+real(2))
            before = root_power
            root_power *= (order-real(1.5))/order
            profile = mean_radius*fma(mean2,before,-(real(3)+mean2)*root_power)
            if n == 2:
                profile = real(.375)*mean_radius*z*(real(1)+mean_radius)
            weight = variation_power*profile
            total = fma(weight,moment,total)
            if wp.static(hessian):
                next = fma(order,normal,sine*cosine_power*cosine)/(order+real(1))
                trace = fma(weight,fma(-distance,next,radius*next_normal),trace)
                normal,next_normal = next_normal,next
            previous,current = current,moment
            variation_power *= variation
            cosine_power *= cosine
            if variation_power < real(cutoff):
                break
        return pair_type(trace,total)

    @wp.func
    def outer_arc(radius: real, distance: real, extent: real, k: real, initial: real,
                  following: real, sine: real, phi: real):
        # Moments of (1-k*sin(u/2)^2)^n weighted by sin(u)^2.
        previous = initial
        current = following
        middle, difference = real(1)-real(.5)*k, real(2)-k
        normal_previous = phi
        normal_current = fma(middle,phi,real(.5)*k*sine)
        # The first two normal moments encode the support endpoint.
        normal_following = fma(real(.75)*difference,normal_current,
                               real(.5)*(k-real(1))*normal_previous)
        trace = real(0)
        if wp.static(hessian):
            normal_previous,normal_current = normal_current,normal_following
            normal_following = fma(real(2.5)*difference,normal_current,
                                   real(2)*(k-real(1))*normal_previous)/real(3.)
        previous,current = current,fma(k-real(1),previous,real(2.5)*difference*current)/real(4)
        power = extent*extent
        total = real(0)
        for j in range(wp.static(degree-2)):
            order = real(wp.static(j+2))
            moment = fma(order*(k-real(1)),previous,
                         (order+real(1.5))*difference*current)/(order+real(3))
            power *= extent
            weight = power*real(wp.static(coefficients[j]))
            total = fma(weight,moment,total)
            if wp.static(hessian):
                next_order = order+real(1)
                normal_next = fma((next_order+real(.5))*difference,normal_following,
                                  next_order*(k-real(1))*normal_current)/(next_order+real(1))
                direction = real(2)*fma(-middle,normal_following,normal_next)/k
                trace = fma(weight,fma(-distance,direction,radius*normal_following),trace)
                normal_current,normal_following = normal_following,normal_next
            previous,current = current,moment
        return pair_type(trace,total)

    @wp.func
    def inner_arc(radius: real, distance: real, endpoint: real, gap: real, scale: real,
                  half_sine: real, half_cosine: real, sine: real, cosine: real,
                  phi: real, initial: real, first_cosine: real):
        # Normalize the largest radius to one in the finite power recurrence.
        g = gap/endpoint
        g2 = g*g
        scaled = (scale/endpoint)/endpoint
        mean = fma(real(.5),scaled,g2)
        spread = real(.5)*scaled
        # Reduce the third, fifth and seventh moments algebraically. This
        # contracts the radial cubic directly against the two elliptic seeds.
        mean2, spread2, endpoint2 = mean*mean,spread*spread,endpoint*endpoint
        flux = real(2)*spread*sine
        first_scale = fma(real(2)*endpoint2*mean,fma(real(3),mean2,real(29)*spread2),
                          real(42)*fma(real(3),spread2,mean2))
        inverse_scale = -fma(real(2)*endpoint2,fma(real(3),mean2,real(5)*spread2),real(42)*mean)
        flux_scale = fma(endpoint2,fma(real(-6),mean2+mean,fma(real(-10),spread2,real(15))),
                         real(21)*fma(real(-2),mean,real(3)))
        odd_radial, rseed, dseed, first = real(0),real(0),real(0),real(0)
        if g2 > real(0):
            pair = seeds(half_sine,half_cosine,g2,scaled)
            rseed,dseed = pair[0],pair[1]
            rf_coefficient = g2*fma(inverse_scale,g2+scaled,first_scale)
            rd_coefficient = first_scale*scaled*half_sine*half_sine/real(3)
            odd_radial = real(2)*half_sine*fma(rf_coefficient,pair[0],rd_coefficient*pair[1])
        else:
            first = real(2)*wp.sqrt(scaled)*half_sine*half_sine/(real(1)+half_cosine)
            odd_radial = first_scale*first
        odd = fma(flux_scale,flux,odd_radial)
        even = fma(real(3)*endpoint2,fma(mean,initial,-spread*first_cosine),initial)
        trace = real(0)
        if wp.static(hessian):
            cosine2 = real(.5)*fma(sine,cosine,phi)
            base = fma(-distance,sine,radius*phi)
            weighted = fma(-distance,cosine2,radius*sine)
            normal_even = fma(real(3)*endpoint2,fma(-spread,weighted,mean*base),base)
            inverse = distance/spread
            anchor = fma(-inverse,mean,radius)
            fifth = endpoint2*inverse
            third = fma(real(1.6)*mean,fifth,fma(endpoint2,anchor,real(3)*inverse))/real(3)
            kappa = g2*(g2+scaled)
            first_coefficient = fma(real(4)*mean,third,
                                    fma(real(-.6)*kappa,fifth,real(3)*anchor))
            normal_odd = first_coefficient*first
            if g2 > real(0):
                normal_odd = real(2)*half_sine*fma(g2*fma(-third,g2+scaled,first_coefficient),rseed,
                    (first_coefficient*scaled*half_sine*half_sine/real(3))*dseed)
            normal_odd = fma(-(third+fifth/real(5)),flux,normal_odd)
            trace = fma(-endpoint,normal_odd,normal_even)
        return pair_type(trace,fma(-endpoint/(real(105)*spread2),odd,even))

    @wp.func
    def magnitude(radius: real, distance: real, signed_gap: real, depth: real):
        gap = wp.abs(signed_gap)
        extent = depth*(real(1)+gap)
        scale = real(4)*radius*distance
        if radius >= real(1) or real(.5)*scale >= extent:
            if wp.static(hessian):
                return short(radius,distance,signed_gap,depth)
            else:
                return short(radius,distance,gap,depth)
        if wp.static(fp32):
            if gap <= real(.6) and real(.75)*scale >= extent:
                if wp.static(hessian):
                    return short(radius,distance,signed_gap,depth)
                else:
                    return short(radius,distance,gap,depth)
        maximum = radius+distance
        tail = (wp.max(radius,distance)-real(1))+wp.min(radius,distance)
        endpoint, phi = maximum, real(pi)
        half_sine, half_cosine, sine, cosine = real(1),real(0),real(0),real(-1)
        if tail > real(0):
            endpoint = real(1)
            half_sine = wp.sqrt(extent/scale)
            half_cosine = wp.sqrt((tail/scale)*(maximum+real(1)))
            phi = real(2)*wp.atan2(half_sine,half_cosine)
            sine = real(2)*half_sine*half_cosine
            cosine = half_cosine*half_cosine-half_sine*half_sine
        sine_cube = sine*sine*sine
        initial = real(.5)*fma(-sine,cosine,phi)
        first_cosine = sine_cube/real(3)
        mean2 = fma(radius,radius,distance*distance)
        variation = (real(.5)*scale)/mean2
        integral = pair_type(real(0))
        if variation <= real(variation_limit):
            integral = low_variation(radius,distance,wp.sqrt(mean2),variation,initial,first_cosine,sine,cosine,phi)
        elif wp.static(fp32 and hessian):
            return wide(radius,distance,signed_gap,endpoint,sine,cosine,phi)
        elif wp.static(not fp32) and gap > real(.6):
            k = scale/extent
            following = fma(real(1)-real(.5)*k,initial,real(.5)*k*first_cosine)
            integral = outer_arc(radius,distance,extent,k,initial,following,sine,phi)
        else:
            integral = inner_arc(radius,distance,endpoint,gap,scale,half_sine,half_cosine,sine,cosine,
                                 phi,initial,first_cosine)
        scale_factor = real(wp.static(280.0/pi))*radius
        tangent = -scale_factor*radius*integral[1]
        if wp.static(hessian):
            return vec(-scale_factor*integral[0],tangent,-distance*tangent)
        else:
            return -distance*tangent

    return magnitude
