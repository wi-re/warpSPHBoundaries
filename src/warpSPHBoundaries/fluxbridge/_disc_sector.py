"""Exact disc/support/wedge intersection on canonical query adjacency."""
from functools import lru_cache
from math import factorial, pi
from types import SimpleNamespace

import warp as wp

from ._disc_circle import circle_functions
from ._disc_evaluate import RATIO_STATUS
from .wp_func import functions


@lru_cache(None)
def kernels(precision,periodic=False,outside=False):
    api = functions(precision)
    real,vec = api.real,api.vec
    pair = wp.vec2 if precision == 'float32' else wp.vec2d
    fp32 = precision == 'float32'
    circle = circle_functions(precision)
    fma, contains, distance = circle.fma,circle.contains_support,circle.distance
    sine_coefficients = tuple((-1)**n/factorial(2*n+1) for n in range(1,6))
    cosine_coefficients = tuple((-1)**n/factorial(2*n) for n in range(1,6))

    @wp.func
    def sincos(angle:real):
        if wp.static(not fp32):
            return pair(wp.sin(angle),wp.cos(angle))
        else:
            # The sector passes only angles in [0,pi]. Reduce to [-pi/4,pi/4]
            # so generic large-argument library reduction is unnecessary.
            quadrant = 0
            if angle > real(wp.static(3*pi/4)):
                quadrant = 2
            elif angle > real(wp.static(pi/4)):
                quadrant = 1
            high = real(wp.static(1.5707962512969970703125))
            low = real(wp.static(7.549789954891882e-8))
            reduced = fma(-real(quadrant),low,fma(-real(quadrant),high,angle))
            x = reduced*reduced
            sine = real(wp.static(sine_coefficients[-1]))
            cosine = real(wp.static(cosine_coefficients[-1]))
            for j in range(wp.static(4)):
                sine = fma(sine,x,real(wp.static(sine_coefficients[3-j])))
                cosine = fma(cosine,x,real(wp.static(cosine_coefficients[3-j])))
            sine = fma(x,sine,real(1.))*reduced
            cosine = fma(x,cosine,real(1.))
            if quadrant == 1:
                return pair(cosine,-sine)
            if quadrant == 2:
                return pair(-sine,-cosine)
            return pair(sine,cosine)

    @wp.func
    def radial_roots(d: real,r: real, squared: real, sine: real,cosine: real):
        offset = d*sine
        half_length = wp.sqrt(wp.max(real(0.),fma(-d,sine,r)*(r+offset)))
        projection = d*cosine
        hi = projection+half_length
        lo = real(0.)
        if squared > real(0.) and hi > real(0.):
            lo = squared/hi
        if squared < real(0.) and projection < real(0.):
            hi = -squared/(half_length-projection)
        return pair(lo,hi)

    @wp.func
    def material_segment(delta: real):
        if delta >= real(.25):
            return delta-sincos(delta)[0]
        # Stable odd expansion of the circular segment at a short chord.
        x = delta*delta
        polynomial = real(wp.static(1./6.))+x*(real(wp.static(-1./120.))+x*(
                     real(wp.static(1./5040.))+x*(real(wp.static(-1./362880.))+x*real(wp.static(1./39916800.)))))
        return delta*x*polynomial

    @wp.func
    def circular_area(a: real,b: real, d: real,r: real, ra: real,rb: real,
                      sa: real,sb: real,ca: real,cb: real, far: bool):
        # Swept origin chord and signed circular segment. The line joining
        # two normalized points can meet the circle on either radial root.
        chord = ra*rb*sincos(b-a)[0]
        x0,x1 = fma(ra,ca,-d),fma(rb,cb,-d)
        y0,y1 = ra*sa,rb*sb
        cross = fma(x0,y1,-x1*y0)
        dot = fma(x0,x1,y0*y1)
        delta = wp.atan2(wp.abs(cross),dot)
        sign = real(-1.)
        if far:
            sign = real(1.)
        return real(.5)*fma(sign*r*r,material_segment(delta),chord)

    @wp.func
    def endpoint(d: real,r: real,squared: real,angle: real,sine: real,cosine: real,
                 reach: real,cut: real):
        if squared >= real(0.) and angle == reach:
            root = wp.sqrt(squared)
            return pair(root,root)
        if angle == cut and cut > real(0.) and cut < real(wp.static(pi)):
            return pair(wp.clamp(squared,real(0.),real(1.)),wp.max(real(1.),squared))
        return radial_roots(d,r,squared,sine,cosine)

    @wp.func
    def interval(lo: real,hi: real,d: real,r: real,squared: real,reach: real,cut: real):
        middle = (lo+hi)*real(.5)
        at_middle = sincos(middle)
        roots_mid = radial_roots(d,r,squared,at_middle[0],at_middle[1])
        value = real(0.)
        if hi > lo and roots_mid[1] > real(0.) and roots_mid[0] < real(1.):
            at_lo,at_hi = sincos(lo),sincos(hi)
            sa,sb = wp.max(real(0.),at_lo[0]),wp.max(real(0.),at_hi[0])
            ca,cb = at_lo[1],at_hi[1]
            a = endpoint(d,r,squared,lo,sa,ca,reach,cut)
            b = endpoint(d,r,squared,hi,sb,cb,reach,cut)
            value = real(.5)*(hi-lo)
            if roots_mid[1] < real(1.):
                value = circular_area(lo,hi,d,r,a[1],b[1],sa,sb,ca,cb,True)
            if roots_mid[0] > real(0.):
                value -= circular_area(lo,hi,d,r,a[0],b[0],sa,sb,ca,cb,False)
        return wp.max(real(0.),value)

    @wp.func
    def sweep(a: real,b: real, d: real,r: real, reach: real, cut: real,squared: real):
        hi = wp.min(b,reach)
        value = real(0.)
        if hi > a:
            split = wp.clamp(cut,a,hi)
            if split > a:
                value += interval(a,split,d,r,squared,reach,cut)
            if hi > split:
                value += interval(split,hi,d,r,squared,reach,cut)
        return value

    @wp.func
    def lens_sector(orientation: real,half: real,d: real,r: real):
        squared = (d-r)*(d+r)
        reach = real(wp.static(pi))
        if squared >= real(0.):
            reach = wp.atan2(r,wp.sqrt(squared))
        cut = real(0.)
        outer = (wp.max(d,r)-real(1.))+wp.min(d,r)
        if outer > real(0.):
            first = wp.max(real(0.),(r-d)+real(1.))*outer
            second = wp.max(real(0.),(d-r)+real(1.))*(d+r+real(1.))
            cut = real(2.)*wp.atan2(wp.sqrt(first),wp.sqrt(second))
        lower,upper = orientation-half,orientation+half
        value = sweep(wp.max(real(0.),lower),wp.min(real(wp.static(pi)),upper),d,r,reach,cut,squared)
        if lower < real(0.):
            value += sweep(real(0.),-lower,d,r,reach,cut,squared)
        if upper > real(wp.static(pi)):
            value += sweep(real(wp.static(2*pi))-upper,real(wp.static(pi)),d,r,reach,cut,squared)
        return wp.min(half,value)

    @wp.kernel(module='unique',enable_backward=False)
    def sector(q: wp.array(dtype=vec),h: wp.array(dtype=real),centers: wp.array(dtype=vec),
               radii: wp.array(dtype=real),offsets: wp.array(dtype=int),elements: wp.array(dtype=int),
               shifts:wp.array(dtype=vec),axes: wp.array(dtype=vec),half: wp.array(dtype=real),status: wp.array(dtype=int),
               out: wp.array(dtype=real)):
        i = wp.tid()
        axis,angle = axes[i],half[i]
        magnitude = wp.max(wp.abs(axis[0]),wp.abs(axis[1]))
        valid = wp.isfinite(axis[0]) and wp.isfinite(axis[1]) and axis[2] == real(0.)
        valid = valid and wp.isfinite(angle) and angle >= real(0.) and angle <= real(wp.static(pi))
        if angle > real(0.) and angle < real(wp.static(pi)):
            valid = valid and magnitude > real(0.)
        total, residual = real(0.),real(0.)
        if not valid:
            wp.atomic_max(status,0,5)
        if valid and status[0] == 0 and angle > real(0.):
            direction = vec(real(0.))
            if magnitude > real(0.):
                direction = vec(axis[0]/magnitude,axis[1]/magnitude,real(0.))
            if wp.static(outside):
                total = angle
            for pair_index in range(offsets[i],offsets[i+1]):
                e = elements[pair_index]
                center=centers[e]
                if wp.static(periodic):
                    center+=shifts[pair_index]
                radius = radii[e]
                r = radius/h[i]
                d = distance(q[i],center)/h[i]
                value = real(0.)
                if contains(q[i],center,radius,h[i]):
                    value = angle
                elif d == real(0.):
                    value = angle*r*r
                elif angle == real(wp.static(pi)) and r < real(.125) and contains(center,q[i],h[i],radius):
                    value = angle*r*r
                elif r < real(.125) or r > real(16.):
                    wp.atomic_max(status,0,wp.static(RATIO_STATUS))
                else:
                    orientation = real(0.)
                    if angle < real(wp.static(pi)):
                        dx,dy = (center[0]-q[i][0])/h[i],(center[1]-q[i][1])/h[i]
                        orientation = wp.abs(wp.atan2(fma(dx,direction[1],-dy*direction[0]),
                                                      fma(dx,direction[0],dy*direction[1])))
                    value = lens_sector(orientation,angle,d,r)
                if wp.static(outside):
                    if d == real(0.) and radius < h[i]:
                        total = angle*((h[i]-radius)/h[i])*(real(1.)+r)
                    else:
                        total = angle-value
                else:
                    term = value-residual
                    updated = total+term
                    residual = (updated-total)-term
                    total = updated
        out[i] = h[i]*(h[i]*total)
        if not wp.isfinite(out[i]):
            wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0] != 0:
            out[wp.tid()] = real(wp.nan)

    @wp.kernel(module='unique',enable_backward=False)
    def directional(q: wp.array(dtype=vec), h: wp.array(dtype=real), centers: wp.array(dtype=vec),
                    radii: wp.array(dtype=real), offsets: wp.array(dtype=int), elements: wp.array(dtype=int),
                    shifts: wp.array(dtype=vec), axes: wp.array(dtype=vec), status: wp.array(dtype=int),
                    out: wp.array(dtype=real)):
        i = wp.tid()
        if status[0] != 0:
            out[i] = real(wp.nan)
            return
        axis = axes[i]
        if axis == vec(real(0)):
            return
        speed = out[i]
        if wp.static(outside):
            speed = wp.max(speed,circle.exterior_directional_speed(q[i],centers[0],radii[0],h[i],axis))
        else:
            for p in range(offsets[i], offsets[i+1]):
                e = elements[p]
                speed = wp.max(speed, circle.directional_speed(q[i], centers[e]+shifts[p], radii[e], h[i], axis))
        out[i] = speed

    wp.set_module_options({'fuse_fp':False},module=sector.module)
    return SimpleNamespace(sector=sector,gate=gate,directional=directional)
