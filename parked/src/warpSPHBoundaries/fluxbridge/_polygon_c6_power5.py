"""Line charts for unweighted C6 fifth-power polygon requests."""
from functools import lru_cache

import warp as wp

from ._triangle_power5_terms import (
    green, line_source, line_support_source, multiply_radius, physical_power_source,
    prefix_source, prepare_source,
    profiles, specialize, support_source, tail_coefficients,
)
from .wp_func import functions


@lru_cache(None)
def line_geometry(precision):
    api = functions(precision)
    real, vec = api.real, api.vec

    @wp.func_native('return ::fmaf(a,b,c);' if precision == 'float32' else 'return ::fma(a,b,c);')
    def fma(a: real, b: real, c: real) -> real: ...

    @wp.func
    def endpoint_deficit(p: vec, h: real):
        x = wp.max(wp.abs(p[0]), wp.abs(p[1]))
        y = wp.min(wp.abs(p[0]), wp.abs(p[1]))
        if x >= h:
            return real(0)
        x2, y2 = x*x, y*y
        radius2 = x2+y2
        remainder = (x2-radius2)+y2+fma(x,x,-x2)+fma(y,y,-y2)
        gap = fma(h,h,-radius2)-remainder
        return wp.max(real(0),gap/(h*(h+wp.sqrt(radius2))))

    @wp.func
    def project(query: vec, h: real, a: vec, b: vec):
        direction = b-a
        p, q = a-query, b-query
        x = wp.max(wp.abs(direction[0]),wp.abs(direction[1]))
        y = wp.min(wp.abs(direction[0]),wp.abs(direction[1]))
        x2, y2 = x*x, y*y
        length2 = x2+y2
        segment = wp.sqrt(length2)
        denominator = segment*h
        lower = fma(direction[0],p[0],direction[1]*p[1])/denominator
        upper = fma(direction[0],q[0],direction[1]*q[1])/denominator
        near = p
        if wp.abs(upper) < wp.abs(lower):
            near = q
        first = direction[1]*near[0]
        second = direction[0]*near[1]
        cross = first-second
        height = wp.abs(cross)
        # Recover the local rounding residuals in length and determinant
        # before forming the support gap, which the profile raises to 40.
        reflected = first-cross
        cross_delta = (first-(cross+reflected))+(reflected-second)
        cross_delta += fma(direction[1],near[0],-first)-fma(direction[0],near[1],-second)
        length_delta = (x2-length2)+y2+fma(x,x,-x2)+fma(y,y,-y2)
        length_delta = (length_delta-fma(segment,segment,-length2))/(real(2)*segment)
        signed_delta = cross_delta if cross >= real(0) else -cross_delta
        depth = (fma(segment,h,-height)+fma(length_delta,h,-signed_delta))/denominator
        c = (height+signed_delta)/denominator
        signed_height = c if cross >= real(0) else -c
        return direction, segment, lower, upper, signed_height, depth

    return fma, endpoint_deficit, project


@lru_cache(None)
def gradient_edge(precision):
    api = functions(precision)
    real, vec = api.real, api.vec
    part, _, _, _, normalization = profiles('w6')
    degree = len(part)
    coefficients = {0: multiply_radius(part, 1)}
    Line = wp.types.vector(1, real)
    Seed = wp.types.vector(3, real)

    @wp.func_native(prepare_source(precision, degree))
    def seed(s: real, c: real, rational: bool) -> Seed: ...

    @wp.func_native(line_source(precision, coefficients, degree, 0, degree))
    def primitive(s: real, c: real, left: real, right: real, kind: int) -> Line: ...

    @wp.func_native(line_source(precision, coefficients, degree, 0, degree, complete=True,
                                physical_deficit=True))
    def complete(s: real, c: real, left: real, right: real, kind: int, normal_deficit: real) -> Line: ...

    @wp.func_native(line_support_source(precision, coefficients, degree, 0, physical_deficit=True))
    def tail(deficit: real, c: real, kind: int, even: bool, normal_deficit: real) -> Line: ...

    _, endpoint_deficit, project = line_geometry(precision)

    @wp.func
    def from_foot(s: real, c: real):
        state = seed(s,c,False)
        return primitive(s,c,state[0],state[1],0)[0]

    @wp.func
    def edge(query: vec, h: real, a: vec, b: vec):
        direction, segment, lower, upper, height, depth = project(query,h,a,b)
        c = wp.abs(height)
        if depth <= real(0):
            return vec()
        cut = wp.sqrt(depth*(real(1)+c))
        lo, hi = wp.max(lower,-cut), wp.min(upper,cut)
        if hi <= lo:
            return vec()
        dl, dh = real(0), real(0)
        if lower > -cut:
            dl = endpoint_deficit(a-query,h)
        if upper < cut:
            dh = endpoint_deficit(b-query,h)
        limit = real(.9)*depth
        value = real(0)
        if lo*hi >= real(0) and wp.max(dl,dh) <= limit:
            begin = tail(dl,c,0,True,depth)[0]
            end = tail(dh,c,0,True,depth)[0]
            value = begin-end if lo >= real(0) else end-begin
        elif lo < real(0) and hi > real(0) and wp.min(dl,dh) <= limit:
            state = seed(cut,c,False)
            half = complete(cut,c,state[0],state[1],0,depth)[0]
            if dl <= limit:
                value += half-tail(dl,c,0,True,depth)[0]
            else:
                value -= from_foot(lo,c)
            if dh <= limit:
                value += half-tail(dh,c,0,True,depth)[0]
            else:
                value += from_foot(hi,c)
        else:
            value = from_foot(hi,c)-from_foot(lo,c)
        coefficient = real(normalization)*value/segment
        return vec(-direction[1]*coefficient,direction[0]*coefficient,real(0))

    return edge


@lru_cache(None)
def scalar_edge(precision,kernel='w6',outer_profile=False,*,power=5):
    """Physical compact scalar flux for addition to the query-wide winding mass."""
    api = functions(precision)
    real, vec = api.real, api.vec
    part, outer, _, vanish, normalization = profiles(kernel,power)
    if outer_profile:
        part = outer
    degree = len(part)
    remaining = tail_coefficients(part,0)
    mass = float(remaining[0])
    coefficients = {0: remaining}
    regular = {0: green(part,0)}
    Seed = wp.types.vector(3,real)
    Line = wp.types.vector(1,real)

    @wp.func_native(prepare_source(precision,degree,positive_kappa=.045,
                                  positive_tolerance=2.**-24 if precision=='float32' else None))
    def seed(s: real, c: real, rational: bool) -> Seed: ...

    @wp.func_native(line_source(precision,regular,degree,0,degree))
    def regular_line(s: real, c: real, left: real, right: real, kind: int) -> Line: ...

    @wp.func_native(support_source(precision,coefficients,vanish+1,physical_deficit=True))
    def tail(deficit: real, c: real, kind: int, normal_deficit: real, physical_scale: real, amplitude: real) -> real: ...

    @wp.func_native(prefix_source(precision,coefficients,degree,physical_deficit=True))
    def prefix(s: real, c: real, left: real, right: real, rational: real,
               kind: int, normal_deficit: real, clipped: bool, physical_scale: real, amplitude: real) -> real: ...

    fma, endpoint_deficit, project = line_geometry(precision)

    @wp.func
    def from_foot(s: real, c: real, depth: real, clipped: bool, scale: real, amplitude: real):
        state = seed(s,c,True)
        return prefix(s,c,state[0],state[1],state[2],0,depth,clipped,scale,amplitude)

    @wp.func
    def compact_tail(s: real, c: real, deficit: real, depth: real, half: real, scale: real, amplitude: real):
        if deficit <= real(0):
            return real(0)
        if deficit <= real(.9)*depth:
            return tail(deficit,c,0,depth,scale,amplitude)
        return half-from_foot(s,c,depth,False,scale,amplitude)

    @wp.func
    def edge(query: vec, h: real, a: vec, b: vec, scale: real):
        direction, segment, lower, upper, height, depth = project(query,h,a,b)
        c = wp.abs(height)
        if depth <= real(0) or c == real(0):
            return real(0)
        cut = wp.sqrt(depth*(real(1)+c))
        lo, hi = wp.max(lower,-cut), wp.min(upper,cut)
        if hi <= lo:
            return real(0)
        dl, dh = real(0), real(0)
        if lower > -cut:
            dl = endpoint_deficit(a-query,h)
        if upper < cut:
            dh = endpoint_deficit(b-query,h)
        exterior = wp.max(dl,dh) <= real(.9)*depth and (lo>=real(0) or hi<=real(0))
        flux = real(0)
        if exterior or c>=real(.3):
            # Form physical units before the vanishing power so a
            # representable physical tail survives a tiny unit-support mass.
            amplitude = c*real(normalization)
            half = real(0)
            if not exterior:
                half = from_foot(cut,c,depth,True,scale,amplitude)
            left = compact_tail(lo,c,dl,depth,half,scale,amplitude)
            right = compact_tail(hi,c,dh,depth,half,scale,amplitude)
            if lo>=real(0):
                flux = left-right
            elif hi<=real(0):
                flux = right-left
            else:
                flux = real(2)*half-left-right
            if height>real(0):
                flux = -flux
        else:
            left_seed = seed(lo,c,False)
            right_seed = seed(hi,c,False)
            integral = (regular_line(hi,c,right_seed[0],right_seed[1],0)[0]
                        -regular_line(lo,c,left_seed[0],left_seed[1],0)[0])
            angle = wp.atan2(height*(hi-lo),fma(height,height,lo*hi))
            flux = (fma(height,integral,-real(mass)*angle)*real(normalization))*scale
        return flux

    return edge


@lru_cache(None)
def hessian_edge(precision,kernel='w6',first_weight=False):
    assert kernel in ('w4','w6') or first_weight and kernel in ('w2','cubic')
    api = functions(precision)
    real, vec = api.real, api.vec
    inner,part,knot,vanish,normalization = profiles(kernel)
    degree = len(part)-2
    # r*(-d(W^5)/dr/r) is the negative Bernstein derivative.
    coefficients = {0: tuple((degree+1)*(a-b) for a,b in zip(part,part[1:]))}
    finite_coefficients = dict(coefficients)
    if kernel=='cubic':
        finite_coefficients[1] = tuple((degree+1)*(a-b)/knot for a,b in zip(inner,inner[1:]))
    Line = wp.types.vector(1,real)
    Seed = wp.types.vector(3,real)

    if first_weight:
        from ._polygon_first_moment import first_edge
        mass_trace = first_edge(precision,kernel,power=5,mass_tail=False)
    Weighted = wp.types.vector(6,real)

    @wp.func_native(prepare_source(precision, degree))
    def seed(s: real, c: real, rational: bool) -> Seed: ...

    @wp.func_native(line_source(precision, finite_coefficients, degree, 0, degree))
    def primitive(s: real, c: real, left: real, right: real, kind: int) -> Line: ...

    @wp.func_native(line_source(precision, coefficients, degree, 0, degree, complete=True,
                                physical_deficit=True,scaled_output=True))
    def complete(s: real, c: real, left: real, right: real, kind: int, normal_deficit: real, physical_scale: real) -> Line: ...

    @wp.func_native(line_support_source(precision, coefficients, degree, 0, physical_deficit=True,scaled_output=True))
    def tail(deficit: real, c: real, kind: int, even: bool, normal_deficit: real, physical_scale: real) -> Line: ...

    @wp.func
    def from_foot(s: real, c: real, scale: real, kind: int):
        state = seed(s,c,False)
        return primitive(s,c,state[0],state[1],kind)[0]*scale

    @wp.func
    def integrate(lo: real, hi: real, c: real, depth: real, cut: real, dl: real, dh: real, scale: real):
        limit = real(.945)*depth
        value = real(0)
        if lo*hi >= real(0) and wp.max(dl,dh) <= limit:
            begin = tail(dl,c,0,True,depth,scale)[0]
            end = tail(dh,c,0,True,depth,scale)[0]
            value = begin-end if lo >= real(0) else end-begin
        elif lo < real(0) and hi > real(0) and wp.min(dl,dh) <= limit:
            state = seed(cut,c,False)
            half = complete(cut,c,state[0],state[1],0,depth,scale)[0]
            if dl <= limit:
                value += half-tail(dl,c,0,True,depth,scale)[0]
            else:
                value -= from_foot(lo,c,scale,0)
            if dh <= limit:
                value += half-tail(dh,c,0,True,depth,scale)[0]
            else:
                value += from_foot(hi,c,scale,0)
        else:
            value = from_foot(hi,c,scale,0)-from_foot(lo,c,scale,0)

        return value

    @wp.func
    def split_at_knot(lo:real,hi:real,c:real,depth:real,cut:real,dl:real,dh:real,scale:real):
        if wp.static(kernel=='cubic'):
            half=real(.5)
            if c<half:
                shell=wp.sqrt((half-c)*(half+c))
                start,stop=wp.max(lo,-shell),wp.min(hi,shell)
                if stop>start:
                    value=from_foot(stop/half,c/half,scale,1)-from_foot(start/half,c/half,scale,1)
                    if start>lo:
                        value += integrate(lo,start,c,depth,cut,dl,half,scale)
                    if stop<hi:
                        value += integrate(stop,hi,c,depth,cut,half,dh,scale)
                    return value
        return integrate(lo,hi,c,depth,cut,dl,dh,scale)

    fma, endpoint_deficit, project = line_geometry(precision)

    polynomial = {
        'cubic': 'T(1)',
        'w2': 'FMA(r,T(4),T(1))',
        'w4': 'FMA(r,FMA(r,T(11.666666666666666),T(6)),T(1))',
        'w6': 'FMA(r,FMA(r,FMA(r,T(32),T(25)),T(8)),T(1))',
    }[kernel]
    endpoint_source = f'''using T=SCALAR;
    if(deficit<=T(0))return T(0);
    T p={polynomial};
    T p2=p*p;
    '''+physical_power_source('(p2*p2)*p','deficit',vanish)

    if kernel=='cubic':
        endpoint_source=endpoint_source.replace('T p=T(1);','''if(r<T(.5)){
            T value=FMA(T(-3)*r*r,T(1)-r,T(.5)),r2=value*value;
            return (r2*r2)*value*physical_scale;
        } T p=T(1);''')
    @wp.func_native(specialize(endpoint_source,precision))
    def endpoint_profile(r: real, deficit: real, physical_scale: real) -> real: ...

    # The first-weight Hessian follows from two symmetric integrations by
    # parts. The tensor below combines the normal derivative, endpoint
    # profiles and scalar line mass before rotating to Cartesian axes.
    @wp.func
    def weighted(query: vec, h: real, a: vec, b: vec, length: real):
        direction, segment, lower, upper, height, depth = project(query,h,a,b)
        c = wp.abs(height)
        if depth<=real(0):
            return Weighted()
        cut = wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(lower,-cut),wp.min(upper,cut)
        if hi<=lo:
            return Weighted()
        dl,dh=real(0),real(0)
        if lower>-cut:
            dl=endpoint_deficit(a-query,h)
        if upper<cut:
            dh=endpoint_deficit(b-query,h)
        scale=real(normalization)*length
        flo=endpoint_profile(wp.length((a-query)/h),dl,scale)
        fhi=endpoint_profile(wp.length((b-query)/h),dh,scale)
        tx,ty=direction[0]/segment,direction[1]/segment
        nx,ny=ty,-tx
        mass=mass_trace(query,h,a,b,length)
        line_mass=-fma(nx,mass[0],ny*mass[1])
        nn=-fma(height*height,split_at_knot(lo,hi,c,depth,cut,dl,dh,scale),line_mass)
        nt=height*(fhi-flo)
        tt=fma(hi,fhi,fma(-lo,flo,-real(2)*line_mass))
        xx = fma(nx*nx,nn,fma(real(2)*nx*tx,nt,tx*tx*tt))
        xy = fma(nx*ny,nn,fma(fma(nx,ty,ny*tx),nt,tx*ty*tt))
        yy = fma(ny*ny,nn,fma(real(2)*ny*ty,nt,ty*ty*tt))
        return Weighted(nx*xx,real(.5)*fma(nx,xy,ny*xx),ny*xy,
                        nx*xy,real(.5)*fma(nx,yy,ny*xy),ny*yy)

    if first_weight:
        return weighted

    @wp.func
    def edge(query: vec, h: real, a: vec, b: vec, length: real):
        direction, segment, lower, upper, height, depth = project(query,h,a,b)
        c = wp.abs(height)
        if depth <= real(0):
            return vec()
        cut = wp.sqrt(depth*(real(1)+c))
        lo, hi = wp.max(lower,-cut), wp.min(upper,cut)
        if hi <= lo:
            return vec()
        dl, dh = real(0), real(0)
        p, q = a-query, b-query
        if lower > -cut:
            dl = endpoint_deficit(p,h)
        if upper < cut:
            dh = endpoint_deficit(q,h)
        scale = real(normalization)*length
        perpendicular = integrate(lo,hi,c,depth,cut,dl,dh,scale)*(-height)
        tangential = endpoint_profile(wp.length(q/h),dh,scale)-endpoint_profile(wp.length(p/h),dl,scale)
        tx, ty = direction[0]/segment, direction[1]/segment
        nx, ny = ty, -tx
        x = fma(tx,tangential,nx*perpendicular)
        y = fma(ty,tangential,ny*perpendicular)
        return vec(nx*x,real(.5)*fma(nx,y,ny*x),ny*y)

    return edge
