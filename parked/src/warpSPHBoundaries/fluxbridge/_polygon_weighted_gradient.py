"""Compact weighted traces of the fifth power and its remaining radial mass."""
from fractions import Fraction
from functools import lru_cache
from math import comb

import warp as wp

from ._polygon_c6_power5 import line_geometry
from ._polygon_first_moment import first_edge
from ._triangle_power5_terms import (
    _tail_profiles, first_tail_profiles, literal, physical_power_source, specialize,
)
from .wp_func import functions


@lru_cache(None)
def edge_function(precision,kernel,mass_tail=False):
    api = functions(precision)
    real,vec = api.real,api.vec
    fma,endpoint_deficit,project = line_geometry(precision)
    line_gradient = first_edge(precision,kernel,power=5,mass_tail=mass_tail)
    profile = first_tail_profiles(kernel)
    if mass_tail:
        profile = _tail_profiles(*profile)
    inner, tail, knot, vanish, normalizer = profile
    degree = len(tail)-1
    remainder = degree-vanish
    norm = Fraction(normalizer)

    # The outer endpoint trace factors Q(r)=(1-r)^B P(r).
    source = 'using T=SCALAR; if(d<=T(0)) return T(0); T r=T(1)-d;\n'
    for i in range(remainder+1):
        coefficient = norm*tail[i]*Fraction(comb(degree,i),comb(remainder,i))
        source += f'T p{i}={literal(coefficient)};\n'
    for order in range(1,remainder+1):
        for i in range(remainder+1-order):
            source += f'p{i}=LERP(p{i},p{i+1},r);\n'
    if kernel=='cubic':
        index=tuple(range(len(inner)))
        source += 'if(r<T(0.5)) { T t=T(2)*r;\n'
        for i in index:
            source += f'T q{i}={literal(norm*inner[i])};\n'
        for order in range(1,len(inner)):
            for i in index[:-order]:
                source += f'q{i}=LERP(q{i},q{i+1},t);\n'
        source += 'return q0*physical_scale; }\n'
    source += physical_power_source('p0','d',vanish)

    @wp.func_native(specialize(source,precision))
    def remaining(d:real,physical_scale:real)->real: ...

    Tensor = wp.types.vector(4,real)

    @wp.func
    def edge(query:vec,h:real,a:vec,b:vec,scale:real):
        direction,length,lower,upper,height,depth = project(query,h,a,b)
        nx,ny = direction[1]/length,-direction[0]/length
        normal_x,normal_y = nx*height,ny*height
        # The tangential trace of s W⁵ is the endpoint Q difference.
        tangent_q = (remaining(endpoint_deficit(a-query,h),scale)
                    -remaining(endpoint_deficit(b-query,h),scale))/length
        tx,ty = direction[0]*tangent_q,direction[1]*tangent_q
        normal_flux = line_gradient(query,h,a,b,scale)
        xy = fma(normal_x,normal_flux[1],-ny*tx)
        yx = fma(normal_y,normal_flux[0],-nx*ty)
        mixed = real(.5)*(xy+yx)
        return Tensor(fma(normal_x,normal_flux[0],-nx*tx),mixed,mixed,
                      fma(normal_y,normal_flux[1],-ny*ty))

    return edge


@lru_cache(None)
def full_chord_gradient(precision,kernel):
    # Direct support tail for a query in solid whose support meets only
    # fully clipped, separated wall chords. All contributions are small
    # exterior integrals, with no subtraction of a full support mass.
    from ._polygon_c6_power5 import scalar_edge

    api=functions(precision)
    real,vec=api.real,api.vec
    Tensor=wp.types.vector(4,real)
    fma,_,project=line_geometry(precision)
    edge_mass=scalar_edge(precision,kernel,outer_profile=kernel=='cubic')
    line_mass=first_edge(precision,kernel,power=5,mass_tail=False)

    @wp.func
    def edge(query:vec,h:real,a:vec,b:vec,scale:real):
        direction,segment,lo,hi,height,depth=project(query,h,a,b)
        if depth<=real(0):
            return Tensor(),True,False
        c=wp.abs(height)
        cap=wp.sqrt(depth*(real(1)+c))
        if wp.min(hi,cap)<=wp.max(lo,-cap):
            return Tensor(),True,False
        if height<real(.5) or lo>-cap or hi<cap:
            return Tensor(),False,False
        tx,ty=direction[0]/segment,direction[1]/segment
        nx,ny=ty,-tx
        line=line_mass(query,h,a,b,scale)
        core=-fma(nx,line[0],ny*line[1])
        tangential=-edge_mass(query,h,a,b,scale)
        normal=fma(height,core,tangential)
        xx=fma(nx*nx,normal,tx*tx*tangential)
        xy=fma(nx*ny,normal,tx*ty*tangential)
        yy=fma(ny*ny,normal,ty*ty*tangential)
        return Tensor(xx,xy,xy,yy),True,True

    return edge


@lru_cache(None)
def period_cubic_gradient(precision):
    # The scalar compact flux integrates U=Q/r². Integration by parts gives
    # both diagonal tensor moments using that flux, the scalar trace and
    # the endpoint terms. Reuse the outer profile across the support and
    # replace its inner contribution at the actual cubic knot.
    from ._polygon_c6_power5 import scalar_edge
    from ._triangle_power5_terms import prefix_source, prepare_source

    api=functions(precision)
    real,vec=api.real,api.vec
    Tensor=wp.types.vector(4,real)
    fma,deficit,project=line_geometry(precision)
    mass=scalar_edge(precision,'cubic',outer_profile=True)
    line_mass=first_edge(precision,'cubic',power=5,mass_tail=False)
    inner,outer,_knot,vanish,norm=first_tail_profiles('cubic')
    degree=len(inner)-2
    Seed=wp.types.vector(3,real)

    @wp.func_native(prepare_source(precision,degree,positive_kappa=.045,
                                  positive_tolerance=2.**-24 if precision=='float32' else None))
    def seed(s:real,c:real,rational:bool)->Seed: ...

    @wp.func_native(prefix_source(precision,{0:outer},degree,physical_deficit=True))
    def outer_line(s:real,c:real,left:real,right:real,rational:real,kind:int,
                   normal_deficit:real,clipped:bool,physical_scale:real,amplitude:real)->real: ...

    @wp.func_native(prefix_source(precision,{0:inner},degree,physical_deficit=True))
    def inner_line(s:real,c:real,left:real,right:real,rational:real,kind:int,
                   normal_deficit:real,clipped:bool,physical_scale:real,amplitude:real)->real: ...

    endpoint = 'using T=SCALAR; if(d<=T(0))return T(0);'
    endpoint += 'T r=T(1)-d; if(r<T(.5)) {T u=T(2)*r;'
    n=len(inner)
    for i,value in enumerate(inner):
        endpoint+=f'T p{i}={literal(value*Fraction(norm))};'
    for level in range(1,n):
        for i in range(n-level):
            endpoint+=f'p{i}=LERP(p{i},p{i+1},u);'
    endpoint += 'return (p0/(r*r))*physical_scale;}'
    endpoint += physical_power_source(f'({literal(Fraction(norm)/272)}*FMA(T(16),r,T(1)))/(r*r)',
                                      'd',vanish)

    @wp.func_native(specialize(endpoint,precision))
    def u(d:real,physical_scale:real)->real: ...

    @wp.func
    def correction(s:real,c:real,scale:real):
        half=real(.5)
        amplitude=real(wp.static(norm))
        outside=seed(s,c,True)
        inside=seed(s/half,c/half,True)
        outer_value=outer_line(s,c,outside[0],outside[1],outside[2],0,real(1)-c,False,scale,amplitude)
        inner_value=inner_line(s/half,c/half,inside[0],inside[1],inside[2],0,
                              real(1)-c/half,False,scale,amplitude/half)
        diff=inner_value-outer_value
        return -diff if s<real(0) else diff

    @wp.func
    def edge(q:vec,h:real,a:vec,b:vec,scale:real,orientation:real):
        direction,segment,lower,upper,height,depth=project(q,h,a,b)
        if depth<=real(0):
            return Tensor(),True,False
        c=wp.abs(height)
        cap=wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(lower,-cap),wp.min(upper,cap)
        if hi<=lo:
            return Tensor(),True,False
        if c<real(.125):
            # Use the regular kernel trace close to the pole of U.
            return Tensor(),False,False
        dl,dh=real(0),real(0)
        if lower>-cap:
            dl=deficit(a-q,h)
        if upper<cap:
            dh=deficit(b-q,h)
        vl,vr=u(dl,scale),u(dh,scale)
        factor=orientation*height
        flux=-orientation*mass(q,h,a,b,scale)
        half=real(.5)
        if c<half:
            split=wp.sqrt((half-c)*(half+c))
            begin,end=wp.max(-split,lo),wp.min(split,hi)
            if end>begin:
                flux+=factor*(correction(end,c,scale)-correction(begin,c,scale))
        tx,ty=direction[0]/segment,direction[1]/segment
        nx,ny=ty,-tx
        trace=line_mass(q,h,a,b,scale)
        core=-fma(nx,trace[0],ny*trace[1])
        boundary=factor*fma(hi,vr,-lo*vl)
        nn=fma(factor,core,flux+boundary)
        nt=factor*height*(vl-vr)
        tt=flux-boundary
        xx=fma(nx*nx,nn,fma(real(2)*nx*tx,nt,tx*tx*tt))
        xy=fma(nx*ny,nn,fma(fma(nx,ty,ny*tx),nt,tx*ty*tt))
        yy=fma(ny*ny,nn,fma(real(2)*ny*ty,nt,ty*ty*tt))
        return Tensor(xx,xy,xy,yy),True,True

    return edge
