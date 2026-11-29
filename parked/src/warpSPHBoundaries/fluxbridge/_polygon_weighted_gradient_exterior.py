"""Compact tensor flux for exterior first-weight Wendland W⁵ gradients."""
from fractions import Fraction
from functools import lru_cache
from math import comb

import warp as wp

from ._polygon_c6_power5 import line_geometry
from ._triangle_power5_terms import first_tail_profiles, literal, physical_power_source, profiles, specialize, support_source


@lru_cache(None)
def weighted_gradient_edge(kernel):
    real,vec=wp.float32,wp.vec3
    Result=wp.vec4
    fma,deficit,project=line_geometry('float32')
    values,_,_,vanish,norm=profiles(kernel)
    remaining,_,_,_,_=first_tail_profiles(kernel)

    def restrict(row):
        values=[]
        while row:
            values.append(row[0])
            row=tuple((a+b)/2 for a,b in zip(row,row[1:]))
        return tuple(values)

    mass_half,remaining_half=restrict(values),restrict(remaining)
    @wp.func_native(support_source('float32',{0:values},vanish,physical_deficit=True))
    def outer_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...
    @wp.func_native(support_source('float32',{0:remaining},vanish+1,physical_deficit=True,reciprocal_orders=(1,3)))
    def outer_remaining(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...
    @wp.func_native(support_source('float32',{0:mass_half},0,physical_deficit=True))
    def inner_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...
    @wp.func_native(support_source('float32',{0:remaining_half},0,physical_deficit=True,reciprocal_orders=(1,3)))
    def inner_remaining(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    def endpoint(coefficients,vanishing,radial_scale):
        n=len(coefficients)-1
        degree=n-vanishing
        source='using T=SCALAR; if(d<=T(0))return T(0);T r=T(1)-d;'
        for i in range(degree+1):
            value=coefficients[i]*Fraction(comb(n,i),comb(degree,i))
            source+=f'T p{i}={literal(value)};'
        for level in range(1,degree+1):
            for i in range(degree+1-level):
                source+=f'p{i}=LERP(p{i},p{i+1},r);'
        source+=physical_power_source(f'{radial_scale}*p0/(r*r)','d',vanishing)
        return specialize(source,'float32')

    @wp.func_native(endpoint(remaining,vanish+1,'T(1)'))
    def outer_value(d:real,physical_scale:real)->real: ...
    @wp.func_native(endpoint(remaining_half,0,'T(4)'))
    def inner_value(d:real,physical_scale:real)->real: ...

    @wp.func
    def tail(d:real,c:real,depth:real,scale:real):
        if d<=real(0):
            return wp.vec2()
        q=outer_remaining(d,c,0,depth,scale,real(1))
        f=outer_mass(d,c,0,depth,scale,real(1))
        return wp.vec2(q[0],fma(real(2),q[1],f))

    @wp.func
    def moment(d:real,half:real,c:real,depth:real,scale:real):
        if half>real(0):
            c2=real(2)*c
            half_depth=real(1)-c2
            q=inner_remaining(half,c2,0,half_depth,scale,real(2))
            f=inner_mass(half,c2,0,half_depth,scale,real(2))
            return tail(real(.5),c,depth,scale)+wp.vec2(q[0],fma(real(8),q[1],f))
        return tail(d,c,depth,scale)

    @wp.func
    def endpoint_value(d:real,half:real,scale:real):
        if half>real(0):
            return inner_value(half,scale)
        return outer_value(d,scale)

    @wp.func
    def edge(q:vec,h:real,a:vec,b:vec,scale:real):
        direction,length,lower,upper,height,depth=project(q,h,a,b)
        if depth<=real(0) or height>=real(0):
            return Result()
        c=wp.abs(height)
        cap=wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(lower,-cap),wp.min(upper,cap)
        if hi<=lo:
            return Result()
        u,v=(a-q)/h,(b-q)/h
        dl,dh=real(0),real(0)
        half_l,half_h=real(0),real(0)
        if lower>-cap:
            dl=deficit(a-q,h)
            half_l=deficit(a-q,h*real(.5))
        if upper<cap:
            dh=deficit(b-q,h)
            half_h=deficit(b-q,h*real(.5))
        physical=real(wp.static(norm))*scale
        begin=moment(dl,half_l,c,depth,physical)
        end=moment(dh,half_h,c,depth,physical)
        t=real(-1) if hi<real(0) else real(1)
        raw=t*(begin-end)
        ul,uh=endpoint_value(dl,half_l,physical),endpoint_value(dh,half_h,physical)
        tx,ty=direction[0]/length,direction[1]/length
        ox,oy=height*ty,-height*tx
        xx=fma(ox*ox,raw[1],fma(tx*tx,raw[0],tx*fma(ox+u[0],ul,-(ox+v[0])*uh)))
        yy=fma(oy*oy,raw[1],fma(ty*ty,raw[0],ty*fma(oy+u[1],ul,-(oy+v[1])*uh)))
        xy=fma(ox*oy,raw[1],fma(tx*ty,raw[0],
                     fma(fma(ox,ty,u[1]*tx),ul,-fma(ox,ty,v[1]*tx)*uh)))
        return c*Result(xx,xy,xy,yy)

    @wp.func
    def eligibility(q:vec,h:real,a:vec,b:vec):
        _direction,_length,lower,upper,height,depth=project(q,h,a,b)
        if depth<=real(0):
            return True,False
        c=wp.abs(height)
        cap=wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(lower,-cap),wp.min(upper,cap)
        if hi<=lo:
            return True,False
        if height>=real(0) or lo*hi<=real(0):
            return False,False
        near=wp.min(wp.abs(lo),wp.abs(hi))
        r=wp.sqrt(fma(c,c,near*near))
        if r<real(.5):
            return real(.5)<=real(.94)*depth and real(.5)-r<=real(.85)*(real(.5)-c),True
        return real(1)-r<=real(.94)*depth,False

    return edge,eligibility
