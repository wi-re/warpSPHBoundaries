"""Compact exterior flux for first-weight W⁵ Hessians."""
from fractions import Fraction
from functools import lru_cache
from math import comb

import warp as wp

from ._polygon_c6_power5 import line_geometry
from ._triangle_power5_terms import literal, physical_power_source, polynomial, profiles, specialize, support_source


@lru_cache(None)
def weighted_hessian_edge(kernel,physical_half=False):
    assert kernel in ('w2','w4','w6','cubic')
    real,vec=wp.float32,wp.vec3
    Four=wp.vec4
    Hess=wp.types.vector(6,real)
    fma,deficit,project=line_geometry('float32')
    inner,values,knot,vanish,norm = profiles(kernel)
    degree=len(values)-1
    slope=tuple(degree*(a-b) for a,b in zip(values,values[1:]))
    primitive=tuple(sum(values[i:])/(degree+1) for i in range(degree+2))
    def restrict(row):
        left=[]
        while row:
            left.append(row[0])
            row=tuple(Fraction(1,2)*(a+b) for a,b in zip(row,row[1:]))
        return tuple(left)

    if kernel=='cubic':
        inner_mass_coeffs = inner
        inner_slope_coeffs = tuple(degree*(a-b)/knot for a,b in zip(inner,inner[1:]))
        n = len(primitive)-1
        outer_knot = sum(value*comb(n,i)*knot**i*(1-knot)**(n-i)
                         for i,value in enumerate(primitive))
        inner_primitive_coeffs = tuple(knot*sum(inner[i:])/(degree+1)+outer_knot
                                       for i in range(degree+2))
    else:
        inner_mass_coeffs = restrict(values)
        inner_slope_coeffs = restrict(slope)
        inner_primitive_coeffs = restrict(primitive)

    @wp.func_native(support_source('float32',{0:values},vanish,
                                        physical_deficit=True,reciprocal_orders=(1, 3)))
    def outer_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    @wp.func_native(support_source('float32',{0:primitive},vanish+1,
                                        physical_deficit=True,reciprocal_orders=(2, 4)))
    def outer_primitive(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    @wp.func_native(support_source('float32',{0:slope},vanish-1,
                                        physical_deficit=True,reciprocal_orders=(2,)))
    def outer_slope(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...

    @wp.func_native(support_source('float32',{0:inner_mass_coeffs},0,
                                        physical_deficit=True,reciprocal_orders=(1, 3)))
    def inner_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    @wp.func_native(support_source('float32',{0:inner_primitive_coeffs},0,
                                        physical_deficit=True,reciprocal_orders=(2, 4)))
    def inner_primitive(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    @wp.func_native(support_source('float32',{0:inner_slope_coeffs},0,
                                        physical_deficit=True,reciprocal_orders=(2,)))
    def inner_slope(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...

    def endpoint_source(values,vanish):
        n=len(values)-1
        m=n-vanish
        code='using T=SCALAR; if(d<=T(0))return T(0);T r=T(1)-d;'
        for i in range(m+1):
            code+=f'T a{i}={literal(values[i]*Fraction(comb(n,i),comb(m,i)))};'
        for k in range(1,m+1):
            for i in range(m+1-k):
                code+=f'a{i}=LERP(a{i},a{i+1},r);'
        code+=physical_power_source('a0','d',vanish)
        return specialize(code,'float32')

    @wp.func_native(endpoint_source(values,vanish))
    def shape(d:real,physical_scale:real)->real: ...
    @wp.func_native(endpoint_source(primitive,vanish+1))
    def remaining(d:real,physical_scale:real)->real: ...
    if kernel=='cubic' or physical_half:
        @wp.func_native(endpoint_source(inner_mass_coeffs,0))
        def inner_shape(d:real,physical_scale:real)->real: ...
        @wp.func_native(endpoint_source(inner_primitive_coeffs,0))
        def inner_remaining(d:real,physical_scale:real)->real: ...

    @wp.func
    def endpoint_shape(d:real,half:real,scale:real):
        if wp.static(kernel=='cubic' or physical_half):
            if half>real(0):
                return inner_shape(half,scale)
        return shape(d,scale)

    @wp.func
    def endpoint_remaining(d:real,half:real,scale:real):
        if wp.static(kernel=='cubic' or physical_half):
            if half>real(0):
                return inner_remaining(half,scale)
        return remaining(d,scale)

    source='using T=SCALAR;auto power=[](T x,int n){T y=T(1);for(int j=0;j<n;++j)y*=x;return y;};'
    source+='T ox=height*ty,oy=-height*tx; wp::vec_t<6,T> output;'
    source+=r'''auto cubic_trace=[&](T offset,T tangent){
        if(wp::abs(tangent)>=wp::abs(offset)){
            if(tangent==T(0))return T(0);
            T u=offset/tangent, v=FMA(strong[0],u,T(3)*strong[1]);
            v=FMA(v,u,T(3)*strong[2]);
            return (tangent*tangent*tangent)*FMA(v,u,strong[3]);
        }
        T u=tangent/offset, v=FMA(strong[3],u,T(3)*strong[2]);
        v=FMA(v,u,T(3)*strong[1]);
        return (offset*offset*offset)*FMA(v,u,strong[0]);
    };'''

    # Group endpoint terms before forming the rotated Cartesian diagonals.
    if physical_half:
        source+=r"""auto diagonal=[&](T o,T t){
            T t2=t*t, o2=o*o;
            T first=FMA(T(-3),t2,T(1))*o*weak[0];
            T second=FMA(T(-2),t2,T(1))*t*weak[1];
            T lo_poly=FMA(t*lo,FMA(t,lo,T(3)*o),T(3)*o2);
            T hi_poly=FMA(t*hi,FMA(t,hi,T(3)*o),T(3)*o2);
            T endpoint=t*FMA(hi_poly,ah,-lo_poly*al);
            return FMA(-o*o2,strong[0],first+second+endpoint);
        };"""
    for i,a in enumerate((0,1)):
        for k,(j,l) in enumerate(((0,0),(0,1),(1,1))):
            alpha=((a,j,l).count(0),(a,j,l).count(1))
            if alpha==(3,0):
                term = 'diagonal(ox,tx)' if physical_half else 'FMA(ox,weak[0],FMA(tx,weak[1],-cubic_trace(ox,tx)))'
            elif alpha==(0,3):
                term = 'diagonal(oy,ty)' if physical_half else 'FMA(oy,weak[0],FMA(ty,weak[1],-cubic_trace(oy,ty)))'
            else:
                term = '-'+polynomial(alpha,'strong')
                if j==l:
                    term += '+'+polynomial((1-a,a),'weak')
            source+=f'output[{3*i+k}]=height*({term});'
    source+='return output;'
    if physical_half:
        @wp.func_native(specialize(source,'float32'))
        def contract_diagonal(weak:wp.vec2,strong:Four,height:real,tx:real,ty:real,
                              lo:real,hi:real,al:real,ah:real)->Hess: ...
    else:
        @wp.func_native(specialize(source,'float32'))
        def contract(weak:wp.vec2,strong:Four,height:real,tx:real,ty:real)->Hess: ...

    # A = f/r² + P/r³ and B = -f'/r³ + 3f/r⁴ + 3P/r⁵.
    # The radius in the measure lands in the reciprocal orders below.
    @wp.func
    def tail(d:real,c:real,depth:real,scale:real):
        if d<=real(0):
            return wp.vec2()
        mass=outer_mass(d,c,0,depth,scale,real(1))
        primitive=outer_primitive(d,c,0,depth,scale,real(1))
        slope=outer_slope(d,c,0,depth,scale,real(1))
        return wp.vec2(mass[0]+primitive[0],fma(real(3),mass[1]+primitive[1],slope))

    # The inner radius is half the original one. A moment of reciprocal
    # order j has an additional 2^j from the rescaled radial measure.
    @wp.func
    def half_tail(d:real,c:real,depth:real,scale:real):
        if d<=real(0):
            return wp.vec2()
        mass=inner_mass(d,c,0,depth,scale,real(2))
        primitive=inner_primitive(d,c,0,depth,scale,real(4))
        slope=inner_slope(d,c,0,depth,scale,real(4))
        return wp.vec2(mass[0]+primitive[0],fma(real(12),mass[1]+primitive[1],slope))

    @wp.func
    def endpoint_integral(d:real,half:real,c:real,depth:real,scale:real):
        if wp.static(kernel=='cubic' or physical_half):
            if half>real(0) and c<real(.5):
                return tail(real(.5),c,depth,scale)+half_tail(half,real(2)*c,fma(real(-2),c,real(1)),scale)
            return tail(d,c,depth,scale)
        if d>real(.94)*depth and d>real(.5) and c<real(.5):
            return tail(real(.5),c,depth,scale)+half_tail(fma(real(2),d,real(-1)),real(2)*c,fma(real(-2),c,real(1)),scale)
        return tail(d,c,depth,scale)

    @wp.func
    def edge(q:vec,h:real,first:vec,last:vec,scale:real):
        v,length,lower,upper,height,depth=project(q,h,first,last)
        c=wp.abs(height)
        if depth<=real(0) or height>=real(0):
            return Hess()
        cap=wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(lower,-cap),wp.min(upper,cap)
        if hi<=lo or lo*hi<=real(0):
            return Hess()
        dl,dh=real(0),real(0)
        half_l,half_h=real(0),real(0)
        if lower>-cap:
            dl=deficit(first-q,h)
            if wp.static(kernel=='cubic' or physical_half):
                # Preserve the actual half-radius knot in physical coordinates.
                half_l=deficit(first-q,h*real(.5))
        if upper<cap:
            dh=deficit(last-q,h)
            if wp.static(kernel=='cubic' or physical_half):
                half_h=deficit(last-q,h*real(.5))
        sign = real(-1) if hi<real(0) else real(1)
        physical_scale = real(wp.static(norm))*scale
        integrals = sign*(endpoint_integral(dl,half_l,c,depth,physical_scale)-endpoint_integral(dh,half_h,c,depth,physical_scale))
        rl,rh=real(1)-dl,real(1)-dh
        if wp.static(physical_half):
            if half_l>real(0):
                rl=real(.5)*(real(1)-half_l)
            if half_h>real(0):
                rh=real(.5)*(real(1)-half_h)
        plo,phi=endpoint_remaining(dl,half_l,physical_scale)/rl,endpoint_remaining(dh,half_h,physical_scale)/rh
        al,ah=(endpoint_shape(dl,half_l,physical_scale)+plo)/(rl*rl),(endpoint_shape(dh,half_h,physical_scale)+phi)/(rh*rh)
        # d(P/r)/ds = -s A and dA/ds = -s B. Integrate the higher
        # tangential moments using these endpoint derivatives.
        q0,q1=integrals[0],plo-phi
        m0,m1=integrals[1],al-ah
        m2=q0-fma(hi,ah,-lo*al)
        m3=fma(lo*lo,al,-hi*hi*ah)+real(2)*q1
        if wp.static(physical_half):
            return contract_diagonal(wp.vec2(q0,q1),Four(m0,m1,m2,m3),height,v[0]/length,v[1]/length,lo,hi,al,ah)
        else:
            return contract(wp.vec2(q0,q1),Four(m0,m1,m2,m3),height,v[0]/length,v[1]/length)

    @wp.func
    def eligibility(q:vec,h:real,first:vec,last:vec):
        _direction,_length,lower,upper,height,depth=project(q,h,first,last)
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
        radius=wp.sqrt(fma(c,c,near*near))
        full_depth=real(1)-radius
        if full_depth<=real(.94)*depth and (wp.static(kernel!='cubic' and not physical_half) or radius>=real(.5)):
            return True,radius<real(.5) or radius>=real(.75)
        if radius>=real(.5) or real(.5)>real(.94)*depth:
            return False,False
        return real(.5)-radius<=real(.85)*(real(.5)-c),True

    return edge,eligibility
