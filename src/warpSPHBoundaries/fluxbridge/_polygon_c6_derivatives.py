"""Bounded positive C2 and C6 line moments and polynomial boundary traces."""
from functools import lru_cache
from fractions import Fraction
from math import comb, pi
from types import SimpleNamespace

import warp as wp

from ._triangle_power5_terms import elevate, line_source, line_support_source, multiply_radius, prepare_source


@lru_cache(None)
def functions(auxiliary_alphas, with_hessian, kernel='w6'):
    if kernel not in ('w2', 'w6'):
        raise ValueError('positive polynomial traces require Wendland C2 or C6')
    real = wp.float32
    degree = sum(auxiliary_alphas[-1])
    max_power = degree+int(with_hessian)
    norm, radial, N = (7/pi, (1, 4), 5) if kernel == 'w2' else (78/(7*pi), (1, 8, 25, 32), 11)
    radial_degree = len(radial) - 1
    base = tuple(sum((Fraction(radial[p]*comb(radial_degree-p,i-p),comb(N,i))
                      for p in range(len(radial)) if p <= i <= radial_degree), Fraction(0))
                 for i in range(N+1))
    n, bound = N+1, N+1+2*(max_power//2)
    profiles = {0:elevate(multiply_radius(base,1),n)}
    if with_hessian:
        profiles[1] = elevate(tuple(N*(base[i]-base[i+1]) for i in range(N)),n)
    line_type = wp.types.vector(length=max_power+1,dtype=real)
    output_type = wp.types.vector(length=len(auxiliary_alphas)*(5 if with_hessian else 2),dtype=real)
    coefficients = tuple(tuple((u+v, ax-u, ay-v, u, v, comb(ax,u)*comb(ay,v))
                               for u in range(ax+1) for v in range(ay+1)) for ax,ay in auxiliary_alphas)

    @wp.func_native(prepare_source('float32',bound))
    def seed(s:real,c:real,rational:bool)->wp.vec3: ...

    @wp.func_native(line_source('float32',profiles,n,max_power,bound))
    def primitive(s:real,c:real,left:real,right:real,kind:int)->line_type: ...

    @wp.func_native(line_support_source('float32',profiles,n,max_power))
    def tail(deficit:real,c:real,kind:int,even:bool)->line_type: ...

    @wp.func_native('return ::fmaf(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    @wp.func
    def power(x:real,n:int):
        out = real(1)
        for i in range(n):
            out *= x
        return out

    @wp.func
    def edge_tail(s:real,c:real,kind:int):
        r = wp.sqrt(fma(c,c,s*s))
        deficit = wp.max(real(0),fma(-s,s,(real(1)-c)*(real(1)+c))/(real(1)+r))
        return tail(deficit,c,kind,True)

    @wp.func
    def interval(lo:real,hi:real,c:real,lseed:wp.vec3,rseed:wp.vec3,kind:int):
        near,far = wp.min(wp.abs(lo),wp.abs(hi)),wp.max(wp.abs(lo),wp.abs(hi))
        r = wp.sqrt(fma(c,c,near*near))
        if r >= real(.5) and real(1)-r <= real(.9)*(real(1)-c) and lo*hi > real(0):
            value = edge_tail(near,c,kind)-edge_tail(far,c,kind)
            if hi <= real(0):
                for j in range(wp.static(max_power+1)):
                    if wp.static(j%2==1):
                        value[wp.static(j)] = -value[wp.static(j)]
            return value
        return primitive(hi,c,rseed[0],rseed[1],kind)-primitive(lo,c,lseed[0],lseed[1],kind)

    @wp.func
    def edge(p:wp.vec3,q:wp.vec3,t:wp.vec3,height:real):
        out = output_type()
        distance = wp.abs(height)
        if distance>=real(1):
            return out
        limit = wp.sqrt((real(1)-distance)*(real(1)+distance))
        lo = wp.max(fma(t[0],p[0],t[1]*p[1]),-limit)
        hi = wp.min(fma(t[0],q[0],t[1]*q[1]),limit)
        if hi<=lo:
            return out
        lseed,rseed = seed(lo,distance,False),seed(hi,distance,False)
        values = interval(lo,hi,distance,lseed,rseed,0)
        slopes = line_type()
        if wp.static(with_hessian):
            slopes = interval(lo,hi,distance,lseed,rseed,1)
        nx,ny = t[1],-t[0]
        ox,oy = height*nx,height*ny
        for a in range(wp.static(len(auxiliary_alphas))):
            value, perp, tangent = real(0), real(0), real(0)
            for term in range(wp.static(len(coefficients[a]))):
                coefficient = real(wp.static(coefficients[a][term][5]))
                coefficient *= power(ox,wp.static(coefficients[a][term][1]))*power(oy,wp.static(coefficients[a][term][2]))
                coefficient *= power(t[0],wp.static(coefficients[a][term][3]))*power(t[1],wp.static(coefficients[a][term][4]))
                j = wp.static(coefficients[a][term][0])
                value = fma(coefficient,values[j],value)
                if wp.static(with_hessian):
                    perp = fma(coefficient,slopes[j],perp)
                    tangent = fma(coefficient,slopes[j+1],tangent)
            out[wp.static(2*a)] = -real(norm)*nx*value
            out[wp.static(2*a+1)] = -real(norm)*ny*value
            if wp.static(with_hessian):
                xx = -real(norm)*fma(nx*height,perp,t[0]*tangent)
                yy = -real(norm)*fma(ny*height,perp,t[1]*tangent)
                b = wp.static(2*len(auxiliary_alphas)+3*a)
                out[b] = nx*xx
                out[b+1] = real(.5)*fma(nx,yy,ny*xx)
                out[b+2] = ny*yy
        return out

    return SimpleNamespace(edge=edge,output_type=output_type)
