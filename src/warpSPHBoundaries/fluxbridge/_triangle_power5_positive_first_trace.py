"""Positive interval evaluation of selected FP32 fifth-power first tails."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from types import SimpleNamespace

import warp as wp

from ._triangle_power5_terms import first_tail_profiles, literal


def _multiply_quadratic(polynomial, degree, factor):
    """Emit an in-place, descending Bernstein product with a quadratic."""
    denominator = (degree+2)*(degree+1)
    lines = []
    for i in range(degree+2,-1,-1):
        coefficients = ((degree+2-i)*(degree+1-i),2*i*(degree+2-i),i*(i-1))
        terms = [f'{literal(F(value,denominator))}*{factor}[{shift}]*{polynomial}{i-shift}'
                 for shift,value in enumerate(coefficients) if value and 0<=i-shift<=degree]
        declare = 'T ' if i>degree else ''
        lines.append(f'{declare}{polynomial}{i}='+'+'.join(terms)+';\n')
    return ''.join(lines)


def _source(kernel,tangent_degree,normal_columns):
    _,tail,_,vanish,normalizer = first_tail_profiles(kernel)
    tail_degree = len(tail)-1
    top = tail_degree-vanish
    coefficients = tuple(c*comb(tail_degree,i) for i,c in enumerate(tail[:top+1]))
    degree = 2*(tail_degree+tangent_degree+1)
    pole = degree//2+1
    center = degree//2-1
    remaining = degree-2*(vanish+1)
    code=f'''
using T=float;
constexpr int degree={degree},pole={pole},center={center};
T r0=::sqrtf(::fmaf(c,c,lo*lo)),r1=::sqrtf(::fmaf(c,c,hi*hi));
T near_plus=r0+lo;
if(hi<=lo||near_plus<=T(0))return wp::vec_t<2,T>(T(0));
T stretch=(hi-lo)*(T(1)+(hi+lo)/(r0+r1))/near_plus,right=T(1)+stretch;
if(stretch>T(.251))return wp::vec_t<2,T>(T(NAN));
T bend=near_plus*stretch*stretch*T(.25);
T r[3]={{r0,::fmaf(T(.5),r0+r1*right,-bend),r1*right}};
T g0=left_deficit,g2=right_deficit*right;
T g[3]={{g0,::fmaf(T(.5),g0+g2,bend),g2}};
auto coordinate=[&](T offset,T tangent,T* v){{
    T a=::fmaf(tangent,lo,offset),b=::fmaf(tangent,hi,offset)*right;
    T sign=a+b<T(0)?T(-1):T(1);
    v[0]=wp::max(T(0),sign*a);
    v[1]=wp::max(T(0),sign*::fmaf(-tangent,bend,T(.5)*(a+b)));
    v[2]=wp::max(T(0),sign*b);
}};
T x[3],y[3];coordinate(x0,tx,x);coordinate(y0,ty,y);
T ratio=stretch/right;
auto middle=[&](int i){{return ::fmaf(stretch,T(i+2-pole),T(2*(i+1)-degree));}};
T factor=right,power=T(1);
for(int exponent=pole;exponent;exponent>>=1){{
    if(exponent&1)power*=factor;
    factor*=factor;
}}
T base=T(1)/(T(degree+1)*power);
T left=base,right_term=base,left_sum=base,right_sum=base;
bool bounded=false;
for(int k=0;k<96;++k){{
    T term=ratio*T(pole+k)/(T(k+1)*T(degree+2+k));
    left*=term*T(degree-center+1+k);
    right_term*=term*T(degree-center+k);
    left_sum+=left;right_sum+=right_term;
    T upper=ratio*T(pole+k)/T(k+1);
    if(upper<T(1)&&left<=T(1e-8)*(T(1)-upper)*left_sum&&right_term<=T(1e-8)*(T(1)-upper)*right_sum){{
        bounded=true;break;
    }}
}}
if(!bounded)return wp::vec_t<2,T>(T(NAN));
T w{center}=left_sum,w{center+1}=right_sum;
'''
    # Sweep out from the two seeds in the direction of positive coefficients.
    for j in range(center,degree-1):
        code+=f'T w{j+2}=::fmaf(T({degree-j}),w{j},middle({j})*w{j+1})/(T({j+2})*right);\n'
    for j in range(center-1,-1,-1):
        code+=f'T w{j}=::fmaf(-middle({j}),w{j+1},T({j+2})*right*w{j+2})/T({degree-j});\n'

    # Contract the radial Jacobian and common support power before either
    # Cartesian trace. Each coefficient is a named scalar in the native body.
    for old,factor in ((degree,'r'),*((d,'g') for d in range(degree-2,remaining,-2))):
        denominator=old*(old-1)
        for i in range(old-1):
            a,b,c=(F((old-i)*(old-i-1),denominator),F(2*(i+1)*(old-i-1),denominator),F((i+1)*(i+2),denominator))
            code+=f'w{i}=::fmaf({literal(a)}*{factor}[0],w{i},::fmaf({literal(b)}*{factor}[1],w{i+1},{literal(c)}*{factor}[2]*w{i+2}));\n'

    code+='wp::vec_t<2,T> result(T(0));\n'
    for axis,(factor,normal) in enumerate(zip(('x','y'),normal_columns)):
        code+='{\n'+f'T p0={literal(coefficients[-1])},u0=T(1);\n'
        current=0
        for coefficient in reversed(coefficients[:-1]):
            code+=_multiply_quadratic('p',current,'r')+_multiply_quadratic('u',current,'g')
            current+=2
            for j in range(current+1):
                code+=f'p{j}=::fmaf({literal(coefficient)},u{j},p{j});\n'
        for _ in range(tangent_degree):
            code+=_multiply_quadratic('p',current,factor)
            current+=2
        assert current==remaining
        code+='T sum=T(0),error=T(0);\n'
        for j in range(remaining+1):
            code+=f'{{T v=::fmaf(p{j},w{j},-error),next=sum+v;error=(next-sum)-v;sum=next;}}\n'
        code+=f'result[{axis}]=-sum*{normal}*stretch*T({normalizer!r});}}\n'
    return code+'return result;'


@wp.func_native('return ::fmaf(a,b,c);')
def _fma(a:wp.float32,b:wp.float32,c:wp.float32)->wp.float32: ...


@wp.func
def _radius_plus(c:wp.float32,s:wp.float32):
    return wp.sqrt(_fma(c,c,s*s))+s


@wp.func
def _deficit_at(s:wp.float32,lo:wp.float32,hi:wp.float32,
                dl:wp.float32,dh:wp.float32,c:wp.float32):
    if s==lo:
        return dl
    if s==hi:
        return dh
    width=hi-lo
    a=(s-lo)/width
    b=wp.float32(1)-a
    # The squared radial deficit is positive at both endpoints and bends
    # upward by a(1-a) times the square of the tangential interval.
    gap=b*dl*(wp.float32(2)-dl)+a*dh*(wp.float32(2)-dh)+a*b*width*width
    return gap/(wp.float32(1)+wp.sqrt(_fma(c,c,s*s)))


_edge=wp.types.vector(length=7,dtype=wp.float32)


@wp.func
def _physical_deficit(p:wp.vec3,h:wp.float32):
    x=wp.max(wp.abs(p[0]),wp.abs(p[1]))
    y=wp.min(wp.abs(p[0]),wp.abs(p[1]))
    radius=wp.sqrt(_fma(x,x,y*y))
    gap=_fma(h-x,h+x,-y*y)
    return wp.max(wp.float32(0),gap/(h*(h+radius)))


@wp.func
def _edge_coordinates(a:wp.vec3,b:wp.vec3,q:wp.vec3,h:wp.float32):
    d=b-a
    p=a-q
    z=b-q
    length=wp.sqrt(_fma(d[0],d[0],d[1]*d[1]))
    den=length*h
    unit=d/length
    lo=_fma(d[0],p[0],d[1]*p[1])/den
    hi=_fma(d[0],z[0],d[1]*z[1])/den
    near=p
    if wp.dot(z,z)<wp.dot(p,p):
        near=z
    cross=d[0]*near[1]
    height=(_fma(d[1],near[0],-cross)-_fma(d[0],near[1],-cross))/den
    c=wp.abs(height)
    if c>=wp.float32(1):
        return _edge(height,unit[0],unit[1],wp.float32(0),wp.float32(0),wp.float32(0),wp.float32(0))
    cut=wp.sqrt((wp.float32(1)-c)*(wp.float32(1)+c))
    dl=_physical_deficit(p,h) if lo>-cut else wp.float32(0)
    dh=_physical_deficit(z,h) if hi<cut else wp.float32(0)
    return _edge(height,unit[0],unit[1],wp.max(lo,-cut),wp.min(hi,cut),dl,dh)


@lru_cache(None)
def functions(kernel):
    assert kernel in ('w2','cubic')
    tangent_degree=6 if kernel=='w2' else 8
    normal_columns=('nx','ny') if kernel=='w2' else ('ny','nx')

    @wp.func_native(_source(kernel,tangent_degree,normal_columns))
    def _segment(c:wp.float32,lo:wp.float32,hi:wp.float32,
                 x0:wp.float32,y0:wp.float32,tx:wp.float32,ty:wp.float32,
                 nx:wp.float32,ny:wp.float32,left_deficit:wp.float32,right_deficit:wp.float32)->wp.vec2: ...



    @wp.func
    def _trace_interval(c:wp.float32,lo:wp.float32,hi:wp.float32,offset:wp.vec2,
                        tangent:wp.vec2,normal:wp.vec2,dl:wp.float32,dh:wp.float32):
        total=wp.vec2()
        if hi>lo:
            xsplit=lo
            ysplit=lo
            if tangent[0]!=wp.float32(0):
                xsplit=wp.clamp(-offset[0]/tangent[0],lo,hi)
            if tangent[1]!=wp.float32(0):
                ysplit=wp.clamp(-offset[1]/tangent[1],lo,hi)
            first=wp.min(xsplit,ysplit)
            second=wp.max(xsplit,ysplit)
            begin=lo
            for piece in range(3):
                end=first if piece==0 else second if piece==1 else hi
                if end>begin:
                    t0=_radius_plus(c,begin)
                    t1=_radius_plus(c,end)
                    for _ in range(8):
                        t=wp.min(t1,t0*wp.float32(1.25))
                        upper=end if t==t1 else wp.float32(.5)*_fma(-c,c/t,t)
                        if upper>begin:
                            left=_deficit_at(begin,lo,hi,dl,dh,c)
                            right=_deficit_at(upper,lo,hi,dl,dh,c)
                            total+=_segment(c,begin,upper,offset[0],offset[1],tangent[0],tangent[1],
                                            normal[0],normal[1],left,right)
                        if t==t1:
                            break
                        begin=upper
                        t0=_radius_plus(c,begin)
                begin=end
        return total



    @wp.func
    def admissible(facets:wp.array2d(dtype=wp.vec3),first:int,last:int,q:wp.vec3,h:wp.float32):
        outside=bool(False)
        for side in range(first,last):
            p=facets[side,0]-q
            d=facets[side,1]-facets[side,0]
            outside=outside or _fma(d[1],p[0],-d[0]*p[1])<wp.float32(0)
        if not outside:
            return False
        valid=last-first==3
        for side in range(first,last):
            edge=_edge_coordinates(facets[side,0],facets[side,1],q,h)
            c=wp.abs(edge[0])
            lo=edge[3];hi=edge[4]
            if hi>lo:
                if wp.static(kernel=='cubic'):
                    # The usual split-knot primitive handles the inner disk.
                    closest=wp.clamp(wp.float32(0),lo,hi)
                    valid=valid and _fma(c,c,closest*closest)>=wp.float32(.25)
                for direction in range(2):
                    begin=wp.max(wp.float32(0),lo)
                    end=hi
                    if direction==1:
                        begin=wp.max(wp.float32(0),-hi)
                        end=-lo
                    if end>begin:
                        near=_radius_plus(c,begin)
                        valid=valid and near>wp.float32(0) and _radius_plus(c,end)<=wp.float32(5.9)*near
        return valid


    @wp.func
    def weights(facets:wp.array2d(dtype=wp.vec3),first:int,last:int,q:wp.vec3,h:wp.float32):
        total=wp.vec2()
        error=wp.vec2()
        for side in range(first,last):
            edge=_edge_coordinates(facets[side,0],facets[side,1],q,h)
            c=wp.abs(edge[0])
            lo=edge[3];hi=edge[4]
            tangent=wp.vec2(edge[1],edge[2])
            normal=wp.vec2(edge[2],-edge[1])
            if hi>lo:
                offset=normal*edge[0]
                dl=edge[5];dh=edge[6]
                positive_begin=wp.float32(1)-c if lo<wp.float32(0) else dl
                negative_begin=wp.float32(1)-c if hi>wp.float32(0) else dh
                term=_trace_interval(c,wp.max(wp.float32(0),lo),hi,offset,tangent,normal,positive_begin,dh)
                term+=_trace_interval(c,wp.max(wp.float32(0),-hi),-lo,offset,-tangent,normal,negative_begin,dl)
                for j in range(wp.static(2)):
                    next_value=total[j]+term[j]
                    if wp.abs(total[j])>=wp.abs(term[j]):
                        error[j]+=(total[j]-next_value)+term[j]
                    else:
                        error[j]+=(term[j]-next_value)+total[j]
                    total[j]=next_value
        return total+error

    return SimpleNamespace(admissible=admissible,weights=weights)
