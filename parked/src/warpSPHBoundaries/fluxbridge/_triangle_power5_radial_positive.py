"""Positive radial boundary flux for selected high FP32 Cartesian W^5 weights."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from types import SimpleNamespace

import warp as wp

from ._triangle_power5_terms import profiles, tail_coefficients, literal


from ._triangle_power5_positive_first_trace import (
    _deficit_at, _edge_coordinates, _fma, _multiply_quadratic, _radius_plus,
)


def _source(kernel,alphas,selected_axis,stretch_limit,inner_chart=False):
    degree=sum(alphas[0])
    inner,outer,knot,_,normalizer=profiles(kernel)
    transpose_axes=kernel=='w4' or (inner_chart and degree>=8)
    assert not transpose_axes or selected_axis is not None
    normalizer=normalizer/2**16 if kernel=='w4' else normalizer
    tail=tail_coefficients(outer,degree)
    if inner_chart:
        n=len(tail)-1
        outer_anchor=sum(c*comb(n,i)*knot**i*(1-knot)**(n-i) for i,c in enumerate(tail))
        tail=tuple(knot**(degree+2)*c+outer_anchor for c in tail_coefficients(inner,degree))
    tail_degree=len(tail)-1
    vanish=next(i for i,c in enumerate(reversed(tail)) if c)
    top=tail_degree-vanish
    coefficients=tuple(c*comb(tail_degree,i) for i,c in enumerate(tail[:top+1]))
    # The selected interval caps bound the omitted inverse-power tail
    # by 3e-7 across C2 degrees seven through nine and 7e-11 for cubic.
    # The C4 octic bound with a 1.032 endpoint ratio is 1.9e-7.
    inverse_degree=6 if kernel=='w4' else 12
    inverse=tuple(F(comb(degree+k,k)) for k in range(inverse_degree+1))
    axis_degree=degree
    degree=2*(tail_degree+axis_degree+inverse_degree)
    pole=degree//2+1
    center=degree//2-1
    remaining=degree-2*vanish
    contracted=remaining-2*inverse_degree
    code=f'''
using T=float;
constexpr int degree={degree},pole={pole},center={center};
T r0=::sqrtf(::fmaf(c,c,lo*lo)),r1=::sqrtf(::fmaf(c,c,hi*hi));
T near_plus=r0+lo;
if(hi<=lo||near_plus<=T(0))return wp::vec_t<2,T>(T(0));
T stretch=(hi-lo)*(T(1)+(hi+lo)/(r0+r1))/near_plus,right=T(1)+stretch;
if(stretch>T({stretch_limit}))return wp::vec_t<2,T>(T(NAN));
T bend=near_plus*stretch*stretch*T(.25);
T r[3]={{r0,::fmaf(T(.5),r0+r1*right,-bend),r1*right}};
T z[3]={{T(1),T(1)+stretch*T(.5),right}};
T depth=stretch*near_plus*(T(1)-c*c/(near_plus*near_plus*right))/(T(2)*r1);
// The reversed endpoint deficit (r1-r)/r1 is nonnegative on this interval.
T v[3]={{wp::max(T(0),depth),wp::max(T(0),::fmaf(T(.5),depth,bend/r1)),T(0)}};
T g0=left_deficit,g2=right_deficit*right;
T g[3]={{g0,::fmaf(T(.5),g0+g2,bend),g2}};
auto coordinate=[&](T offset,T tangent,T* v){{
    T a=::fmaf(tangent,lo,offset),b=::fmaf(tangent,hi,offset)*right;
    T sign=a+b<T(0)?T(-1):T(1);
    v[0]=wp::max(T(0),sign*a);
    v[1]=wp::max(T(0),sign*::fmaf(-tangent,bend,T(.5)*(a+b)));
    v[2]=wp::max(T(0),sign*b);
    return sign;
}};
T x[3],y[3];T sx=coordinate(x0,tx,x),sy=coordinate(y0,ty,y);
T ratio=stretch/right;
auto middle=[&](int i){{return ::fmaf(stretch,T(i+2-pole),T(2*(i+1)-degree));}};
T factor=right,power=T(1);
for(int exponent=pole;exponent;exponent>>=1){{
    if(exponent&1)power*=factor;
    factor*=factor;
}}
T base=T({2**16 if kernel=='w4' else 1})/(T(degree+1)*power);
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

    if inner_chart:
        code=code.replace(
            'T g0=left_deficit,g2=right_deficit*right;',
            'T g0=wp::max(T(0),::fmaf(T(2),left_deficit,T(-1))),'
            'g2=wp::max(T(0),::fmaf(T(2),right_deficit,T(-1)))*right;')
        code=code.replace('g0+g2,bend)', 'g0+g2,T(2)*bend)')
        code+='for(int i=0;i<3;++i)r[i]*=T(2);\n'
    # Lower the support power before contracting the reciprocal-radius
    # factor and the requested Cartesian polynomial.
    for old,factor in ((d,'g') for d in range(degree,remaining,-2)):
        denominator=old*(old-1)
        for i in range(old-1):
            a,b,c=(F((old-i)*(old-i-1),denominator),F(2*(i+1)*(old-i-1),denominator),F((i+1)*(i+2),denominator))
            code+=f'w{i}=::fmaf({literal(a)}*{factor}[0],w{i},::fmaf({literal(b)}*{factor}[1],w{i+1},{literal(c)}*{factor}[2]*w{i+2}));\n'

    code+=f'T a0={literal(inverse[-1])},b0=T(1);\n'
    current=0
    for coefficient in reversed(inverse[:-1]):
        code+=_multiply_quadratic('a',current,'v')+_multiply_quadratic('b',current,'z')
        current+=2
        for j in range(current+1):
            code+=f'a{j}=::fmaf({literal(coefficient)},b{j},a{j});\n'
    for i in range(contracted+1):
        pieces=[f'{literal(F(comb(contracted,i)*comb(current,j),comb(remaining,i+j)))}*a{j}*w{i+j}'
                for j in range(current+1)]
        code+=f'T m{i}='+'+'.join(pieces)+';\n'
    code+=f'T radius_power=T(1); for(int j=0;j<{axis_degree+1};++j)radius_power*=r1;\n'
    if transpose_axes:
        axis_factor='x' if selected_axis==0 else 'y'
        for n in range(contracted,contracted-2*axis_degree,-2):
            denominator=n*(n-1)
            for i in range(n-1):
                a,b,c=(F((n-i)*(n-i-1),denominator),F(2*(i+1)*(n-i-1),denominator),F((i+1)*(i+2),denominator))
                code+=f'm{i}=::fmaf({literal(a)}*{axis_factor}[0],m{i},::fmaf({literal(b)}*{axis_factor}[1],m{i+1},{literal(c)}*{axis_factor}[2]*m{i+2}));\n'
        contracted-=2*axis_degree
    code+='wp::vec_t<2,T> result(T(0));\n'
    for axis,alpha in enumerate(alphas):
        if selected_axis is not None and selected_axis!=axis:
            continue
        code+='{\n'+f'T p0={literal(coefficients[-1])},u0=T(1);\n'
        current=0
        for coefficient in reversed(coefficients[:-1]):
            code+=_multiply_quadratic('p',current,'r')+_multiply_quadratic('u',current,'g')
            current+=2
            for j in range(current+1):
                code+=f'p{j}=::fmaf({literal(coefficient)},u{j},p{j});\n'
        if not transpose_axes:
            for factor,exponent in zip(('x','y'),alpha):
                for _ in range(exponent):
                    code+=_multiply_quadratic('p',current,factor)
                    current+=2
        sign=''.join(f's{factor}*' for factor,exponent in zip(('x','y'),alpha) if exponent%2)
        assert current==contracted
        code+='T sum=T(0),error=T(0);\n'
        for j in range(contracted+1):
            code+=f'{{T v=::fmaf(p{j},m{j},-error),next=sum+v;error=(next-sum)-v;sum=next;}}\n'
        code+=f'result[{axis}]= -sum*{sign}nx*stretch*T({normalizer!r})/radius_power;}}\n'
    return code+'return result;'


def _source_split(kernel,degree,selected_axis,upper_block):
    """Generate one disjoint half of the exact positive Bernstein product."""
    _,outer,_,_,normalizer=profiles(kernel)
    scale=2**(16 if kernel=='w4' else 24)
    normalizer/=scale
    tail=tail_coefficients(outer,degree)
    tail_degree=len(tail)-1
    vanish=next(i for i,c in enumerate(reversed(tail)) if c)
    top=tail_degree-vanish
    coefficients=tuple(c*comb(tail_degree,i) for i,c in enumerate(tail[:top+1]))
    # On a piece with t1/t0 <= 1.126, the omitted inverse-power
    # tail is less than 2.7e-7 of the positive sum.
    inverse_degree=12
    inverse=tuple(F(comb(degree+k,k)) for k in range(inverse_degree+1))
    axis_degree=degree
    degree=2*(tail_degree+axis_degree+inverse_degree)
    pole=degree//2+1
    center=degree//2-1
    # Reversing all input Bernstein arrays maps the higher indices onto
    # a second lower half. The recurrences only need preceding indices.
    limit=degree-center-1 if upper_block else center

    def product(name,prior_degree,factor):
        denominator=(prior_degree+2)*(prior_degree+1)
        lines=[]
        for i in range(min(prior_degree+2,limit),-1,-1):
            coefficients=((prior_degree+2-i)*(prior_degree+1-i),
                          2*i*(prior_degree+2-i),i*(i-1))
            terms=[f'{literal(F(a,denominator))}*{factor}[{j}]*{name}{i-j}'
                   for j,a in enumerate(coefficients) if a and 0<=i-j<=prior_degree]
            declaration='T ' if i>prior_degree else ''
            lines.append(f'{declaration}{name}{i}='+'+'.join(terms)+';\n')
        return ''.join(lines)
    code=f'''
using T=float;
constexpr int degree={degree},pole={pole},center={center};
T r0=::sqrtf(::fmaf(c,c,lo*lo)),r1=::sqrtf(::fmaf(c,c,hi*hi));
T near_plus=r0+lo;
if(hi<=lo||near_plus<=T(0))return wp::vec_t<2,T>(T(0));
T stretch=(hi-lo)*(T(1)+(hi+lo)/(r0+r1))/near_plus,right=T(1)+stretch;
if(stretch>T(.126))return wp::vec_t<2,T>(T(NAN));
T bend=near_plus*stretch*stretch*T(.25);
T r[3]={{r0,::fmaf(T(.5),r0+r1*right,-bend),r1*right}};
T z[3]={{T(1),T(1)+stretch*T(.5),right}};
T depth=stretch*near_plus*(T(1)-c*c/(near_plus*near_plus*right))/(T(2)*r1);
// The reversed endpoint deficit (r1-r)/r1 is nonnegative on this interval.
T v[3]={{wp::max(T(0),depth),wp::max(T(0),::fmaf(T(.5),depth,bend/r1)),T(0)}};
T g0=left_deficit,g2=right_deficit*right;
T g[3]={{g0,::fmaf(T(.5),g0+g2,bend),g2}};
auto coordinate=[&](T offset,T tangent,T* v){{
    T a=::fmaf(tangent,lo,offset),b=::fmaf(tangent,hi,offset)*right;
    T sign=a+b<T(0)?T(-1):T(1);
    v[0]=wp::max(T(0),sign*a);
    v[1]=wp::max(T(0),sign*::fmaf(-tangent,bend,T(.5)*(a+b)));
    v[2]=wp::max(T(0),sign*b);
    return sign;
}};
T x[3],y[3];T sx=coordinate(x0,tx,x),sy=coordinate(y0,ty,y);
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
    # Assemble the positive numerator first so each rational moment is
    # consumed at once during the two sweeps from the middle seeds.
    if upper_block:
        code+='auto reverse=[&](T* p){T first=p[0];p[0]=p[2];p[2]=first;};\n'
        code+='reverse(r);reverse(g);reverse(x);reverse(y);reverse(v);reverse(z);\n'
    axis_factor='x' if selected_axis==0 else 'y'
    coefficients=tuple(c*scale for c in coefficients)
    code+=f'T p0={literal(coefficients[-1])},u0=T(1);\n'
    p_degree=0
    for coefficient in reversed(coefficients[:-1]):
        code+=product('p',p_degree,'r')+product('u',p_degree,'g')
        p_degree+=2
        for j in range(min(p_degree,limit)+1):
            code+=f'p{j}=::fmaf({literal(coefficient)},u{j},p{j});\n'
    for _ in range(axis_degree):
        code+=product('p',p_degree,axis_factor)
        p_degree+=2

    code+=f'T a0={literal(inverse[-1])},b0=T(1);\n'
    a_degree=0
    for coefficient in reversed(inverse[:-1]):
        code+=product('a',a_degree,'v')+product('b',a_degree,'z')
        a_degree+=2
        for j in range(a_degree+1):
            code+=f'a{j}=::fmaf({literal(coefficient)},b{j},a{j});\n'

    total_degree=p_degree+a_degree
    for k in range(min(total_degree,limit)+1):
        terms=[f'{literal(F(comb(p_degree,i)*comb(a_degree,k-i),comb(total_degree,k)))}*p{i}*a{k-i}'
               for i in range(max(0,k-a_degree),min(k,p_degree)+1)]
        code+=f'T prod{k}='+'+'.join(terms)+';\n'
    for _ in range(vanish):
        code+=product('prod',total_degree,'g')
        total_degree+=2
    assert total_degree==degree

    code+='T sum=T(0),error=T(0);\n'
    code+='auto add=[&](T p,T w){T v=::fmaf(p,w,-error),next=sum+v;error=(next-sum)-v;sum=next;};\n'
    code+=f'T wa=w{center},wb=w{center+1},wc;\n'
    if upper_block:
        code+=f'add(prod{limit},w{center+1});\n'
        for j in range(center,degree-1):
            code+=f'wc=::fmaf(T({degree-j}),wa,middle({j})*wb)/(T({j+2})*right);add(prod{degree-j-2},wc);wa=wb;wb=wc;\n'
    else:
        code+=f'add(prod{center},w{center});\n'
        for j in range(center-1,-1,-1):
            code+=f'wc=::fmaf(-middle({j}),wa,T({j+2})*right*wb)/T({degree-j});add(prod{j},wc);wb=wa;wa=wc;\n'
    code+=f'T radius_power=T(1); for(int j=0;j<{axis_degree+1};++j)radius_power*=r1;\n'
    code+=f'wp::vec_t<2,T> result(T(0));result[{selected_axis}]=-sum*s{axis_factor}*nx*stretch*T({normalizer!r})/radius_power;\n'
    return code+'return result;'


@lru_cache(None)
def functions(kernel,alphas,selected_axis,numerator_block=None):
    wide=kernel=='w2'
    split_numerator=numerator_block is not None
    octic=kernel=='w4' and sum(alphas[0])==8
    narrow=octic or split_numerator
    c2_high=wide and sum(alphas[0])>=8
    cubic_split=kernel=='cubic' and min(alphas[0])==0
    wide_interval=wide or cubic_split or split_numerator
    stretch_limit='.126' if wide_interval else '.032' if narrow else '.063'
    piece_ratio=1.125 if wide_interval else 1.03125 if narrow else 1.0625
    max_pieces=18 if cubic_split or c2_high or split_numerator else 14 if wide else 64 if narrow else 24
    radius_squared_floor=.0625 if narrow or c2_high or cubic_split else .25
    admissible_ratio=7.5 if cubic_split else 6.5 if narrow or c2_high else 4.2
    split_x=not (narrow or cubic_split) or selected_axis!=1
    split_y=not (narrow or cubic_split) or selected_axis!=0
    chart_count=2 if cubic_split else 1
    if split_numerator:
        assert selected_axis in (0,1) and kernel in ('w4','w6')
        source=_source_split(kernel,sum(alphas[0]),selected_axis,numerator_block=='upper')
    else:
        source=_source(kernel,alphas,selected_axis,stretch_limit)
    @wp.func_native(source)
    def _segment(c:wp.float32,lo:wp.float32,hi:wp.float32,
                 x0:wp.float32,y0:wp.float32,tx:wp.float32,ty:wp.float32,
                 nx:wp.float32,ny:wp.float32,left_deficit:wp.float32,right_deficit:wp.float32)->wp.vec2: ...


    if cubic_split:
        @wp.func_native(_source(kernel,alphas,selected_axis,stretch_limit,inner_chart=True))
        def inner_segment(c:wp.float32,lo:wp.float32,hi:wp.float32,
                          x0:wp.float32,y0:wp.float32,tx:wp.float32,ty:wp.float32,
                          nx:wp.float32,ny:wp.float32,left_deficit:wp.float32,right_deficit:wp.float32)->wp.vec2: ...
    else:
        inner_segment=_segment

    @wp.func
    def _trace_interval(c:wp.float32,lo:wp.float32,hi:wp.float32,offset:wp.vec2,
                        tangent:wp.vec2,normal:wp.vec2,dl:wp.float32,dh:wp.float32):
        total=wp.vec2()
        cutoff=wp.float32(0)
        if wp.static(cubic_split) and c<wp.float32(.5):
            cutoff=wp.sqrt((wp.float32(.5)-c)*(wp.float32(.5)+c))
        for chart in range(wp.static(chart_count)):
            lower_bound=lo
            upper_bound=hi
            if wp.static(cubic_split):
                if chart==0:
                    upper_bound=wp.min(hi,cutoff)
                else:
                    lower_bound=wp.max(lo,cutoff)
            if upper_bound>lower_bound:
                xsplit=lower_bound
                ysplit=lower_bound
                if wp.static(split_x) and tangent[0]!=wp.float32(0):
                    xsplit=wp.clamp(-offset[0]/tangent[0],lower_bound,upper_bound)
                if wp.static(split_y) and tangent[1]!=wp.float32(0):
                    ysplit=wp.clamp(-offset[1]/tangent[1],lower_bound,upper_bound)
                first=wp.min(xsplit,ysplit)
                second=wp.max(xsplit,ysplit)
                begin=lower_bound
                for piece in range(3):
                    end=first if piece==0 else second if piece==1 else upper_bound
                    if end>begin:
                        t0=_radius_plus(c,begin)
                        t1=_radius_plus(c,end)
                        for _ in range(wp.static(max_pieces)):
                            t=wp.min(t1,t0*wp.float32(wp.static(piece_ratio)))
                            upper=end if t==t1 else wp.float32(.5)*_fma(-c,c/t,t)
                            if upper>begin:
                                left=_deficit_at(begin,lo,hi,dl,dh,c)
                                right=_deficit_at(upper,lo,hi,dl,dh,c)
                                if wp.static(cubic_split) and chart==0:
                                    total+=inner_segment(c,begin,upper,offset[0],offset[1],tangent[0],tangent[1],
                                                         normal[0],normal[1],left,right)
                                else:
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
        crosses_support=bool(False)
        for side in range(first,last):
            p=facets[side,0]-q
            if wp.static(octic):
                x=p[0]/h
                y=p[1]/h
                crosses_support=crosses_support or _fma(x,x,y*y)>wp.float32(1)
            d=facets[side,1]-facets[side,0]
            outside=outside or _fma(d[1],p[0],-d[0]*p[1])<wp.float32(0)
        if not outside or (wp.static(octic) and not crosses_support):
            return False
        valid=last-first==3
        for side in range(first,last):
            edge=_edge_coordinates(facets[side,0],facets[side,1],q,h)
            c=wp.abs(edge[0])
            lo=edge[3];hi=edge[4]
            if hi>lo:
                # Keep this chart beyond its selected normalized radius.
                closest=wp.clamp(wp.float32(0),lo,hi)
                valid=valid and _fma(c,c,closest*closest)>=wp.float32(wp.static(radius_squared_floor))
                for direction in range(2):
                    begin=wp.max(wp.float32(0),lo)
                    end=hi
                    if direction==1:
                        begin=wp.max(wp.float32(0),-hi)
                        end=-lo
                    if end>begin:
                        near=_radius_plus(c,begin)
                        valid=valid and near>wp.float32(0) and _radius_plus(c,end)<=wp.float32(wp.static(admissible_ratio))*near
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
                term=_trace_interval(c,wp.max(wp.float32(0),lo),hi,offset,tangent,wp.vec2(edge[0]),positive_begin,dh)
                term+=_trace_interval(c,wp.max(wp.float32(0),-hi),-lo,offset,-tangent,wp.vec2(edge[0]),negative_begin,dl)
                for j in range(wp.static(2)):
                    next_value=total[j]+term[j]
                    if wp.abs(total[j])>=wp.abs(term[j]):
                        error[j]+=(total[j]-next_value)+term[j]
                    else:
                        error[j]+=(term[j]-next_value)+total[j]
                    total[j]=next_value
        return total+error

    return SimpleNamespace(admissible=admissible,weights=weights)
