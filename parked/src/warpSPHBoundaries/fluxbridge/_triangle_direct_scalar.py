"""Direct scalar kernel integral over a 2D triangle, in ordinary precision.

The live compact polynomial is (1-r)^M times a cubic factor, r=|x-q|/h.
Green's identity reduces the area integral to three finite edge integrals.
Only two rolling radial integrals and endpoint powers are needed. There are no
moment/polynomial arrays, prepared tables, workspace arguments or quadrature.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp
from ._triangle_direct_edge import collected_source


@lru_cache(None)
def functions(precision, support_power=8):
    if precision not in ('float32', 'float64'):
        raise ValueError('ordinary float32/float64 required')
    if type(support_power) is not int or support_power not in (4, 6, 8):
        raise ValueError('support power must be four, six or eight')
    real=getattr(wp, precision)
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    polynomial=wp.types.vector(length=4,dtype=real)
    source=r'''
using T=@SCALAR@;
constexpr int M=@M@;
auto invalid=[](){return T(NAN);};
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto powi=[](T x,int n){T z=T(1);for(int i=0;i<n;++i)z*=x;return z;};
auto choose=[](int n,int k){
    if(k<0||k>n)return 0;
    // Every binomial in the compact cubic's scalar primitive has n<=12.
    // Exact short integer products avoid a variable-length division loop.
    int j=wp::min(k,n-k);
    if(j==0)return 1;if(j==1)return n;if(j==2)return n*(n-1)/2;
    if(j==3)return n*(n-1)*(n-2)/6;if(j==4)return n*(n-1)*(n-2)*(n-3)/24;
    int z=1;for(int i=1;i<=j;++i)z=z*(n-i+1)/i;return z;
};
auto pluslog=[](T z){T u=T(1)+z;return u==T(1)?z:wp::log(u)*(z/(u-T(1)));};
auto add=[](T term,T& total,T& error){T next=total+term;error+=wp::abs(total)>=wp::abs(term)?(total-next)+term:(term-next)+total;total=next;};
if(!wp::isfinite(h)||h<=T(0)||!wp::isfinite(normalization))return invalid();
for(int i=0;i<2;++i)if(!wp::isfinite(a[i])||!wp::isfinite(b[i])||!wp::isfinite(c[i])||!wp::isfinite(q[i]))return invalid();
for(int i=0;i<4;++i)if(!wp::isfinite(radial[i]))return invalid();
if(radial[1]!=T(M)*radial[0])return invalid();
T ax=(a[0]-q[0])/h,ay=(a[1]-q[1])/h,bx=(b[0]-q[0])/h,by=(b[1]-q[1])/h,cx=(c[0]-q[0])/h,cy=(c[1]-q[1])/h;
T det=fma(bx-ax,cy-ay,-(by-ay)*(cx-ax));
if(!wp::isfinite(det)||det==T(0))return invalid();
T orientation=det>T(0)?T(1):T(-1);
auto vertex_x=[&](int i){return i==0?ax:(i==1?bx:cx);};
auto vertex_y=[&](int i){return i==0?ay:(i==1?by:cy);};
bool contained=true;T nearest=T(INFINITY);
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;T x=vertex_x(edge),y=vertex_y(edge),dx=vertex_x(next)-x,dy=vertex_y(next)-y;
    contained=contained&&orientation*fma(dx,-y,dy*x)>=T(0);
    T s=wp::clamp(-fma(x,dx,y*dy)/fma(dx,dx,dy*dy),T(0),T(1));x=fma(s,dx,x);y=fma(s,dy,y);nearest=wp::min(nearest,fma(x,x,y*y));
}
if(!contained&&nearest>=T(1))return T(0);
// The complete radial integral is a scalar finite beta product. Its value is
// evaluated from the current four kernel inputs, never saved between calls.
T complete=T(0);
#pragma unroll
for(int n=0;n<4;++n){T beta=T(1)/T(n+2);
    #pragma unroll
    for(int k=1;k<=M;++k)beta*=T(k)/T(n+k+2);complete=fma(radial[n],beta,complete);}
if(contained&&nearest>=T(1)){T answer=normalization*T(6.283185307179586476925286766559)*complete;return wp::isfinite(answer)?answer:invalid();}
@COLLECTED@
T total=T(0),error=T(0);
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
    T x=vertex_x(edge),y=vertex_y(edge),dx=vertex_x(next)-x,dy=vertex_y(next)-y;
    T ex=vertex_x(next),ey=vertex_y(next),direction=T(1);
    // Integrate from the near endpoint and put the dominant tangent axis
    // first. Reflected edges then use the same endpoint differences and
    // rounding. The sign maps their scalar flux back to mesh orientation.
    if(ex*ex+ey*ey<x*x+y*y){
        T sx=x,sy=y;x=ex;y=ey;ex=sx;ey=sy;dx=-dx;dy=-dy;direction=T(-1);
    }
    T absdx=wp::abs(dx),absdy=wp::abs(dy);
    if(absdx<absdy||(absdx==absdy&&wp::abs(x)<wp::abs(y))){
        T sx=x;x=y;y=sx;sx=ex;ex=ey;ey=sx;sx=dx;dx=dy;dy=sx;direction=-direction;
    }
    T length=wp::sqrt(fma(dx,dx,dy*dy)),tx=dx/length,ty=dy/length;
    T lo=fma(tx,x,ty*y),hi=fma(tx,ex,ty*ey);
    T height=direction*fma(ty,x,-tx*y),distance=wp::abs(height),c2=distance*distance;
    if(height==T(0))continue;
    T lower=lo,upper=lo;
    if(distance<T(1)){T cut=wp::sqrt((T(1)-distance)*(T(1)+distance));lower=wp::max(lo,-cut);upper=wp::min(hi,cut);}
    bool inside=upper>lower,lc=lower>lo,uc=upper<hi;
    if(inside){
        // FP64 uses the finite polynomial throughout the clipped interval.
        // FP32 restricts it to r<=1/2 and uses the factored outer chart.
        // These at most three exact circle/line pieces are not quadrature.
        T whole_lower=lower,whole_upper=upper;
        constexpr bool polynomial_chart=@POLYNOMIAL_CHART@;
        bool split=!polynomial_chart&&distance<T(.5);
        T chart_cut=split?wp::sqrt((T(.5)-distance)*(T(.5)+distance)):T(0);
        for(int part=0;part<(split?3:1);++part){
            lower=whole_lower;upper=whole_upper;
            if(split){
                if(part==0)upper=wp::min(upper,-chart_cut);
                else if(part==1){lower=wp::max(lower,-chart_cut);upper=wp::min(upper,chart_cut);}
                else lower=wp::max(lower,chart_cut);
            }
            if(upper<=lower)continue;
            if(!polynomial_chart&&(!split||part!=1)){
                add(height*(collected(upper,c2,3)-collected(lower,c2,3)),total,error);
                continue;
            }
            // Exact polynomial primitive, with endpoint differences formed
            // before summation. No sampled integration is involved.
            T lower2=fma(lower,lower,c2),upper2=fma(upper,upper,c2);
            T rl=wp::sqrt(lower2),ru=wp::sqrt(upper2),ds=upper-lower,dr2=ds*(upper+lower);
            T dr=dr2/(ru+rl),logarithm;
            if(lower>=T(0))logarithm=pluslog((dr+ds)/(rl+lower));
            else if(upper<=T(0))logarithm=-pluslog((dr-ds)/(rl-lower));
            else {T ratio=((ru+upper)*(rl-lower))/c2;logarithm=wp::isfinite(ratio)?wp::log(ratio):wp::log(ru+upper)+wp::log(rl-lower)-T(2)*wp::log(distance);}
            T even=ds,odd=logarithm,lower_even=T(1),upper_even=T(1),lower_odd=rl,upper_odd=ru,delta_even=T(0),delta_odd=dr;
            T sum=T(0),residual=T(0);
            #pragma unroll
            for(int n=0;n<=M+3;++n){
                T value=ds;
                if(n>0){
                    T pl,pu,difference;
                    if(n%2){
                        if(n>1){delta_odd=fma(upper2,delta_odd,dr2*lower_odd);lower_odd*=lower2;upper_odd*=upper2;}
                        pl=lower_odd;pu=upper_odd;difference=delta_odd;
                    }else{delta_even=fma(upper2,delta_even,dr2*lower_even);lower_even*=lower2;upper_even*=upper2;pl=lower_even;pu=upper_even;difference=delta_even;}
                    T endpoint=lower<=T(0)&&upper>=T(0)?fma(upper,pu,-lower*pl):fma(lower,difference,ds*pu);
                    value=fma(T(n)*c2,n%2?odd:even,endpoint)/T(n+1);
                    if(n%2)odd=value;else even=value;
                }
                T coefficient=T(0);
                #pragma unroll
                for(int k=0;k<4;++k){int power=n-k;T sign=power%2?T(-1):T(1);coefficient=fma(radial[k],sign*T(choose(M,power)),coefficient);}
                add(coefficient/T(n+2)*value,sum,residual);
            }
            add(height*(sum+residual),total,error);
        }
        lower=whole_lower;upper=whole_upper;
    }
    T angle=T(0);
    if(!inside)angle=wp::atan2(hi,distance)-wp::atan2(lo,distance);
    else {if(lc)angle+=wp::atan2(lower,distance)-wp::atan2(lo,distance);if(uc)angle+=wp::atan2(hi,distance)-wp::atan2(upper,distance);}
    add(height/distance*complete*angle,total,error);
}
T answer=normalization*orientation*(total+error);
return wp::isfinite(answer)?answer:invalid();
'''
    source=source.replace('@COLLECTED@',collected_source(precision, regular_flux=True))
    for key,value in dict(SCALAR='float' if precision=='float32' else 'double',FMA='::fmaf' if precision=='float32' else '::fma',M=support_power,
                          POLYNOMIAL_CHART='true' if precision=='float64' else 'false').items():
        source=source.replace('@'+key+'@',str(value))

    @wp.func_native(source)
    def integral(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real)->real: ...

    return SimpleNamespace(integral=integral,real=real,vec=vec,polynomial=polynomial)
