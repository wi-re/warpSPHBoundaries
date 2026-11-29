"""Conditioned boundary traces for P0/P1 kernel Hessians."""
from functools import lru_cache

import warp as wp

from ._triangle_direct_edge import collected_source
from .wp_func import functions


@lru_cache(None)
def trace_function(precision,kernel,*,interval_outer=False):
    api = functions(precision)
    real, vec = api.real, api.vec
    result = wp.types.vector(length=9, dtype=real)
    # Shape integrals of W and W'/r use the original positive profiles.
    # Integration by parts in the edge coordinate supplies the tangential
    # weighted terms from the same W integral and endpoint values.
    source = r'''
using T=@SCALAR@;
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto powi=[](T x,int n){T z=T(1);for(int i=0;i<n;++i)z*=x;return z;};
auto pluslog=[](T z){T u=T(1)+z;return u==T(1)?z:wp::log(u)*(z/(u-T(1)));};
auto choose=[](int n,int k)->int{
    if(k<0||k>n)return 0;
    int j=wp::min(k,n-k),z=1;for(int i=1;i<=j;++i)z=z*(n-i+1)/i;return z;
};
auto add=[](T z,T& total,T& error){T next=total+z;error+=wp::abs(total)>=wp::abs(z)?(total-next)+z:(z-next)+total;total=next;};
wp::vec_t<9,T> out(T(0));
T a=fma(tangent[0],p[0],tangent[1]*p[1]),b=fma(tangent[0],q[0],tangent[1]*q[1]);
T c=wp::abs(height),c2=c*c;
if(c>=T(1))return out;
T cut=wp::sqrt((T(1)-c)*(T(1)+c));
T lo=wp::max(a,-cut),hi=wp::min(b,cut);
if(hi<=lo)return out;
T rl=lo>a?T(1):wp::sqrt(fma(lo,lo,c2)),ru=hi<b?T(1):wp::sqrt(fma(hi,hi,c2));
T dr2=(hi-lo)*(hi+lo);
if(lo>a&&hi<b)dr2=T(0);
else if(lo>a)dr2=fma(hi,hi,-cut*cut);
else if(hi<b)dr2=fma(-lo,lo,cut*cut);
T dr=dr2/(ru+rl);
@TRACE@
T tangent_moment=fma(hi,difference,(hi-lo)*wa)-m;
wp::vec_t<2,T> normal(tangent[1],-tangent[0]),t(tangent[0],tangent[1]);
wp::vec_t<2,T> grad=t*difference+normal*(height*f);
wp::vec_t<2,T> moment=t*tangent_moment+normal*(height*difference);
constexpr T norm=T(@NORM@);
for(int i=0;i<2;++i)for(int j=i;j<2;++j){
    int row=3*(i+j);
    T G=T(.5)*(normal[i]*grad[j]+normal[j]*grad[i]);
    T S=T(.5)*(normal[i]*moment[j]+normal[j]*moment[i]);
    out[row]=norm*G;
    for(int k=0;k<2;++k){
        T lower=T(.5)*m*((k==i?normal[j]:T(0))+(k==j?normal[i]:T(0)));
        out[row+1+k]=norm*(normal[k]*height*G+t[k]*S-lower);
    }
}
return out;
'''
    w6_trace = r'''
constexpr int M=8;
wp::vec_t<4,T> radial(T(1),T(8),T(25),T(32));
@COLLECTED@
T m=collected_interval(lo,hi,c2,0);
T f=T(0);
if(c>T(0)){
    constexpr int M=7;
    wp::vec_t<4,T> radial(T(1),T(7),T(16),T(0));
    @COLLECTED@
    f=-T(22)*collected_interval(lo,hi,c2,0);
}
T zl=T(1)-rl,zu=T(1)-ru;
auto profile=[](T r){return T(1)+r*(T(8)+r*(T(25)+r*T(32)));};
T wa=powi(zl,M)*profile(rl),pr=profile(ru);
T pdiff=T(0);
for(int k=0;k<M;++k)pdiff=fma(powi(zu,M-k-1),powi(zl,k),pdiff);
T slope=fma(T(32),ru*ru+ru*rl+rl*rl,fma(T(25),ru+rl,T(8)));
T difference=dr*fma(powi(zl,M),slope,-pr*pdiff);
'''
    cubic_trace = r'''
constexpr int M=3;
wp::vec_t<4,T> radial(T(2),T(0),T(0),T(0));
@COLLECTED@
auto profile=[&](T r){return r<T(.5)?fma(r*r,fma(T(6),r,-T(6)),T(1)):T(2)*powi(T(1)-r,3);};
T wa=profile(rl),difference=profile(ru)-wa;
if(rl>=T(.5)&&ru>=T(.5)){
    T l=T(1)-rl,u=T(1)-ru;
    difference=-T(2)*dr*fma(l,l,fma(l,u,u*u));
}else if(rl<=T(.5)&&ru<=T(.5)){
    difference=T(6)*dr*fma(ru,ru,fma(ru,rl,rl*rl)-(ru+rl));
}
T m=T(0),f=T(0);
bool split=c<T(.5);
T knot=split?wp::sqrt((T(.5)-c)*(T(.5)+c)):T(0);
for(int part=0;part<(split?3:1);++part){
    T l=lo,u=hi;
    if(split){
        if(part==0)u=wp::min(u,-knot);
        if(part==1){l=wp::max(l,-knot);u=wp::min(u,knot);}
        if(part==2)l=wp::max(l,knot);
    }
    if(u<=l)continue;
    T ds=u-l;
    bool inner=split&&part==1;
    if(!inner)m+=collected_interval(l,u,c2,0);
    if(c==T(0)&&!inner)continue;
    // Exact first and third radial primitives using a common logarithm
    // and stable endpoint products. The origin-crossing case uses the
    // finite logarithm after multiplying by c².
    T r0=wp::sqrt(fma(l,l,c2)),r1=wp::sqrt(fma(u,u,c2));
    if(!inner&&c>=T(.5)){
        // An outer-spline primitive is log(r+s)+(s*r+c²*log(r+s))/2-2s.
        // In the near-tangent chart, collect the first two odd powers of
        // atanh(s/r) before evaluating the bounded elementary remainder.
        auto outer=[&](T s,T r){
            T t=s/r,v=t*t,z=wp::max(T(0),fma(-s,s,(T(1)-c)*(T(1)+c))/(T(1)+r));
            T a=t*z*z;
            T b=t*v*fma(T(2)*z,T(1)+r,-s*s)/T(6);
            T tail=t*v*v/T(5)*beta_fraction(T(2.5),T(1),v);
            return fma(T(1)+T(.5)*c2,tail,a+b);
        };
        f+=-T(6)*(outer(u,r1)-outer(l,r0));
        continue;
    }
    T ds2=ds*(u+l),delta=ds2/(r0+r1),logarithm=T(0);
    if(c>T(0)){
        if(l>=T(0))logarithm=pluslog((ds+delta)/(r0+l));
        else if(u<=T(0))logarithm=-pluslog((delta-ds)/(r0-l));
        else logarithm=wp::log(r1+u)+wp::log(r0-l)-T(2)*wp::log(c);
    }
    T edge1=l<=T(0)&&u>=T(0)?fma(u,r1,-l*r0):fma(l,delta,ds*r1);
    T I1=fma(c2,logarithm,edge1)*T(.5);
    if(inner){
        T I2=ds*(c2+(l*l+l*u+u*u)/T(3));
        T delta3=delta*(r0*r0+r0*r1+r1*r1);
        T edge3=l<=T(0)&&u>=T(0)?fma(u,r1*r1*r1,-l*r0*r0*r0):fma(l,delta3,ds*r1*r1*r1);
        T I3=fma(T(3)*c2,I1,edge3)*T(.25);
        m+=fma(T(6),I3-I2,ds);
        f+=fma(T(18),I1,-T(12)*ds);
    }else{
        f+=-T(6)*((logarithm-ds)+(I1-ds));
    }
}
'''
    if interval_outer:
        start = cubic_trace.index('    if(!inner&&c>=T(.5)){')
        end = cubic_trace.index('    T ds2=ds*(u+l)', start)
        cubic_trace = cubic_trace[:start] + r'''
    if(!inner){
        // Compute the exact integral of (1-r)^2/r from the interval's
        // chord and mean endpoint radius. The log difference is 2 atanh(z).
        // Collect its constant and quadratic parts with the polynomial
        // terms before taking the bounded remainder.
        auto outer_interval=[&](T left,T right,T rl0,T ru0){
            T length=right-left, R=(rl0+ru0)*T(.5);
            T ratio=length/R, z=ratio*T(.5), v=z*z;
            T support2=(T(1)-c)*(T(1)+c);
            T dl=wp::max(T(0),fma(-left,left,support2)/(T(1)+rl0));
            T du=wp::max(T(0),fma(-right,right,support2)/(T(1)+ru0));
            T deficit=(dl+du)*T(.5);
            T correction=fma((T(1)+T(.5)*c2)/T(5),beta_fraction(T(2.5),T(1),v),
                             -T(.5)*c2/(T(1)-v));
            return ratio*fma(v*v,correction,fma(v,support2/T(3),deficit*deficit));
        };
        T segment=l<T(0)&&u>T(0)
            ? outer_interval(l,T(0),r0,c)+outer_interval(T(0),u,c,r1)
            : outer_interval(l,u,r0,r1);
        f=fma(-T(6),segment,f);
        continue;
    }
''' + cubic_trace[end:]
    trace = w6_trace if kernel == 'w6' else cubic_trace
    norm = '78.0/(7.0*3.1415926535897932384626433832795)' if kernel == 'w6' else '40.0/(7.0*3.1415926535897932384626433832795)'
    source = source.replace('@TRACE@', trace).replace('@NORM@', norm)
    source = source.replace('@COLLECTED@', collected_source(precision))
    source = source.replace('@SCALAR@', 'float' if precision == 'float32' else 'double')
    source = source.replace('@FMA@', '::fmaf' if precision == 'float32' else '::fma')

    @wp.func_native(source)
    def trace(p: vec, q: vec, tangent: vec, height: real) -> result: ...

    return trace
