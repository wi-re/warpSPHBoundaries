"""Cubic spline mass and physical first moment for a constant triangle material.

With E(r) = integral from 0 to r of s W_hat(s) ds, the outward flux of
u E(r)/r² gives mass. The flux of the scalar E(r)-E(1) gives first moment.
The only breakpoints on a straight edge are the two spline circles.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._triangle_direct_edge import collected_source


@lru_cache(None)
def functions(precision):
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d
    vec3 = wp.vec3 if precision == 'float32' else wp.vec3d
    polynomial = wp.types.vector(length=4, dtype=real)
    source = r"""
using T=@TYPE@;
using V=wp::vec_t<3,T>;
constexpr bool first=@FIRST@;
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto pluslog=[](T z){T u=T(1)+z;return u==T(1)?z:wp::log(u)*(z/(u-T(1)));};
if(!wp::isfinite(h)||h<=T(0))return V(T(NAN));
V x((a[0]-q[0])/h,(b[0]-q[0])/h,(c[0]-q[0])/h);
V y((a[1]-q[1])/h,(b[1]-q[1])/h,(c[1]-q[1])/h);
T det=fma(x[1]-x[0],y[2]-y[0],-(y[1]-y[0])*(x[2]-x[0]));
if(!wp::isfinite(det)||det==T(0))return V(T(NAN));
T orientation=det>T(0)?T(1):T(-1);
bool contained=true;
T nearest=T(INFINITY);
for(int i=0;i<3;++i){
    int j=(i+1)%3;T dx=x[j]-x[i],dy=y[j]-y[i];
    contained=contained&&orientation*fma(dy,x[i],-dx*y[i])>=T(0);
    T t=wp::clamp(-fma(x[i],dx,y[i]*dy)/fma(dx,dx,dy*dy),T(0),T(1));
    T px=fma(t,dx,x[i]),py=fma(t,dy,y[i]);
    nearest=wp::min(nearest,fma(px,px,py*py));
}
if(nearest>=T(1))return V(contained?T(1):T(0),T(0),T(0));
// When the query is outside and the closest point is in the outer
// spline interval, the compact negative tail is regular over the entire
// triangle. It gives exactly zero exterior flux and retains the sign of
// thin cap loads. Only the outer (1-r)^3 spline is present in this chart.
bool outer_cap=!contained&&nearest>=T(.25);
constexpr int M=3;
wp::vec_t<4,T> radial(T(1),T(0),T(0),T(0));
auto powi=[](T x,int n){T v=T(1);for(int i=0;i<n;++i)v*=x;return v;};
auto choose=[](int n,int k){if(k<0||k>n)return 0;int v=1;for(int i=1;i<=k;++i)v=v*(n-i+1)/i;return v;};
auto add=[](T z,T& sum,T& error){T n=sum+z;error+=wp::abs(sum)>=wp::abs(z)?(sum-n)+z:(z-n)+sum;sum=n;};
@COLLECTED@
V total(T(0));
for(int i=0;i<3;++i){
    int j=(i+1)%3;
    T dx=x[j]-x[i],dy=y[j]-y[i],length=wp::sqrt(fma(dx,dx,dy*dy));
    T tx=dx/length,ty=dy/length;
    T lo=fma(tx,x[i],ty*y[i]),hi=fma(tx,x[j],ty*y[j]);
    T height=fma(ty,x[i],-tx*y[i]),d=wp::abs(height),d2=d*d;
    auto angle=[&](T l,T u){
        return height==T(0)?T(0):(height>T(0)?T(1):T(-1))*wp::atan2(d*(u-l),fma(l,u,d2));
    };
    T cut=d<T(1)?wp::sqrt((T(1)-d)*(T(1)+d)):T(0);
    T left=wp::max(lo,-cut),right=wp::min(hi,cut);
    if(outer_cap){
        if(right>left){
            T density_tail=T(0),first_tail=T(0);
            bool local=false;
            // A corner cap can intersect only a short portion of each edge.
            // Subtracting two whole-edge primitives then loses the cap. Work
            // in its actual radial interval r=ru-span*t (0 <= t <= 1).
            if(left>=T(0)||right<=T(0)){
                T u=wp::max(wp::abs(left),wp::abs(right)),l=wp::min(wp::abs(left),wp::abs(right));
                T ru=u==cut?T(1):wp::sqrt(fma(u,u,d2)),rl=wp::sqrt(fma(l,l,d2));
                T span=(u-l)*(u+l)/(ru+rl);
                T A=(span/u)*((ru+d)/u),B=span/(ru+d),C=span/ru;
                if(A<=T(.25)){
                    local=true;
                    T z=(u==cut)?T(0):wp::max(T(0),fma(-u,u,(T(1)-d)*(T(1)+d))/(T(1)+ru));
                    T z2=z*z,delta2=span*span;
                    // Positive coefficients of (1-r)^4, in ascending t.
                    T p0=z2*z2,p1=T(4)*z2*z*span,p2=T(6)*z2*delta2,p3=T(4)*z*delta2*span,p4=delta2*delta2;
                    auto moment=[&](int n){return p0/T(n+1)+p1/T(n+2)+p2/T(n+3)+p3/T(n+4)+p4/T(n+5);};
                    T m0=moment(0),m1=moment(1);
                    T g=T(1),previous=T(0),reciprocal=T(1),bound=T(1);
                    for(int n=0;n<40;++n){
                        T m2=moment(n+2);
                        // The radial tail is (1-r)^4(1+4r)/20. Keep the
                        // large low-order factors together on this short chart.
                        T factor=fma(-T(4)*span,m1,(T(1)+T(4)*ru)*m0);
                        density_tail=fma(reciprocal,factor,density_tail);
                        if(first)first_tail=fma(g,fma(-span,fma(-T(4)*span,m2,(T(1)+T(4)*ru)*m1),ru*factor),first_tail);
                        // g_n is the coefficient of [(1-A t)(1-B t)]^-1/2.
                        // g_n <= A^n, and including (1-C t)^-1 gives at
                        // most (n+1) A^n. The positive radial weight cancels
                        // in this bound on the relative integral remainder.
                        bound*=A;
                        if(T(n+2)*bound<=T(@EPS@)*(T(1)-A)*(T(1)-A))break;
                        T next=fma((T(n)+T(.5))*(A+B),g,-T(n)*A*B*previous)/T(n+1);
                        previous=g;g=next;reciprocal=fma(C,reciprocal,g);m0=m1;m1=m2;
                    }
                    density_tail*=-span/(T(20)*ru*u);
                    first_tail*=-span/(T(20)*u);
                }
            }
            if(!local){
                if(height!=T(0))density_tail=collected(right,d2,3)-collected(left,d2,3);
                if(first)first_tail=collected(right,d2,2)-collected(left,d2,2);
            }
            total[0]=fma(height,density_tail,total[0]);
            if(first){total[1]=fma(ty,first_tail,total[1]);total[2]=fma(-tx,first_tail,total[2]);}
        }
        continue;
    }
    constexpr T complete=T(7)/T(160);
    if(right<=left){
        total[0]+=complete*angle(lo,hi);
        continue;
    }
    if(left>lo)total[0]+=complete*angle(lo,left);
    if(right<hi)total[0]+=complete*angle(right,hi);
    bool split=d<T(.5);
    T knot=split?wp::sqrt((T(.5)-d)*(T(.5)+d)):T(0);
    for(int part=0;part<(split?3:1);++part){
        T l=left,u=right;
        if(split){
            if(part==0)u=wp::min(u,-knot);
            else if(part==1){l=wp::max(l,-knot);u=wp::min(u,knot);}
            else l=wp::max(l,knot);
        }
        if(u<=l)continue;
        bool inner=split&&part==1;
        T ds=u-l,l2=fma(l,l,d2),u2=fma(u,u,d2);
        T rl=wp::sqrt(l2),ru=wp::sqrt(u2),dr2=ds*(u+l),dr=dr2/(ru+rl);
        T logterm=T(0);
        if(d2>T(0)){
            if(l>=T(0))logterm=pluslog((dr+ds)/(rl+l));
            else if(u<=T(0))logterm=pluslog((ds-dr)/(ru-u));
            else logterm=wp::log((ru+u)/d)+wp::log((rl-l)/d);
        }
        // L_n = integral r^n ds. Odd powers share one exact logarithm.
        // Endpoint differences are formed before subtraction for short pieces.
        auto endpoint=[&](T pl,T pu,T diff){return l<=T(0)&&u>=T(0)?fma(u,pu,-l*pl):fma(l,diff,ds*pu);};
        T L1=fma(d2,logterm,endpoint(rl,ru,dr))/T(2);
        T L2=ds*(d2+(l*l+l*u+u*u)/T(3));
        T dr3=fma(u2,dr,dr2*rl);
        T L3=fma(T(3)*d2,L1,endpoint(rl*l2,ru*u2,dr3))/T(4);
        T flux=inner?fma(T(.6),L3,fma(-T(.75),L2,T(.25)*ds)):
                     fma(-T(.2),L3,fma(T(.75),L2,T(.5)*ds-L1));
        total[0]=fma(height,flux,total[0]);
        if(!inner)total[0]-=angle(l,u)/T(160);
        if(first){
            T L4=fma(T(4)*d2,L2,endpoint(l2*l2,u2*u2,dr2*(l2+u2)))/T(5);
            T L5=fma(T(5)*d2,L3,endpoint(rl*l2*l2,ru*u2*u2,fma(u2,dr3,dr2*rl*l2)))/T(6);
            T tail=inner?fma(T(.6),L5,fma(-T(.75),L4,fma(T(.25),L2,-complete*ds))):
                         fma(-T(.2),L5,fma(T(.75),L4,fma(-T(1),L3,fma(T(.5),L2,-ds/T(20)))));
            total[1]=fma(ty,tail,total[1]);total[2]=fma(-tx,tail,total[2]);
        }
    }
}
T scale=orientation*normalization;
return V(scale*total[0],scale*h*total[1],scale*h*total[2]);
""".replace('@TYPE@', 'float' if precision == 'float32' else 'double').replace(
        '@FMA@', '::fmaf' if precision == 'float32' else '::fma')

    source = source.replace('@COLLECTED@', collected_source(precision))
    source = source.replace('@EPS@', '1e-8' if precision == 'float32' else '1e-17')

    @wp.func_native(source.replace('@FIRST@', 'false'))
    def only_mass(a:vec,b:vec,c:vec,q:vec,h:real,normalization:real)->vec3: ...

    @wp.func_native(source.replace('@FIRST@', 'true'))
    def moments(a:vec,b:vec,c:vec,q:vec,h:real,normalization:real)->vec3: ...

    @wp.func
    def integral(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return only_mass(a,b,c,q,h,normalization)[0]

    @wp.func
    def mass_first(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return moments(a,b,c,q,h,normalization)

    return SimpleNamespace(integral=integral, mass_first=mass_first, real=real, vec=vec, polynomial=polynomial)
