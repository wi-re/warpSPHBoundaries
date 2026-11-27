"""Direct canonical W2/W4/W6 tensile integrals; only live scalar state."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._triangle_direct_jets import functions as differential_functions
from ._triangle_direct_edge import collected_source
from ._triangle_tensile_complete import source as complete_source


@lru_cache(None)
def functions(precision,power):
    api=differential_functions(precision,power);real,vec,polynomial=api.real,api.vec,api.polynomial
    source=r'''
using T=@TYPE@;constexpr int M=@M@;
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto logone=[](T z){T u=T(1)+z;return u==T(1)?z:wp::log(u)*(z/(u-T(1)));};
auto powi=[](T x,int n){T z=T(1);for(int i=0;i<n;++i)z*=x;return z;};
auto choose=[](int n,int k)->wp::int64{if(k<0||k>n)return 0;wp::int64 z=1;for(int i=1;i<=k;++i)z=z*(n-i+1)/i;return z;};
auto add=[](T v,T& s,T& e){T n=s+v;e+=wp::abs(s)>=wp::abs(v)?(s-n)+v:(v-n)+s;s=n;};
if(!wp::isfinite(h)||h<=T(0)||!wp::isfinite(multiplier)||radial[1]!=T(@ORIGINAL_M@)*radial[0])return wp::vec_t<2,T>(T(NAN));
for(int j=0;j<4;++j)if(!wp::isfinite(radial[j]))return wp::vec_t<2,T>(T(NAN));
if(radial[0]!=T(1)||radial[2]!=T(@C2@)||radial[3]!=T(@C3@))return wp::vec_t<2,T>(T(NAN));
T ax=(a[0]-q[0])/h,ay=(a[1]-q[1])/h,bx=(b[0]-q[0])/h,by=(b[1]-q[1])/h,cx=(c[0]-q[0])/h,cy=(c[1]-q[1])/h;
T det=fma(bx-ax,cy-ay,-(by-ay)*(cx-ax));
if(!wp::isfinite(det)||det==T(0))return wp::vec_t<2,T>(T(NAN));
T orientation=det>T(0)?T(1):T(-1);
auto vx=[&](int j){return j==0?ax:(j==1?bx:cx);};
auto vy=[&](int j){return j==0?ay:(j==1?by:cy);};
@COLLECTED@
@COMPLETE@
auto gauss=[&](T a,T b,T c,T z){
    // DLMF 15.7.1: one contiguous ratio per endpoint, outside the finite
    // polynomial contraction. No nested special-function evaluation.
    T tail=T(0);
    for(int n=@GAUSS_DEPTH@;n>=1;--n){int j=n/2;
        T u=n%2?(a+T(j))*(c-b+T(j)):(b+T(j))*(c-a+T(j));
        tail=u*z/(c+T(n)-tail);
    }return c-tail;
};
auto complete_line=[&](T c){
    if(c<=T(.25))return small_complete_line(c);
    T L=T(1)-c,g2=(T(1)-c)*(T(1)+c),g=wp::sqrt(g2),z=-L/(T(2)*c);
    T ratio=L*(T(1)-T(.5)/gauss(T(.5),T(.5),T(M)+T(1.5),z)),product=T(1);
    for(int n=M-1;n>=0;--n){ratio=T(n+1)*g2/(T(2*n+3)-T(n+2)*ratio);product*=ratio;}
    T D0=wp::log((T(1)+g)/c)*product;
    ratio=L*T(15.5)/gauss(T(.5),T(15.5),T(M)+T(16.5),z);
    T d0=radial[0]+c*(radial[1]+c*(radial[2]+c*radial[3]));
    T d1=radial[1]+c*(T(2)*radial[2]+T(3)*c*radial[3]),d2=radial[2]+T(3)*c*radial[3],d3=radial[3];
    T value=T(0);
    for(int j=15;j>=0;--j){T coefficient=T(0);
        for(int a=0;a<=5;++a)for(int b=0;b<=5-a;++b){int k=j-3*a-2*b,l=5-k-a-b;if(k<0||l<0)continue;
            coefficient=fma(T(choose(5,a))*T(choose(5-a,b))*T(choose(5-a-b,k))*powi(d3,a)*powi(d2,b)*powi(d1,k),powi(d0,l),coefficient);}
        value=fma(ratio,value,coefficient*(c+ratio));
        if(j>0){int n=j-1;T A=T(n+1)*L-T(2*n+2*M+3)*c;
            ratio=T(2*n+1)*c*L/(T(n+M+2)*ratio-A);}
    }
    return D0*value;
};
auto transition=[&](T c){return @TRANSITION@;};
auto endpoint=[&](T s,T c2,T full){
    T r=wp::sqrt(fma(s,s,c2)),c=wp::sqrt(c2),z=T(1)-r;
    // One bounded tail evaluation avoids cancellation of complete primitives.
    if(r<transition(c))return collected(s,c2,0);
    T tail=T(0),error=T(0),v=T(0),vnext=T(0),vnext2=T(0),g2=(T(1)-c)*(T(1)+c);
    if(z>T(0)){
        auto seed=[&](int n){
            T ss=s*s,root=wp::abs(s),r2=r*r,c4=c2*c2;
            T f0=T(1)/root,f1=r/(ss*root),f2=(T(2)*r2+c2)/(ss*ss*root);
            T f3=T(3)*r*(T(2)*r2+T(3)*c2)/(ss*ss*ss*root);
            T f4=(T(24)*r2*r2+T(72)*r2*c2+T(9)*c4)/(ss*ss*ss*ss*root);
            return z/T(n+1)*(f0-z/T(n+2)*(f1-z/T(n+3)*(f2-z/T(n+4)*(f3-z/T(n+5)*f4))));
        };
        int start=M+15+@DEPTH@;
        v=seed(start);vnext=seed(start+1);
        for(int n=start;n>M;--n){
            T previous=z*(wp::abs(s)+T(2*n+1)*v-T(n+1)*z*vnext)/(T(n)*g2);
            vnext2=vnext;vnext=v;v=previous;
        }
        // Forward radial moments are well conditioned in this chart: r>=c
        // and r>=1/8. Contract the original positive cubic's fifth power,
        // rather than an alternating polynomial in 1-r.
        T d0=v,d1=fma(-z,vnext,v),d2=fma(z*z,vnext2,fma(-T(2)*z,vnext,v)),rpower=r;
        add(qpower(0)*d1,tail,error);add(qpower(1)*d2,tail,error);
        for(int j=0;j<14;++j){
            T next=(T(j+2)*d2+T(j+M+2)*c2*d1-T(j+1)*c2*d0+rpower*z*wp::abs(s))/T(j+M+3);
            add(qpower(j+2)*next,tail,error);d0=d1;d1=d2;d2=next;rpower*=r;
        }
        tail=(tail+error)*powi(z,M);error=T(0);
    }
    return (s<T(0)?T(-1):T(1))*(full-(tail+error));
};
T xsum=T(0),ysum=T(0),ex=T(0),ey=T(0);
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
    @EDGE@
    if(wp::abs(c)>=T(1))continue;
    T cut=wp::sqrt((T(1)-wp::abs(c))*(T(1)+wp::abs(c))),lower=wp::max(lo,-cut),upper=wp::min(hi,cut);
    if(upper<=lower)continue;
    T rl=wp::sqrt(fma(lower,lower,c2)),ru=wp::sqrt(fma(upper,upper,c2));
    // On the same half-line the complete integral is identical at both
    // endpoints. Cancel it algebraically before rounding two small tails.
    T threshold=transition(wp::abs(c));
    bool shared_tail=lower*upper>T(0)&&wp::min(rl,ru)>=threshold;
    T full=T(0);if(!shared_tail&&wp::max(rl,ru)>=threshold)full=complete_line(wp::abs(c));
    T w=endpoint(upper,c2,full)-endpoint(lower,c2,full);
    add(-sign*ty*w,xsum,ex);add(sign*tx*w,ysum,ey);
}
T scale=orientation*multiplier;
return wp::vec_t<2,T>(scale*(xsum+ex),scale*(ysum+ey));
'''
    edge=r'''
    T x=vx(edge),y=vy(edge),dx=vx(next)-x,dy=vy(next)-y,sign=T(1);
    if(dx<T(0)||(dx==T(0)&&dy<T(0))){x=vx(next);y=vy(next);dx=-dx;dy=-dy;sign=T(-1);}
    T length=wp::sqrt(fma(dx,dx,dy*dy)),tx=dx/length,ty=dy/length;
    T lo=fma(tx,x,ty*y),hi=lo+length,c=fma(ty,x,-tx*y),c2=c*c;
'''
    transition='T(.125)+T(.875)*c'
    depth='64' if precision=='float32' else '128'
    if precision=='float32' and power==8:
        # The C6 fifth power decays steeply before the usual switch. Use the
        # support-anchored chart earlier to avoid subtracting a nearly complete
        # prefix. The additional range has z/(1-c) <= .95, versus .875 in the
        # original chart, so use the deeper seed only in that range.
        transition='T(.05)+T(.95)*c'
        depth='(r<T(.125)+T(.875)*c?128:64)'
        edge=r'''
    auto start=edge==0?a:(edge==1?b:c);
    auto end=next==0?a:(next==1?b:c);
    T dx=(end[0]-start[0])/h,dy=(end[1]-start[1])/h,sign=T(1);
    if(dx<T(0)||(dx==T(0)&&dy<T(0))){auto swap=start;start=end;end=swap;dx=-dx;dy=-dy;sign=T(-1);}
    T length=wp::sqrt(fma(dx,dx,dy*dy)),tx=dx/length,ty=dy/length;
    T x=start[0]-q[0],y=start[1]-q[1],end_x=end[0]-q[0],end_y=end[1]-q[1];
    // Project both endpoints directly, and take the normal offset from the
    // nearer endpoint to avoid cancellation of long tangential projections.
    T lo=fma(tx,x,ty*y)/h,hi=fma(tx,end_x,ty*end_y)/h;
    if(wp::abs(hi)<wp::abs(lo)){x=end_x;y=end_y;}
    T c=fma(ty,x,-tx*y)/h,c2=c*c;
'''
    source=(source.replace('@COLLECTED@',collected_source(precision,5))
            .replace('@COMPLETE@',complete_source(power).replace('complete_line','small_complete_line'))
            .replace('@GAUSS_DEPTH@','32' if precision=='float32' else '64')
            .replace('@EDGE@',edge).replace('@TRANSITION@',transition).replace('@DEPTH@',depth))
    for key,value in dict(TYPE='float' if precision=='float32' else 'double',M=5*power,ORIGINAL_M=power,
                          C2={4:0.,6:35./3.,8:25.}[power],C3=32. if power==8 else 0.,
                          FMA='::fmaf' if precision=='float32' else '::fma').items():source=source.replace('@'+key+'@',str(value))
    @wp.func_native(source)
    def boundary_gradient(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,multiplier:real)->vec: ...

    @wp.func
    def normalized_gradient(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return boundary_gradient(a,b,c,q,h,radial,normalization/(real(5)*h))

    @wp.func
    def gradient(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        scale=normalization/(h*h);scale*=scale;scale*=scale
        return scale*normalized_gradient(a,b,c,q,h,radial,normalization)
    return SimpleNamespace(**locals())
