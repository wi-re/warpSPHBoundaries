"""Analytic Morris displacement contractions over a live triangle/disk cut.

Only the two first displacements and the requested normal second displacement
leave the interaction. They are consumed immediately by the physical closure.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._triangle_morris_flat import _source as flat_source
from ._triangle_morris_polynomial import polynomial_source
from ._triangle_morris_cap import cap_source


@lru_cache(None)
def functions(precision,power):
    real=getattr(wp,precision)
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    result=wp.vec3 if precision=='float32' else wp.vec3d
    source=r'''
using T=@SCALAR@;using C=wp::vec_t<2,T>;using V=wp::vec_t<3,T>;
auto fma=[](T a,T b,T c){return @FMA@(a,b,c);};
@COMPLEX@
auto full_cap=[&](T distance){T support=T(1),normalization=T(1);
@FLAT@
};
T vx[3]={(a[0]-q[0])/h,(b[0]-q[0])/h,(c[0]-q[0])/h};
T vy[3]={(a[1]-q[1])/h,(b[1]-q[1])/h,(c[1]-q[1])/h};
T det=fma(vx[1]-vx[0],vy[2]-vy[0],-(vy[1]-vy[0])*(vx[2]-vx[0]));
if(det==T(0)||!wp::isfinite(det)||h<=T(0))return V(T(NAN));
T orientation=det>T(0)?T(1):T(-1),pi=T(3.1415926535897932384626433832795);
V total(T(0)),error(T(0));
auto add=[&](V term){for(int k=0;k<3;++k){T next=total[k]+term[k];error[k]+=wp::abs(total[k])>=wp::abs(term[k])?(total[k]-next)+term[k]:(term[k]-next)+total[k];total[k]=next;}};
bool inside=true;T nearest=T(1e30);
for(int i=0;i<3;++i){int j=(i+1)%3;T dx=vx[j]-vx[i],dy=vy[j]-vy[i];
    inside=inside&&orientation*fma(dx,-vy[i],dy*vx[i])>=T(0);
    T t=wp::clamp(-(vx[i]*dx+vy[i]*dy)/(dx*dx+dy*dy),T(0),T(1));
    T x=fma(t,dx,vx[i]),y=fma(t,dy,vy[i]);nearest=wp::min(nearest,fma(x,x,y*y));
}
if(!inside&&nearest>=T(1))return V(T(0));
// The radial constants are the same endpoint formulas, evaluated once. Their
// dependence is only on this kernel, not on stored geometry/field data.
T J3one=@RADIAL3@,J4one=@RADIAL4@,P1one=@RADIAL1@;
auto endpoint=[&](T s,T d,T nc,T nt,bool circle,T& firstn,T& firstt,T& second,T& radial3,T& radial4){
    T x=d*d,r=circle?T(1):wp::sqrt(fma(s,s,x)),r2=r*r,a=T(.05),a2=T(.0025),bb=wp::sqrt(x+a2);
    T theta=wp::atan2(s,d),ch=(s<T(0)?T(-1):T(1))*wp::log((r+wp::abs(s))/d),logarithm=wp::log(T(1)+r2/a2),arctangent=wp::atan2(r,a);
    if(circle){
        C cap=full_cap(d);T sign=s<T(0)?T(-1):T(1);
        firstn=s*J3one+sign*T(.5)*d*cap[0];firstt=d*(P1one-J3one);
        second=J4one*(T(.5)*(nc*nc+nt*nt)*theta+T(.5)*(nc*nc-nt*nt)*s*d+nc*nt*s*s)
            -sign*((nc*nc+nt*nt)*cap[1]-T(.5)*nc*nc*x*cap[0])+nc*nt*(x*P1one-J4one);
        radial3=J3one;radial4=J4one;return;
    }
    T z=r-T(.75),y=x-T(.5);
    @POLYNOMIAL@
    J3+=A*T(.5)*(r2-a2*logarithm)+B*(r-a*arctangent);
    J4+=A*(r*r2/T(3)-a2*r+a*a2*arctangent)+B*T(.5)*(r2-a2*logarithm);
    P1+=A*(r-a*arctangent)+B*T(.5)*logarithm;
    T ratio=a*s/(bb*r),log_ratio=T(0);
    if(wp::abs(ratio)<=T(.5)){
        log_ratio=wp::log((T(1)+ratio)/(T(1)-ratio));
    }else{
        // (bb*r)^2-(a*s)^2=d^2*(r^2+a^2). Keep the small
        // denominator factored when the endpoint is nearly collinear.
        log_ratio=(s<T(0)?T(-2):T(2))*wp::log((bb*r+a*wp::abs(s))/(d*wp::sqrt(r2+a2)));
    }
    P2+=A*(T(.5)*(s*r-x*ch)-a2*ch+T(.5)*a*bb*log_ratio)+B*(s-bb*wp::atan2(s,bb));
    T t=a/(bb+d);C e(d/r,s/r),cz=-mul(e,e);
    T rb=theta*wp::log(wp::sqrt(r2+a2)/(bb+d))+T(.5)*(li2(t*t*cz)[1]-li2(cz)[1]);
    C ie(t*s/r,-t*d/r),ic(-t*s/r,-t*d/r);
    T ra=(-theta*wp::atan2(a,r)+(li2(ie)-li2(ic))[0])/a;
    E+=A*(T(.5)*(s*r+x*ch)/T(3)-a2*ch+a*a2/d*(theta*arctangent-a*ra))
        +B*(s*T(.5)-a2/(T(2)*d)*(theta*logarithm-T(2)*rb));
    firstn=s/r*J3-P2;firstt=-d/r*J3+d*P1;
    second=T(.5)*d*((nc*nc+nt*nt)*E+(nc*nc-nt*nt)*(s/r2*J4-P2)+T(2)*nc*nt*d*(P1-J4/r2));
    radial3=J3;radial4=J4;
};
auto cap_endpoint=[&](T s,T d,T nc,T nt,bool circle){T r=circle?T(1):wp::sqrt(fma(s,s,d*d));
@CAP_ENDPOINT@
};
auto arc=[&](T s,T d,T nc,T nt){
    T radius=wp::sqrt(fma(s,s,d*d)),sn=s/radius,cs=d/radius,theta=wp::atan2(s,d);
    return V(J3one*sn,-J3one*cs,J4one*(T(.5)*(nc*nc+nt*nt)*theta+(nc*nc-nt*nt)*T(.5)*sn*cs+nc*nt*sn*sn));
};
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;T dx=vx[next]-vx[edge],dy=vy[next]-vy[edge];
    T length=wp::sqrt(fma(dx,dx,dy*dy)),tx=dx/length,ty=dy/length;
    // Form the signed edge determinant before normalizing its direction.
    // The product residual preserves exact collinearity in a lattice.
    T product=dx*vy[edge];
    T height=(fma(dy,vx[edge],-product)+fma(-dx,vy[edge],product))/length,d=wp::abs(height);
    if(d==T(0))continue;
    T sign=height>T(0)?T(1):T(-1),nx=sign*ty,ny=-sign*tx;
    T nc=fma(normal[0],nx,normal[1]*ny),nt=fma(normal[0],tx,normal[1]*ty);
    T lo=fma(tx,vx[edge],ty*vy[edge]),hi=lo+length,lower=lo,upper=lo;
    if(d<T(1)){T cut=wp::sqrt((T(1)-d)*(T(1)+d));lower=wp::max(lo,-cut);upper=wp::min(hi,cut);}
    V local=arc(hi,d,nc,nt)-arc(lo,d,nc,nt);
    if(upper>lower&&lower>lo&&upper<hi){
        C cap=full_cap(d);
        local-=V(-d*cap[0],T(0),T(2)*(nc*nc+nt*nt)*cap[1]-nc*nc*d*d*cap[0]);
    }else if(upper>lower&&d>=T(.7)){
        local-=cap_endpoint(upper,d,nc,nt,upper<hi)-cap_endpoint(lower,d,nc,nt,lower>lo);
    }else if(upper>lower){
        T ln,lt,ls,un,ut,us,j3,j4;
        endpoint(lower,d,nc,nt,lower>lo,ln,lt,ls,j3,j4);endpoint(upper,d,nc,nt,upper<hi,un,ut,us,j3,j4);
        local+=V(un-ln,ut-lt,us-ls)-(arc(upper,d,nc,nt)-arc(lower,d,nc,nt));
    }
    add(orientation*sign*V(fma(nx,local[0],tx*local[1]),fma(ny,local[0],ty*local[1]),local[2]));
}
V answer=total+error;answer[0]*=normalization/h;answer[1]*=normalization/h;answer[2]*=normalization;
return answer;
'''
    # Reuse the flat primitive's bounded complex elementary implementation.
    common=flat_source(precision,power)
    common=common[common.index('auto mul='):common.index('T a=T(.05)')]
    radial={4:('-0.323796481238661135022140759021','-0.140528593558378745965930397333'),6:('-0.286035522152560198376317440775','-0.108798434259022727349213847425'),8:('-0.255607700087526992182726423349','-0.0874578806937869972196881105566')}[power]
    radial1={4:'-0.931419719505644470770698209499',6:'-0.925070740835353504758905474334',8:'-0.914283619921098548022191674809'}[power]
    source=source.replace('@RADIAL1@','T('+radial1+')')
    source=source.replace('@RADIAL3@','T('+radial[0]+')').replace('@RADIAL4@','T('+radial[1]+')')
    source=source.replace('@CAP_ENDPOINT@',cap_source(precision,power))
    source=source.replace('@FLAT@',flat_source(precision,power))
    source=source.replace('@COMPLEX@',common).replace('@POLYNOMIAL@',polynomial_source(power))
    source=source.replace('@SCALAR@','float' if precision=='float32' else 'double').replace('@FMA@','::fmaf' if precision=='float32' else '::fma')

    @wp.func_native(source)
    def contractions(a:vec,b:vec,c:vec,q:vec,h:real,normal:vec,normalization:real)->result: ...

    return SimpleNamespace(**locals())
