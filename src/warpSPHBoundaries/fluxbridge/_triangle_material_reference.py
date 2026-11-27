"""Clipped radial profiles in material coordinates; no Cartesian moment expansion.

Euler/Bernstein transport follows the archived reference-material derivation.
Endpoint/radial state is shared across all requested terms. Circular closure
uses actual circle arcs inside the triangle, rather than large cancelling arcs
outside it. Workspace reuses the existing bounded general producer tile.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,factorial
from types import SimpleNamespace
import warp as wp
from ._triangle_interval_collection import radial_source,_t_legendre,_literal,_specialize
from ..edge.kernels import KERNELS

wp.set_module_options({'enable_backward':False,'fuse_fp':False})



_TEMPLATE = r'''
using T=SCALAR;constexpr int N=DEGREE,NM=(N+1)*(N+2)/2;
CHOOSE
auto power=[](T x,int n){T v=T(1);for(int j=0;j<n;++j)v*=x;return v;};
auto add=[](T &v,T &e,T x){T z=v+x;e+=wp::abs(v)>=wp::abs(x)?(v-z)+x:(x-z)+v;v=z;};
COEFFICIENT
auto px=[&](int i){return i==0?a[0]:i==1?b[0]:c[0];};auto py=[&](int i){return i==0?a[1]:i==1?b[1]:c[1];};
T ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-uy*vx;
T orientation=det>T(0)?T(1):T(-1);
T gx=vy/det,gy=-vx/det,kx=-uy/det,ky=ux/det;
T q1=-gx*a[0]-gy*a[1],q2=-kx*a[0]-ky*a[1],q0=T(1)-q1-q2;auto query=[&](int i){return i==0?q0:i==1?q1:q2;};
auto wptr=[&](int i){return (T*)((char*)work.data+slot*work.strides[0]+i*work.strides[1]);};
auto mptr=[&](int i){return (T*)((char*)moments.data+slot*moments.strides[0]+i*moments.strides[1]);};
for(int i=0;i<NM;++i){*wptr(i)=T(0);*wptr(NM+i)=T(0);}
auto accumulate=[&](int i,T x){add(*wptr(i),*wptr(NM+i),x);};
#if defined(__CUDA_ARCH__)
__shared__ T cache_values[NM][64];
auto read=[&](int i){return ((volatile T*)cache_values)[i*64+threadIdx.x];};
auto write=[&](int i,T v){((volatile T*)cache_values)[i*64+threadIdx.x]=v;};
auto state=[&](int i)->volatile T& {return ((volatile T*)cache_values)[i*64+threadIdx.x];};
#else
T cache_values[NM];auto read=[&](int i){return cache_values[i];};auto write=[&](int i,T v){cache_values[i]=v;};
auto state=[&](int i)->volatile T& {return cache_values[i];};
#endif
// Edge transport has only two nonzero edge barycentrics. All radial families
// below share one elementary endpoint preparation, not one per output moment.
auto edge=[&](wp::vec_t<3,T> p,wp::vec_t<3,T> q,T tau0,T tau1,T R,int block,int ia,int ib){
RADIAL

RADIAL_MONOMIALS
EDGE_MOMENTS
};
for(int block=0;block<BLOCK_COUNT;++block){
    T R=RADIUS;
    for(int ia=0;ia<3;++ia){int ib=(ia+1)%3;T dx=px(ib)-px(ia),dy=py(ib)-py(ia),length=wp::sqrt(dx*dx+dy*dy),tx=dx/length,ty=dy/length;
        T lo=tx*px(ia)+ty*py(ia),hi=lo+length,height=ty*px(ia)-tx*py(ia);
        if(wp::abs(height)>=R)continue;
        T cut=wp::sqrt((R-wp::abs(height))*(R+wp::abs(height))),lower=wp::max(lo,-cut),upper=wp::min(hi,cut);
        if(upper>lower){
            T t0=(lower-lo)/length,t1=(upper-lo)/length;
            wp::vec_t<3,T> p((px(ia)+t0*dx)/R,(py(ia)+t0*dy)/R,T(0));
            wp::vec_t<3,T> q((px(ia)+t1*dx)/R,(py(ia)+t1*dy)/R,T(0));
            edge(p,q,t0,t1,R,block,ia,ib);
        }
    }
    // Partition only at actual circle/edge crossings and quadrant boundaries.
    // Each accepted arc lies inside the triangle and has width <=pi/2.
    T ax[10]={T(1),T(0),T(-1),T(0)},ay[10]={T(0),T(1),T(0),T(-1)};
    T angle[10]={T(0),T(PI)*T(.5),T(PI),T(PI)*T(1.5)};int count=4;
    for(int ia=0;ia<3;++ia){int ib=(ia+1)%3;T dx=px(ib)-px(ia),dy=py(ib)-py(ia),length=wp::sqrt(dx*dx+dy*dy),tx=dx/length,ty=dy/length;
        T lo=tx*px(ia)+ty*py(ia),height=ty*px(ia)-tx*py(ia);
        if(wp::abs(height)>=R)continue;
        T cut=wp::sqrt((R-wp::abs(height))*(R+wp::abs(height)));
        for(int side=0;side<2;++side){T s=side?cut:-cut,t=(s-lo)/length;
            if(t>T(0)&&t<T(1)){T x=(px(ia)+t*dx)/R,y=(py(ia)+t*dy)/R;
                T theta=wp::atan2(y,x);if(theta<T(0))theta+=T(2)*T(PI);
                ax[count]=x;ay[count]=y;angle[count++]=theta;
            }
        }
    }
    for(int i=1;i<count;++i){T x=ax[i],y=ay[i],theta=angle[i];int j=i;
        while(j>0&&angle[j-1]>theta){angle[j]=angle[j-1];ax[j]=ax[j-1];ay[j]=ay[j-1];--j;}
        angle[j]=theta;ax[j]=x;ay[j]=y;
    }
    for(int part=0;part<count;++part){int next=(part+1)%count;
        T width=angle[next]-angle[part];if(next==0)width+=T(2)*T(PI);if(width<=T(0))continue;
        T mx=ax[part]+ax[next],my=ay[part]+ay[next],length=wp::sqrt(mx*mx+my*my);mx/=length;my/=length;
        bool inside=true;for(int i=0;i<3;++i){int j=(i+1)%3;inside=inside&&orientation*((px(j)-px(i))*(R*my-py(i))-(py(j)-py(i))*(R*mx-px(i)))>=T(0);}
        if(!inside)continue;
        T coshalf=length*T(.5),dx=ax[part]-ax[next],dy=ay[part]-ay[next];
        T z=(dx*dx+dy*dy)/(T(8)*(T(1)+coshalf)),sine=wp::sqrt(z),H[N+1];
ARC_SEEDS
        auto rg=[&](int i){return i==0?-R*((gx+kx)*mx+(gy+ky)*my):i==1?R*(gx*mx+gy*my):R*(kx*mx+ky*my);};
        auto tg=[&](int i){return i==0?-R*(-(gx+kx)*my+(gy+ky)*mx):i==1?R*(-gx*my+gy*mx):R*(-kx*my+ky*mx);};
ARC_MOMENTS
OUTPUT_MOMENTS
'''

_EDGE_QUERY = r'''for(int k=0;k<=N;++k)for(int j=0;j<=k;++j){
    T polynomial[N+1]={};polynomial[0]=T(1);int order=0;
    T mid=(tau0+tau1)*T(.5),half=(tau1-tau0)*T(.5);
    for(int axis=0;axis<2;++axis)for(int f=0;f<(axis==0?k-j:j);++f){
        ++order;T la=axis==0?T(ia==1):T(ia==2),lb=axis==0?T(ib==1):T(ib==2);T off=la+(lb-la)*mid-(axis==0?q1:q2),slope=(lb-la)*half;
        POLYNOMIAL_UPDATE
    }
    T value=T(0),error=T(0);
    MOMENT_CONTRACTION
    accumulate(k*(k+1)/2+j,orientation*flux*R*R*T(.5)*(value+error)/T(PI));
}
'''

_EDGE_RAY = r'''for(int k=0;k<=N;++k)for(int j=0;j<=k;++j){
    T polynomial[N+1]={};polynomial[0]=T(1);int order=0;
    T mid=(tau0+tau1)*T(.5),half=(tau1-tau0)*T(.5);
    for(int axis=0;axis<2;++axis)for(int f=0;f<(axis==0?k-j:j);++f){
        ++order;T off=axis==0?T(1)-mid:mid,slope=axis==0?-half:half;
        POLYNOMIAL_UPDATE
    }
    T value=T(0),error=T(0);
    MOMENT_CONTRACTION
    write(k*(k+1)/2+j,orientation*flux*R*R*T(.5)*(value+error)/T(PI));
}
int ic=3-ia-ib;
for(int d=0;d<=N;++d)for(int z=0;z<=d;++z){
    auto alpha=[&](int i){return i==0?N-d:i==1?d-z:z;};T total=T(0),error=T(0);
    int multiplier=choose(N,alpha(0))*choose(N-alpha(0),alpha(1));
    for(int i=0;i<=alpha(ia);++i)for(int j=0;j<=alpha(ib);++j){
        T weight=T(multiplier*choose(alpha(ia),i)*choose(alpha(ib),j));
        weight*=power(query(ia),alpha(ia)-i)*power(query(ib),alpha(ib)-j)*power(query(ic),alpha(ic));
        add(total,error,weight*read((i+j)*(i+j+1)/2+j));
    }
    accumulate(d*(d+1)/2+z,total+error);
}
'''

_ARC_QUERY = r'''        auto middle=[&](int i){return rg(i);};auto quadratic=[&](int i){return -T(2)*z*rg(i);};auto odd=[&](int i){return T(2)*sine*tg(i);};
        for(int d=0;d<=N;++d)for(int b=0;b<=d;++b){
            auto alpha=[&](int i){return i==0?0:i==1?d-b:b;};T ev[N+1]={},od[N+1]={};ev[0]=T(1);
            for(int axis=0;axis<3;++axis){T mid=middle(axis),quad=quadratic(axis),oaxis=odd(axis);
                for(int f=0;f<alpha(axis);++f){ARC_REGISTER_UPDATE}
            }
            T total=T(0);ARC_REGISTER_CONTRACTION
            accumulate(d*(d+1)/2+b,radial_mass(block,d)/T(PI)*T(4)*sine*total);
        }
    }
}
'''

_ARC_RAY = r'''        auto middle=[&](int i){return query(i)+rg(i);};auto quadratic=[&](int i){return -T(2)*z*rg(i);};auto odd=[&](int i){return T(2)*sine*tg(i);};
        for(int d=0;d<=N;++d)for(int b=0;b<=d;++b){
            auto alpha=[&](int i){return i==0?N-d:i==1?d-b:b;};T ev[N+1]={},od[N+1]={};ev[0]=T(1);
            for(int axis=0;axis<3;++axis){T mid=middle(axis),quad=quadratic(axis),oaxis=odd(axis);
                for(int f=0;f<alpha(axis);++f){ARC_REGISTER_UPDATE}
            }
            T total=T(0);ARC_REGISTER_CONTRACTION
            write(d*(d+1)/2+b,T(choose(N,alpha(0))*choose(N-alpha(0),alpha(1)))*T(4)*sine*total);
        }
        for(int k=N;k>=0;--k){
            T factor=radial_mass(block,k)/T(PI);
            for(int d=0;d<=N;++d)for(int b=0;b<=d;++b){
                auto alpha=[&](int i){return i==0?N-d:i==1?d-b:b;};T total=T(0),error=T(0);
                for(int b0=0;b0<=wp::min(k,alpha(0));++b0)for(int b1=0;b1<=wp::min(k-b0,alpha(1));++b1){int b2=k-b0-b1;if(b2>alpha(2))continue;
                    int d0=alpha(0)-b0,d1=alpha(1)-b1,d2=alpha(2)-b2,dindex=k-b0;
                    T weight=T(choose(N,k)*choose(N-k,d0)*choose(N-k-d0,d1))*power(query(0),d0)*power(query(1),d1)*power(query(2),d2);
                    add(total,error,weight*read(dindex*(dindex+1)/2+b2));
                }
                accumulate(d*(d+1)/2+b,factor*(total+error));
            }
            if(k)for(int d=0;d<k;++d)for(int b=0;b<=d;++b){int index=d*(d+1)/2+b,child=(d+1)*(d+2)/2+b;
                write(index,(T(k-d)*read(index)+T(d-b+1)*read(child)+T(b+1)*read(child+1))/T(k));
            }
        }
    }
}
'''

_REDUCE = r'''// Degree reduction extracts every lambda1^a lambda2^b moment in O(N^3),
// without a dense conversion table or query-dependent moment translation.
for(int i=0;i<NM;++i)write(i,*wptr(i)+*wptr(NM+i));
for(int k=N;k>=0;--k){
    for(int b=0;b<=k;++b)*mptr(k*(k+1)/2+b)=read(k*(k+1)/2+b)/T(choose(k,b));
    if(k)for(int d=0;d<k;++d)for(int b=0;b<=d;++b){int index=d*(d+1)/2+b,child=(d+1)*(d+2)/2+b;
        write(index,(T(k-d)*read(index)+T(d-b+1)*read(child)+T(b+1)*read(child+1))/T(k));
    }
}
*mptr(NM)=T(3);return;
'''


def _cap_even_source(block,degree,beta,fixed_degree=None,moment=0,K=6):
    """Collect s*Q+C*atanh(t) as t*H(1-r,t**2)+C*R_K(t).

    Same exact primitive/shift algebra as TrianglePlan; no profile tables.
    R_K is shared between all degrees, with its domain/tail bound documented
    in docs/derivations/fluxbridge-material-profile.md.
    """
    from .triangle_plan import primitive,add,shift
    code=f'auto cap{moment}=[&](int k)->T {{T h0=T(0),h1=T(0),lc=T(0);'
    if fixed_degree is None:code+='switch(k){'
    for k in range(degree+1):
        if fixed_degree is not None and k!=fixed_degree:continue
        q,c=primitive({n:a*beta(n,k) for n,a in enumerate(block.coeffs) if a},moment)
        h={}
        for (n,p),a in q.items():
            for j in range(p+1):add(h,(n+2*p+1,j),a*comb(p,j)*(-1)**j)
        for p,a in c.items():
            for j in range(p+1):
                for i in range(K):add(h,(2*p,i+j),a*comb(p,j)*(-1)**j/F(2*i+1))
        h=shift(h,0)
        if fixed_degree is None:code+=f'case {k}:{{'
        for i in range(max(i for i,j in h),-1,-1):
            row={j:a for (n,j),a in h.items() if n==i};ex0=ex1='T(0)'
            for j in range(max(row,default=0),-1,-1):
                ex0=f'FMA({ex0},v0,{_literal(row.get(j,F(0)))})';ex1=f'FMA({ex1},v1,{_literal(row.get(j,F(0)))})'
            code+=f'h0=FMA(h0,T(1)-r0,{ex0});h1=FMA(h1,T(1)-r1,{ex1});'
        for p in range(max(c,default=0),-1,-1):code+=f'lc=FMA(lc,c2,{_literal(c.get(p,F(0)))});'
        if fixed_degree is None:code+='break;}'
    if fixed_degree is None:code+='}'
    code+='return (t1*h1-t0*h0+lc*taildiff)/L;};'
    return code


def _higher_profile_source(block,beta,k,m):
    """Collect one whole-profile primitive before rounding, using the existing
    exact compiler algebra. Consumed only in the long-interval chart C<=A;
    there |middle|/L<=1, so centring does not amplify short-edge cancellation.
    """
    from .triangle_plan import primitive,shift
    q,c=primitive({n:a*beta(n,k) for n,a in enumerate(block.coeffs) if a},m)
    shifted=shift(q,0)
    code=f'auto collected_raw{m}=[&](){{T p0=T(0),p1=T(0),lc=T(0);'
    # Reuse the canonical endpoint charts. Expanding a high radial power in
    # 1-r near the origin creates cancellation before edge centring.
    code+='auto endpoint=[&](T r){T p=T(0);if(r<T(.5)){'
    for up,poly in ((False,q),(True,shifted)):
        if up:code+='return p;}else{'
        for j in range(max(n for n,cp in poly),-1,-1):
            row={cp:a for (n,cp),a in poly.items() if n==j};expr='T(0)'
            for cp in range(max(row,default=0),-1,-1):
                expr='FMA('+expr+',c2,'+_literal(row.get(cp,F(0)))+')'
            code+='p=FMA(p,'+('T(1)-r' if up else 'r')+','+expr+');'
    code+='return p;}};p0=endpoint(r0);p1=endpoint(r1);'
    if m%2:
        # Preserve the rationalized radius difference for close endpoints.
        # A pair straddling r=1/2 uses the two separately conditioned endpoints.
        code+='if((r0<T(.5))==(r1<T(.5))){T p=T(0),dd=T(0);if(r0<T(.5)){'
        for up,poly in ((False,q),(True,shifted)):
            if up:code+='return dr*dd/L;}else{'
            for j in range(max(n for n,cp in poly),-1,-1):
                row={cp:a for (n,cp),a in poly.items() if n==j};expr='T(0)'
                for cp in range(max(row,default=0),-1,-1):
                    expr='FMA('+expr+',c2,'+_literal(row.get(cp,F(0)))+')'
                code+='dd=FMA(dd,'+('T(1)-r1' if up else 'r1')+',p);p=FMA(p,'+('T(1)-r0' if up else 'r0')+','+expr+');'
        code+='return -dr*dd/L;}}return (p1-p0)/L;};'

    else:
        for cp in range(max(c,default=0),-1,-1):
            code+='lc=FMA(lc,c2,'+_literal(c.get(cp,F(0)))+');'
        code+='return FMA(lc,logarithm,FMA(su,p1,-sl*p0))/L;};'
    return code


def _cap_preparation(precision):
    # A restricted normal chart makes the shared atanh remainder geometrically
    # convergent (t**2<=1/4). Crossing the footpoint avoids endpoint subtraction.
    code='T t0=sl/r0,t1=su/r1,v0=t0*t0,v1=t1*t1;bool cap=sl<=T(0)&&su>=T(0)&&r0>=T(.5)&&r1>=T(.5)&&wp::max(v0,v1)<=T(.25);T taildiff=T(0);if(cap){auto tail=[&](T t){T v=t*t,z=T(0);'
    count=12 if precision=='float32' else 24
    for i in range(count-1,-1,-1):
        code+=f'z=FMA(z,v,{_literal(F(1,13+2*i))});'
    code+='return power(t,13)*z;};taildiff=tail(t1)-tail(t0);}'
    return code

def _mean_source(block,degree,beta,second=False,fixed_degree=None):
    """Compile J0/J2 endpoint primitives, collecting coefficients before rounding."""
    coefficients={};logs={}
    for k in range(degree+1):
        for n,c in enumerate(block.coeffs):
            if not c:continue
            for shift,sign,offset in ([(2,1,0),(0,-1,1)] if second else [(0,1,0)]):
                factor=c*beta(n,k)*sign;power=n+shift;cp=offset
                while power>=2:
                    value=factor/F(power+1)
                    for up in range(power+1):
                        key=k,up,cp
                        coefficients[key]=coefficients.get(key,F(0))+value*comb(power,up)*(-1)**up
                    factor*=F(power,power+1);power-=2;cp+=1
                if power==0:
                    key=k,0,cp;coefficients[key]=coefficients.get(key,F(0))+factor
                else:
                    for up in range(2):
                        key=k,up,cp;coefficients[key]=coefficients.get(key,F(0))+factor/F(2)*(-1)**up
                    logs[k,cp+1]=logs.get((k,cp+1),F(0))+factor/F(2)
    code='auto '+('collected_second_raw' if second else 'collected_mean')+'=[&](int k)->T {T p0=T(0),p1=T(0),dd=T(0),logc=T(0);'
    if fixed_degree is None:code+='switch(k){'
    for k in range(degree+1):
        if fixed_degree is not None and k!=fixed_degree:continue
        if fixed_degree is None:code+=f'case {k}:{{'
        for up in range(len(block.coeffs)+(1 if second else -1),-1,-1):
            row={c:v for (d,u,c),v in coefficients.items() if d==k and u==up and v}
            expr='T(0)'
            for cp in range(max(row,default=0),-1,-1):
                expr='FMA('+expr+',c2,'+_literal(row.get(cp,F(0)))+')'
            code+='{T c='+expr+';dd=FMA(dd,T(1)-r1,p0);p0=FMA(p0,T(1)-r0,c);p1=FMA(p1,T(1)-r1,c);}'
        for cp in range(max(c for (d,c),v in logs.items() if d==k),-1,-1):
            code+='logc=FMA(logc,c2,'+_literal(logs.get((k,cp),F(0)))+');'
        if fixed_degree is None:code+='break;}'
    if fixed_degree is None:code+='}'
    code+='T value=C<=A ? FMA(su,p1,-sl*p0) : FMA(ds,p1,-sl*dr*dd);return FMA(logc,logarithm,value)/L;};'
    if second:code+='auto collected_second=[&](int k)->T {T mid=T(.5)*(sl+su),value=FMA(mid*mid,collected_mean(k),collected_second_raw(k));value=FMA(-T(2)*mid,collected_first_raw(k),value);return value/(L*L);};'
    moment=2 if second else 0
    return _cap_even_source(block,degree,beta,fixed_degree,moment)+code.replace('T value=C<=A ?',f'if(cap)return cap{moment}(k);T value=C<=A ?')


def _first_source(block,degree,beta,third=False,fixed_degree=None):
    # J1/J3: s ds=r dr gives a finite radial polynomial, not a new profile table.
    code='auto '+('collected_third_raw' if third else 'collected_first_raw')+'=[&](int k)->T {T p=T(0),dd=T(0);'
    if fixed_degree is None:code+='switch(k){'
    for k in range(degree+1):
        if fixed_degree is not None and k!=fixed_degree:continue
        coefficients={}
        for shift,sign,cp in ([(4,1,0),(2,-1,1)] if third else [(2,1,0)]):
            for j in range(len(block.coeffs)+shift):
                coefficients[j,cp]=sum(c*beta(n,k)*F(comb(n+shift,j)*(-1)**j*sign,n+shift) for n,c in enumerate(block.coeffs) if n+shift>=j)
        if fixed_degree is None:code+=f'case {k}:{{'
        for j in range(len(block.coeffs)+(3 if third else 1),-1,-1):
            expr=_literal(coefficients.get((j,0),F(0)))
            if third:expr='FMA(c2,'+_literal(coefficients.get((j,1),F(0)))+','+expr+')'
            code+='dd=FMA(dd,T(1)-r1,p);p=FMA(p,T(1)-r0,'+expr+');'
        if fixed_degree is None:code+='break;}'
    if fixed_degree is None:code+='}'
    code+='return -dr*dd/L;};'
    if third:code+='auto collected_third=[&](int k)->T {T mid=T(.5)*(sl+su),value=FMA(-mid*mid*mid,collected_mean(k),collected_third_raw(k));value=FMA(T(3)*mid*mid,collected_first_raw(k),value);value=FMA(-T(3)*mid,collected_second_raw(k),value);return value/(L*L*L);};'
    else:code+='auto collected_first=[&](int k)->T {T mid=T(.5)*(sl+su);return FMA(-mid,collected_mean(k),collected_first_raw(k))/L;};'
    return code


@lru_cache(None)
def functions(precision,degree,homogeneous=False,query_centered=False,kernel="cubic",*,local=False,point_cap=False):
    if local and (not 2<=degree<=4 or not homogeneous or query_centered):
        raise ValueError('local material projection requires degree-two to degree-four Bernstein moments')
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    scalar='float' if precision=='float32' else 'double'
    blocks=KERNELS[kernel].blocks
    stride=max(len(b.coeffs) for b in blocks)
    odd=sorted({n for b in blocks for n,c in enumerate(b.coeffs) if c and n%2})
    beta=(lambda n,k:F(1,n+k+2)) if query_centered else (lambda n,k:F(factorial(n+k+1)*factorial(degree-k),factorial(n+degree+2)))
    coefficient='auto coefficient=[](int block,int k,int n)->T {switch((block*(N+1)+k)*STRIDE+n){'
    for b,block in enumerate(blocks):
        for k in range(degree+1):
            for n,c in enumerate(block.coeffs):
                if c:coefficient+=f'case {(b*(degree+1)+k)*stride+n}:return {_literal(c*block.R**n*beta(n,k))};'
    coefficient+='}return T(0);};'
    coefficient=coefficient.replace('STRIDE',str(stride))
    arc='auto radial_mass=[](int block,int k)->T {switch(block*(N+1)+k){'
    for b,block in enumerate(blocks):
        for k in range(degree+1):
            value=sum(c*block.R**(n+2)*beta(n,k) for n,c in enumerate(block.coeffs))
            arc+=f'case {b*(degree+1)+k}:return {_literal(value)};'
    coefficient+=arc+'}return T(0);};'
    source=_TEMPLATE.replace('EDGE_MOMENTS\n',_EDGE_QUERY if query_centered else _EDGE_RAY)
    source=source.replace('ARC_MOMENTS\n',_ARC_QUERY if query_centered else _ARC_RAY)
    use_cap=degree==1 or local or point_cap
    if use_cap:
        # A support-sized cut on a long wall can be thousands of supports
        # from an endpoint. Reconstruct the point from its small normal and
        # tangent components instead of subtracting two long positions.
        source=source.replace('hi=lo+length','hi=tx*px(ib)+ty*py(ib)')
        for t,coord,index in [('t0','lower','ia'),('t1','upper','ib')]:
            crossing='lower>lo' if t=='t0' else 'upper<hi'
            source=source.replace(f'(px(ia)+{t}*dx)/R',f'({crossing}?FMA(tx,{coord},ty*height):px({index}))/R')
            source=source.replace(f'(py(ia)+{t}*dy)/R',f'({crossing}?FMA(ty,{coord},-tx*height):py({index}))/R')
        source=source.replace('(px(ia)+t*dx)/R','FMA(tx,s,ty*height)/R')
        source=source.replace('(py(ia)+t*dy)/R','FMA(ty,s,-tx*height)/R')
    if local:
        # Integrate and consume one Bernstein vector per interaction.
        begin=source.index('auto wptr=')
        end=source.index('// Edge transport',begin)
        source=source[:begin]+r"""
wp::vec_t<NM,T> values(T(0)),errors(T(0)),scratch(T(0));
auto accumulate=[&](int i,T x){add(values[i],errors[i],x);};
auto read=[&](int i){return scratch[i];};
auto write=[&](int i,T x){scratch[i]=x;};
auto state=[&](int i)->T& {return scratch[i];};
"""+source[end:]
        output='return values+errors;'
    elif query_centered:output='for(int i=0;i<NM;++i)*mptr(i)=*wptr(i)+*wptr(NM+i);*mptr(NM)=T(1);return;\n'
    elif homogeneous:output='for(int i=0;i<NM;++i)*mptr(i)=*wptr(i)+*wptr(NM+i);*mptr(NM)=T(5);return;\n'
    else:output=_REDUCE
    if use_cap:
        if local:
            end='return result;'
        elif homogeneous:
            end='for(int i=0;i<NM;++i)*mptr(i)=result[i];*mptr(NM)=T(5);return;'
        else:
            end=r'''
for(int k=N;k>=0;--k){
    for(int b=0;b<=k;++b)*mptr(k*(k+1)/2+b)=result[k*(k+1)/2+b]/T(choose(k,b));
    if(k)for(int d=0;d<k;++d)for(int b=0;b<=d;++b){
        int index=d*(d+1)/2+b,child=(d+1)*(d+2)/2+b;
        result[index]=(T(k-d)*result[index]+T(d-b+1)*result[child]+T(b+1)*result[child+1])/T(k);
    }
}
*mptr(NM)=T(3);return;
'''
        from ._triangle_material_cap import source as cap_source
        source=source.replace('// Edge transport',cap_source(precision,kernel,degree,end)+'\n// Edge transport')
    source=source.replace('OUTPUT_MOMENTS\n',output)
    choose='auto choose=[](int n,int k)->int {k=k<n-k?k:n-k;unsigned long long row=0;switch(n){'+''.join('case '+str(n)+':row='+str(sum(comb(n,k)<<(7*k) for k in range(n//2+1)))+'ull;break;' for n in range(degree+1))+'}return static_cast<int>((row>>(7*k))&127ull);};'
    source=source.replace('CHOOSE',choose).replace('BLOCK_COUNT',str(len(blocks)))
    source=source.replace('RADIUS', ''.join(f'block=={b}?{_literal(block.R)}:' for b,block in enumerate(blocks))+'T(0)')
    radial=radial_source(precision,degree,odd,shared_width=64)
    if precision=='float64':
        begin=radial.index('#if defined(__CUDA_ARCH__)');end=radial.index('#endif',begin)+len('#endif')
        radial=radial[:begin]+radial[end:]
        import re
        radial=re.sub(r'write_radial\([^;]+;', '',radial)
    polynomial=''.join(f'polynomial[{m}]=off*polynomial[{m}]'+(f'+slope*polynomial[{m-1}]' if m else '+T(0)')+';\n' for m in range(degree,-1,-1))
    source=source.replace('POLYNOMIAL_UPDATE',polynomial)
    contracted=''
    for m in range(degree+1):
        terms=[]
        for n in range(stride):
            if n in odd:moment=f'mu{n}[{m}]'
            elif n%2:continue
            else:
                # Polynomial radial powers use exact multinomial coefficients;
                # no endpoint division or numerical radial integration.
                row={(0,0,0):F(1)}
                for _ in range(n//2):
                    nxt={}
                    for abc,c in row.items():
                        for axis in range(3):
                            powers=list(abc);powers[axis]+=1;powers=tuple(powers)
                            nxt[powers]=nxt.get(powers,F(0))+c
                    row=nxt
                parts=[]
                for (cc,bb,aa),c in row.items():
                    order=m+bb+2*aa
                    if order%2==0:
                        parts.append(_literal(c*F(2,order+1))+''.join('*'+name for name,count in [('C',cc),('B',bb),('A',aa)] for _ in range(count)))
                moment='('+(' + '.join(parts) or 'T(0)')+')'
            terms.append(f'w=FMA(coefficient(block,k,{n}),{moment},w);')
        contracted+=f'if(k>={m}){{T w=T(0);'+''.join(terms)+f'add(value,error,polynomial[{m}]*w);}}\n'
    if kernel in ('w2','w6') or (kernel=='w4' and (degree<=2 or use_cap)):
        # Whole-profile collection avoids cancellation before rounding. The
        # C2 reconstruction/body-load fixture exposes W2's mean bias even when
        # an individual point action falls within its error budget.
        # The monomial conversion has consumed low Legendre entries. Their
        # low components are dead; higher entries are also dead in the
        # long-interval chart after whole-profile collection. Other moments remain
        # live below. Reuse them for the whole-profile seeds once per degree,
        # rather than recomputing each seed for every material monomial.
        radial_vector=f'mu{odd[0]}'
        raw=['collected_mean','collected_first_raw','collected_second_raw','collected_third_raw']
        # One degree dispatch exposes common endpoint/coefficient expressions
        # across the collected primitives to the compiler. The output still reuses
        # the same dead radial-vector entries; no additional tile is retained.
        collected=_cap_preparation(precision)+'auto collected=[&](int k){switch(k){'
        for k in range(degree+1):
            collected+=f'case {k}:{{'
            collected+=_mean_source(blocks[0],degree,beta,fixed_degree=k)
            if k>=1:collected+=_first_source(blocks[0],degree,beta,fixed_degree=k)
            if k>=2:collected+=_mean_source(blocks[0],degree,beta,True,fixed_degree=k)
            if k>=3:collected+=_first_source(blocks[0],degree,beta,True,fixed_degree=k)
            for m in range(4,k+1):
                collected+=_higher_profile_source(blocks[0],beta,k,m)
                collected+=f'if(C<=A){radial_vector}[{m}]=collected_raw{m}();'
            collected+=''.join(f'{radial_vector}[{m}]={raw[m]}(k);' for m in range(min(3,k)+1))
            collected+='break;}'
        collected+='}};'
        source=source.replace('RADIAL_MONOMIALS','RADIAL_MONOMIALS\n'+collected)
        prepare='collected(k);'
        prepare+='T middle=T(.5)*(sl+su);'
        for m in range(degree,3,-1):
            expr=f'{radial_vector}[{m}]'
            for j in range(m):
                expr='FMA('+_literal(F(comb(m,j)*(-1)**(m-j)))+f'*power(middle,{m-j}),{radial_vector}[{j}],'+expr+')'
            prepare+=f'if(C<=A&&k>={m}){radial_vector}[{m}]=('+expr+f')/power(L,{m});'
        if degree>=3:
            prepare+=f'if(k>=3){{T value=FMA(-middle*middle*middle,{radial_vector}[0],{radial_vector}[3]);value=FMA(T(3)*middle*middle,{radial_vector}[1],value);value=FMA(-T(3)*middle,{radial_vector}[2],value);{radial_vector}[3]=value/(L*L*L);}}'
        if degree>=2:
            prepare+=f'if(k>=2){{T value=FMA(middle*middle,{radial_vector}[0],{radial_vector}[2]);value=FMA(-T(2)*middle,{radial_vector}[1],value);{radial_vector}[2]=value/(L*L);}}'
        if degree>=1:prepare+=f'if(k>=1){radial_vector}[1]=FMA(-middle,{radial_vector}[0],{radial_vector}[1])/L;'
        source=source.replace('for(int k=0;k<=N;++k)for(int j=0;j<=k;++j){', 'for(int k=0;k<=N;++k){'+prepare+'for(int j=0;j<=k;++j){')
        marker='accumulate(k*(k+1)/2+j,orientation*flux*R*R*T(.5)*(value+error)/T(PI));\n}'
        source=source.replace(marker,marker+'}')
        marker='write(k*(k+1)/2+j,orientation*flux*R*R*T(.5)*(value+error)/T(PI));\n}'
        source=source.replace(marker,marker+'}')
        # Replace entire low-order contractions, including their now-dead
        # separately weighted radial expressions, with the reused scalar.
        import re
        for m in range(min(3,degree)+1):
            contracted=re.sub(r'if\(k>='+str(m)+r'\)\{[^\n]+\}\n', f'if(k>={m})add(value,error,polynomial[{m}]*{radial_vector}[{m}]);\n', contracted)
        for m in range(4,degree+1):
            # Do not evaluate the separated radial contraction when the
            # collected value is available. Its overwritten entry is dead.
            start=f'if(k>={m}){{T w=T(0);'
            stop=f'add(value,error,polynomial[{m}]*w);}}'
            contracted=contracted.replace(start,f'if(k>={m}){{T w;if(C<=A)w={radial_vector}[{m}];else{{w=T(0);')
            contracted=contracted.replace(stop,f'}}add(value,error,polynomial[{m}]*w);}}')
    source=source.replace('MOMENT_CONTRACTION',contracted)
    update=''
    for j in range(degree,-1,-1):
        update+=f'{{T e=mid*ev[{j}],o=mid*od[{j}]+oaxis*ev[{j}];'
        if j:update+=f'e+=quad*ev[{j-1}]+oaxis*od[{j-1}];o+=quad*od[{j-1}];'
        if j>1:update+=f'e-=oaxis*z*od[{j-2}];'
        update+=f'ev[{j}]=e;od[{j}]=o;}}\n'
    source=source.replace('ARC_REGISTER_UPDATE',update).replace('ARC_REGISTER_CONTRACTION',''.join(f'total+=ev[{j}]*H[{j}];\n' for j in range(degree+1)))
    tleg=_t_legendre(degree);monomials=''
    for n in odd:
        for j in range(degree,-1,-1):
            monomials+=f'mu{n}[{j}]='+ '+'.join(_literal(v)+f'*mu{n}[{k}]' for k,v in enumerate(tleg[j]) if v)+';\n'
    # At most pi/2 per arc => z<=sin(pi/8)^2<.147. The positive analytic
    # elementary-function series has a tail <= z^count/((2j+2count+1)*(1-z)).
    count=12 if precision=='float32' else 24
    seeds=''
    for j in range(degree+1):
        seeds+='{T value=T(0);\n'
        for k in range(count-1,-1,-1):seeds+='value=value*z+'+_literal(F(comb(2*k,k),4**k*(2*j+2*k+1)))+';\n'
        seeds+=f'H[{j}]=value;}}\n'
    source=source.replace('FMA','::fmaf' if precision=='float32' else '::fma').replace('SCALAR',scalar).replace('DEGREE',str(degree)).replace('COEFFICIENT',coefficient).replace('RADIAL_MONOMIALS',monomials).replace('RADIAL',radial).replace('ARC_SEEDS',seeds).replace('PI',repr(wp.pi))
    if local:
        projected=wp.types.vector(length=(degree+1)*(degree+2)//2,dtype=real)
        @wp.func_native(source)
        def integrals(a:vec,b:vec,c:vec,series:wp.array2d(dtype=real))->projected: ...
        return integrals
    @wp.func_native(source)
    @_specialize(kernel+'_'+str(degree)+'_'+str(int(homogeneous))+'_'+str(int(query_centered))+'_'+str(int(point_cap)))
    def integrate(a:vec,b:vec,c:vec,work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),slot:int,series:wp.array2d(dtype=real)): ...
    return SimpleNamespace(integrate=integrate)
