#pragma once
#include <cmath>
#include <cstdint>
#include "edge_dual.h"
#ifdef __CUDACC__
#define B_HD __host__ __device__
#else
#define B_HD
#endif
namespace boundary_native {
template<class T> B_HD T minimum(T a,T b){return a<b?a:b;}
template<class T> B_HD T maximum(T a,T b){return a>b?a:b;}
template<class T> B_HD T absolute(T x){return x<T(0)?-x:x;}
template<class T> B_HD T clamp(T x,T a,T b){return minimum(maximum(x,a),b);}
template<class T> B_HD T root(T x){return x>T(0)?T(sqrt(x)):T(0);}
template<class T> B_HD T power(T x,T p){return T(pow(x,p));}
template<class T> B_HD T cross(T ax,T ay,T bx,T by){
#ifdef __CUDA_ARCH__
    if constexpr(sizeof(T)==4)return __fsub_rn(__fmul_rn(ax,by),__fmul_rn(ay,bx));
    else return __dsub_rn(__dmul_rn(ax,by),__dmul_rn(ay,bx));
#else
    volatile T left=ax*by,right=ay*bx;return left-right;
#endif
}
template<class T> B_HD T binomial(int n,int k){T v=1;for(int i=0;i<k;++i)v=v*T(n-i)/T(i+1);return v;}
template<class T> B_HD T im(int m,T s,T z){
    T zz=z*z,r2=s*s+zz,r=root(r2),val=s;int idx=0;
    if(m%2){T tail=0;if(z!=T(0)){T u=s/absolute(z),a=absolute(u),v=T(log(a+root(a*a+T(1))));if(u<T(0))v=-v;tail=zz*v;}val=(s*r+tail)/T(2);idx=1;}
    while(idx<m){idx+=2;T rp=idx%2?r*power(r2,T((idx-1)/2)):power(r2,T(idx/2));val=(s*rp+T(idx)*zz*val)/T(idx+1);}return val;
}
template<class T> B_HD T primitive(int j,int m,T s,T z){
    T zz=z*z,total=0;
    if(j%2==0){int h=j/2;for(int i=0;i<=h;++i){T sign=(h-i)%2?T(-1):T(1);total+=binomial<T>(h,i)*sign*power(zz,T(h-i))*im(m+2*i,s,z);}}
    else{int h=(j-1)/2;T r2=s*s+zz,r=root(r2);for(int i=0;i<=h;++i){int mm=m+2*i;T rp=mm%2?r*power(r2,T((mm+1)/2)):power(r2,T((mm+2)/2)),sign=(h-i)%2?T(-1):T(1);total+=binomial<T>(h,i)*sign*power(zz,T(h-i))*rp/T(mm+2);}}return total;
}
template<class T> B_HD T sdiff(int j,int m,T lo,T hi,T z){return primitive(j,m,hi,z)-primitive(j,m,lo,z);}
template<class T> B_HD T angle(T z,T lo,T hi){if(z==T(0))return 0;T y=z*(hi-lo),x=z*z+lo*hi;if(y==T(0)&&x==T(0))return 0;return T(atan2(y,x));}
// The primal omits a collinear edge's angle, but away from its endpoints
// its angle has a nonzero transverse derivative. Preserve that analytic
// limit without changing the existing principal-value primal convention.
template<class T> B_HD EdgeDual<T> angle(EdgeDual<T> z,EdgeDual<T> lo,EdgeDual<T> hi){
    auto y=z*(hi-lo),x=z*z+lo*hi;
    if(y.value==T(0)&&x.value==T(0))return EdgeDual<T>(0);
    auto result=atan2(y,x);
    if(z.value==T(0))result.value=T(0);
    return result;
}
template<class T> B_HD T ycoef(int a,int b,int j,T z,T n0,T n1,T t0,T t1){
    T total=0;for(int ja=0;ja<=a;++ja){int jb=j-ja;if(jb>=0&&jb<=b){T ca=binomial<T>(a,ja)*power(t0,T(ja))*power(z*n0,T(a-ja)),cb=binomial<T>(b,jb)*power(t1,T(jb))*power(z*n1,T(b-jb));total+=ca*cb;}}return total;
}
template<class T, class S=T> struct EdgeArgs {
    const int64_t *pair_q,*pair_e,*edges;const T *pos,*sup,*verts,*radii,*cc,*mr,*gx,*gw;
    const int32_t *e,*v,*cn;T* out;int64_t pairs,nq,nv,ne;int nE,nV,nodes,panels;bool cheb;T* jac=nullptr;
    B_HD S clenshaw(int c0,int c1,S x)const{S b1=0,b2=0;for(int k=0;k<c1-c0-1;++k){S t=S(2)*x*b1-b2+S(cc[c1-1-k]);b2=b1;b1=t;}return x*b1-b2+S(cc[c0]);}
    B_HD S integral(int a,int b,int c0,int c1,S lo,S hi,S z,S R,S n0,S n1,S t0,S t1)const{
        S total=0;
        if(!cheb){for(int j=0;j<=a+b;++j){S yc=ycoef(a,b,j,z,n0,n1,t0,t1);if(nonzero(yc)){S inner=0;for(int k=c0;k<c1;++k)inner+=S(cc[k])*sdiff(j,cn[k],lo,hi,z);total+=yc*inner;}}return total;}
        S az=absolute(z);
        for(int side=0;side<2;++side){S sign=side?S(-1):S(1),tl=maximum(side?-hi:lo,S(0)),th=maximum(side?-lo:hi,S(0));
            for(int j=0;j<=panels;++j){S ba=j>=1?az*power(S(2),S(j-1)):S(0),bb=j<panels?az*power(S(2),S(j)):th,pa=clamp(ba,tl,th),pb=clamp(bb,tl,th);
                if(pb>pa){S half=(pb-pa)/S(2),mid=(pa+pb)/S(2);for(int k=0;k<nodes;++k){S s=sign*(mid+half*S(gx[k])),r=root(s*s+z*z),x=clamp(S(2)*r/R-S(1),S(-1),S(1)),y0=z*n0+s*t0,y1=z*n1+s*t1,m=1;for(int n=0;n<a;++n)m*=y0;for(int n=0;n<b;++n)m*=y1;total+=half*S(gw[k])*m*clenshaw(c0,c1,x);}}}
        }return total;
    }
    B_HD void operator()(int64_t tid)const{
        int64_t ei=pair_e[tid],qi=pair_q[tid];if(ei<0||ei>=ne||qi<0||qi>=nq)return;
        int64_t va=edges[2*ei],vb=edges[2*ei+1];if(va<0||va>=nv||vb<0||vb>=nv)return;
        S h=EdgeSeed<S>::make(sup[qi],2),px=(EdgeSeed<S>::make(verts[2*va],3)-EdgeSeed<S>::make(pos[2*qi],0))/h,py=(EdgeSeed<S>::make(verts[2*va+1],4)-EdgeSeed<S>::make(pos[2*qi+1],1))/h,qx=(EdgeSeed<S>::make(verts[2*vb],5)-EdgeSeed<S>::make(pos[2*qi],0))/h,qy=(EdgeSeed<S>::make(verts[2*vb+1],6)-EdgeSeed<S>::make(pos[2*qi+1],1))/h;
        S dx=qx-px,dy=qy-py,ell=root(dx*dx+dy*dy);if(ell==S(0))return;
        S t0=dx/ell,t1=dy/ell,n0=t1,n1=-t0,z=cross(px,py,qx,qy)/ell,s0=(dx*px+dy*py)/ell,s1=(dx*qx+dy*qy)/ell,az=absolute(z),ch[9]={};
        for(int t=0;t<nE;++t){const int32_t* row=e+9*t;if(row[5]!=1&&row[6]!=2){S R=radii[row[4]];if(az<R){S L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);if(lo<hi){S ni=row[1]==1?n1:n0;ch[row[0]]+=ni*integral(row[2],row[3],row[7],row[8],lo,hi,z,R,n0,n1,t0,t1);}}}}
        for(int t=0;t<nV;++t){const int32_t* row=v+6*t;if(row[2]!=1&&row[3]!=2){S R=radii[row[1]];if(az<R){S L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);if(lo<hi){S poly=0;if(cheb)poly=integral(0,0,row[4],row[5],lo,hi,z,R,n0,n1,t0,t1);else for(int k=row[4];k<row[5];++k)poly+=S(cc[k])/S(cn[k]+2)*sdiff(0,cn[k],lo,hi,z);ch[row[0]]=(ch[row[0]]+z*poly)-S(mr[t])*angle(z,lo,hi);}}}}
        S invpi=S(0.3183098861837907);for(int k=0;k<9;++k)store(out,jac,9*tid+k,invpi*ch[k]);
    }
};
} // namespace boundary_native
