#pragma once
#include <cmath>
#include <cstdint>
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
template<class T> B_HD T root(T x){return x>T(0)?T(::sqrt(x)):T(0);}
template<class T> B_HD T power(T x,T p){return T(::pow(x,p));}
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
    if(m%2){T tail=0;if(z!=T(0)){T u=s/absolute(z),a=absolute(u),v=T(::log(a+root(a*a+T(1))));if(u<T(0))v=-v;tail=zz*v;}val=(s*r+tail)/T(2);idx=1;}
    while(idx<m){idx+=2;T rp=idx%2?r*power(r2,T((idx-1)/2)):power(r2,T(idx/2));val=(s*rp+T(idx)*zz*val)/T(idx+1);}return val;
}
template<class T> B_HD T primitive(int j,int m,T s,T z){
    T zz=z*z,total=0;
    if(j%2==0){int h=j/2;for(int i=0;i<=h;++i){T sign=(h-i)%2?T(-1):T(1);total+=binomial<T>(h,i)*sign*power(zz,T(h-i))*im(m+2*i,s,z);}}
    else{int h=(j-1)/2;T r2=s*s+zz,r=root(r2);for(int i=0;i<=h;++i){int mm=m+2*i;T rp=mm%2?r*power(r2,T((mm+1)/2)):power(r2,T((mm+2)/2)),sign=(h-i)%2?T(-1):T(1);total+=binomial<T>(h,i)*sign*power(zz,T(h-i))*rp/T(mm+2);}}return total;
}
template<class T> B_HD T sdiff(int j,int m,T lo,T hi,T z){return primitive(j,m,hi,z)-primitive(j,m,lo,z);}
template<class T> B_HD T angle(T z,T lo,T hi){if(z==T(0))return 0;T y=z*(hi-lo),x=z*z+lo*hi;if(y==T(0)&&x==T(0))return 0;return T(::atan2(y,x));}
template<class T> B_HD T ycoef(int a,int b,int j,T z,T n0,T n1,T t0,T t1){
    T total=0;for(int ja=0;ja<=a;++ja){int jb=j-ja;if(jb>=0&&jb<=b){T ca=binomial<T>(a,ja)*power(t0,T(ja))*power(z*n0,T(a-ja)),cb=binomial<T>(b,jb)*power(t1,T(jb))*power(z*n1,T(b-jb));total+=ca*cb;}}return total;
}
template<class T> struct EdgeArgs {
    const int64_t *pair_q,*pair_e,*edges;const T *pos,*sup,*verts,*radii,*cc,*mr,*gx,*gw;
    const int32_t *e,*v,*cn;T* out;int64_t pairs,nq,nv,ne;int nE,nV,nodes,panels;bool cheb;
    B_HD T clenshaw(int c0,int c1,T x)const{T b1=0,b2=0;for(int k=0;k<c1-c0-1;++k){T t=T(2)*x*b1-b2+cc[c1-1-k];b2=b1;b1=t;}return x*b1-b2+cc[c0];}
    B_HD T integral(int a,int b,int c0,int c1,T lo,T hi,T z,T R,T n0,T n1,T t0,T t1)const{
        T total=0;
        if(!cheb){for(int j=0;j<=a+b;++j){T yc=ycoef(a,b,j,z,n0,n1,t0,t1);if(yc!=T(0)){T inner=0;for(int k=c0;k<c1;++k)inner+=cc[k]*sdiff(j,cn[k],lo,hi,z);total+=yc*inner;}}return total;}
        T az=absolute(z);
        for(int side=0;side<2;++side){T sign=side?T(-1):T(1),tl=maximum(side?-hi:lo,T(0)),th=maximum(side?-lo:hi,T(0));
            for(int j=0;j<=panels;++j){T ba=j>=1?az*power(T(2),T(j-1)):T(0),bb=j<panels?az*power(T(2),T(j)):th,pa=clamp(ba,tl,th),pb=clamp(bb,tl,th);
                if(pb>pa){T half=(pb-pa)/T(2),mid=(pa+pb)/T(2);for(int k=0;k<nodes;++k){T s=sign*(mid+half*gx[k]),r=root(s*s+z*z),x=clamp(T(2)*r/R-T(1),T(-1),T(1)),y0=z*n0+s*t0,y1=z*n1+s*t1,m=1;for(int n=0;n<a;++n)m*=y0;for(int n=0;n<b;++n)m*=y1;total+=half*gw[k]*m*clenshaw(c0,c1,x);}}}
        }return total;
    }
    B_HD void operator()(int64_t tid)const{
        int64_t ei=pair_e[tid],qi=pair_q[tid];if(ei<0||ei>=ne||qi<0||qi>=nq)return;
        int64_t va=edges[2*ei],vb=edges[2*ei+1];if(va<0||va>=nv||vb<0||vb>=nv)return;
        T h=sup[qi],px=(verts[2*va]-pos[2*qi])/h,py=(verts[2*va+1]-pos[2*qi+1])/h,qx=(verts[2*vb]-pos[2*qi])/h,qy=(verts[2*vb+1]-pos[2*qi+1])/h;
        T dx=qx-px,dy=qy-py,ell=root(dx*dx+dy*dy);if(ell==T(0))return;
        T t0=dx/ell,t1=dy/ell,n0=t1,n1=-t0,z=cross(px,py,qx,qy)/ell,s0=(dx*px+dy*py)/ell,s1=(dx*qx+dy*qy)/ell,az=absolute(z),ch[9]={};
        for(int t=0;t<nE;++t){const int32_t* row=e+9*t;if(row[5]!=1&&row[6]!=2){T R=radii[row[4]];if(az<R){T L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);if(lo<hi){T ni=row[1]==1?n1:n0;ch[row[0]]+=ni*integral(row[2],row[3],row[7],row[8],lo,hi,z,R,n0,n1,t0,t1);}}}}
        for(int t=0;t<nV;++t){const int32_t* row=v+6*t;if(row[2]!=1&&row[3]!=2){T R=radii[row[1]];if(az<R){T L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);if(lo<hi){T poly=0;if(cheb)poly=integral(0,0,row[4],row[5],lo,hi,z,R,n0,n1,t0,t1);else for(int k=row[4];k<row[5];++k)poly+=cc[k]/T(cn[k]+2)*sdiff(0,cn[k],lo,hi,z);ch[row[0]]=(ch[row[0]]+z*poly)-mr[t]*angle(z,lo,hi);}}}}
        T invpi=T(0.3183098861837907);for(int k=0;k<9;++k)out[9*tid+k]=invpi*ch[k];
    }
};
} // namespace boundary_native
