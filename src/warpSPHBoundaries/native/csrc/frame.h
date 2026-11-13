#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define FRAME_HD __host__ __device__
#else
#define FRAME_HD
#endif
namespace boundary_native::frame {
template<class T> struct Inputs {const T* p[7]{};int64_t stride[7]{};int64_t particles=0,bodies=0;};
template<class T> struct Outputs {T* p[7]{};};
template<class T> struct Bars {const T* p[4]{};};
template<class T> FRAME_HD T get(const Inputs<T>& a,int k,int64_t b,int64_t n,int j=0){return a.p[k]?a.p[k][(k==0?n:b)*a.stride[k]+j]:T(0);}
template<class T> FRAME_HD T bar(const Bars<T>& a,int k,int64_t b,int64_t n,int j,int64_t N){return a.p[k]?a.p[k][(b*N+n)*2+j]:T(0);}
// Existing nonperiodic planar rigid-body equations. cs is supplied by the pose
// owner, preserving live angles/captured rotations and its trigonometric policy.
template<class T> FRAME_HD void forward(const Inputs<T>& a,int64_t b,int64_t n,T (&out)[4][2]){
 const T rx=get(a,0,b,n,0)-get(a,1,b,n,0),ry=get(a,0,b,n,1)-get(a,1,b,n,1);
 const T c=get(a,2,b,n,0),s=get(a,2,b,n,1),w=get(a,4,b,n),alpha=get(a,6,b,n);
 out[0][0]=rx;out[0][1]=ry;
 out[1][0]=rx*c+ry*s;out[1][1]=ry*c-rx*s;
 out[2][0]=get(a,3,b,n,0)+w*(-ry);out[2][1]=get(a,3,b,n,1)+w*rx;
 out[3][0]=get(a,5,b,n,0)+alpha*(-ry)-(w*w)*rx;
 out[3][1]=get(a,5,b,n,1)+alpha*rx-(w*w)*ry;
}
template<class T> FRAME_HD void tangent(const Inputs<T>& a,const Inputs<T>& d,int64_t b,int64_t n,T (&out)[4][2]){
 const T rx=get(a,0,b,n,0)-get(a,1,b,n,0),ry=get(a,0,b,n,1)-get(a,1,b,n,1);
 const T dx=get(d,0,b,n,0)-get(d,1,b,n,0),dy=get(d,0,b,n,1)-get(d,1,b,n,1);
 const T c=get(a,2,b,n,0),s=get(a,2,b,n,1),dc=get(d,2,b,n,0),ds=get(d,2,b,n,1);
 const T w=get(a,4,b,n),dw=get(d,4,b,n),al=get(a,6,b,n),dal=get(d,6,b,n);
 out[0][0]=dx;out[0][1]=dy;
 out[1][0]=(dx*c+rx*dc)+(dy*s+ry*ds);out[1][1]=(dy*c+ry*dc)-(dx*s+rx*ds);
 out[2][0]=get(d,3,b,n,0)+(dw*(-ry)+w*(-dy));out[2][1]=get(d,3,b,n,1)+(dw*rx+w*dx);
 out[3][0]=get(d,5,b,n,0)+(dal*(-ry)+al*(-dy))-((dw*w+w*dw)*rx+(w*w)*dx);
 out[3][1]=get(d,5,b,n,1)+(dal*rx+al*dx)-((dw*w+w*dw)*ry+(w*w)*dy);
}
template<class T> FRAME_HD void reverse(const Inputs<T>& a,const Bars<T>& w,int64_t b,int64_t n,T (&point)[2],T (&body)[10]){
 const T rx=get(a,0,b,n,0)-get(a,1,b,n,0),ry=get(a,0,b,n,1)-get(a,1,b,n,1);
 const T c=get(a,2,b,n,0),s=get(a,2,b,n,1),om=get(a,4,b,n),al=get(a,6,b,n);
 const T lx=bar(w,1,b,n,0,a.particles),ly=bar(w,1,b,n,1,a.particles);
 const T vx=bar(w,2,b,n,0,a.particles),vy=bar(w,2,b,n,1,a.particles);
 const T ax=bar(w,3,b,n,0,a.particles),ay=bar(w,3,b,n,1,a.particles);
 point[0]=bar(w,0,b,n,0,a.particles)+(c*lx-s*ly)+om*vy+al*ay-(om*om)*ax;
 point[1]=bar(w,0,b,n,1,a.particles)+(s*lx+c*ly)-om*vx-al*ax-(om*om)*ay;
 body[0]=-point[0];body[1]=-point[1];body[2]=rx*lx+ry*ly;body[3]=ry*lx-rx*ly;
 body[4]=vx;body[5]=vy;body[6]=(-ry*vx+rx*vy)-T(2)*om*(rx*ax+ry*ay);
 body[7]=ax;body[8]=ay;body[9]=-ry*ax+rx*ay;
}
template<class T> FRAME_HD void store_body(Outputs<T> out,int64_t b,const T (&sum)[10]){
 if(out.p[1]){out.p[1][2*b]=sum[0];out.p[1][2*b+1]=sum[1];}
 if(out.p[2]){out.p[2][2*b]=sum[2];out.p[2][2*b+1]=sum[3];}
 if(out.p[3]){out.p[3][2*b]=sum[4];out.p[3][2*b+1]=sum[5];}
 if(out.p[4])out.p[4][b]=sum[6];
 if(out.p[5]){out.p[5][2*b]=sum[7];out.p[5][2*b+1]=sum[8];}
 if(out.p[6])out.p[6][b]=sum[9];
}
}
