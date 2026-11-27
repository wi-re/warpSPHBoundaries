#pragma once
#include <cmath>
#include <cstdint>
#include <type_traits>
#ifdef __CUDACC__
#define B_FIXED_HD __host__ __device__
#else
#define B_FIXED_HD
#endif
namespace boundary_native {
template<class T> struct FixedArgs {
 const T *pos,*h,*verts,*cind; const int32_t *valid,*edges,*cstart,*citems,*cempty,*bstart,*bitems;
 int32_t *out; T *ind;
 T clo0,clo1,cell,bg,y0,dy; int64_t nx,ny,K,nb,ne;
 B_FIXED_HD static T cross(T ax,T ay,T bx,T by){
#ifdef __CUDA_ARCH__
  if constexpr(std::is_same_v<T,float>) return __fsub_rn(__fmul_rn(ax,by),__fmul_rn(ay,bx));
  else return __dsub_rn(__dmul_rn(ax,by),__dmul_rn(ay,bx));
#else
  volatile T a=ax*by,b=ay*bx;return a-b;
#endif
 }
 B_FIXED_HD static T floor_value(T x){if constexpr(std::is_same_v<T,float>)return floorf(x);else return floor(x);}
 B_FIXED_HD static T minimum(T x,T y){if constexpr(std::is_same_v<T,float>)return fminf(x,y);else return fmin(x,y);}
 B_FIXED_HD static T maximum(T x,T y){if constexpr(std::is_same_v<T,float>)return fmaxf(x,y);else return fmax(x,y);}
 B_FIXED_HD static T root(T x){if constexpr(std::is_same_v<T,float>)return sqrtf(x);else return sqrt(x);}
 B_FIXED_HD static T angle_value(T y,T x){if constexpr(std::is_same_v<T,float>)return atan2f(y,x);else return atan2(y,x);}
 B_FIXED_HD void operator()(int64_t r) const {
  if(!valid[r])return;
  T px=pos[2*r],py=pos[2*r+1],sup=h[r];
  int64_t cx=int64_t(floor_value((px-clo0)/cell)),cy=int64_t(floor_value((py-clo1)/cell));
  bool inside=cx>=0&&cx<nx&&cy>=0&&cy<ny;
  if(inside){int64_t cid=cx*ny+cy,n=0;
   for(int i=cstart[cid];i<cstart[cid+1];++i){int e=citems[i],v0=edges[2*e],v1=edges[2*e+1];
    T ax=verts[2*v0],ay=verts[2*v0+1],dx=verts[2*v1]-ax,dyy=verts[2*v1+1]-ay;
    T denom=dx*dx+dyy*dyy;
    // A collapsed FP32 edge projects to its endpoint, as in the FP64 formula.
    T ratio;
    if constexpr(std::is_same_v<T,float>) ratio=denom>T(0)?((px-ax)*dx+(py-ay)*dyy)/denom:T(0);
    else ratio=((px-ax)*dx+(py-ay)*dyy)/fmax(denom,1e-300);
    T t=minimum(maximum(ratio,T(0)),T(1));
    T ex=px-(ax+t*dx),ey=py-(ay+t*dyy);
    if(root(ex*ex+ey*ey)<sup)out[r*K+n++]=e;
   }
  }
  T value=bg;bool fast=false;
  if(inside&&cempty[cx*ny+cy]){value=cind[cx*ny+cy];fast=true;}
  if(inside&&!fast){int64_t iy=int64_t(floor_value((py-y0)/dy));
   if(iy>=0&&iy<=nb){if(iy>=nb)iy=nb-1;T w=T(0);bool boundary=false;
    for(int i=bstart[iy];i<bstart[iy+1];++i){int e=bitems[i],v0=edges[2*e],v1=edges[2*e+1];
     T ax=verts[2*v0],ay=verts[2*v0+1],bx=verts[2*v1],by=verts[2*v1+1];
     T arx=(ax-px)/sup,ary=(ay-py)/sup,brx=(bx-px)/sup,bry=(by-py)/sup;
     T c=cross(arx,ary,brx,bry);
     if(ay<=py&&py<by&&c>T(0))w+=T(1);if(by<=py&&py<ay&&c<T(0))w-=T(1);
     if(c==T(0)&&arx*brx+ary*bry<=T(0))boundary=true;
    }
    if(boundary){T angle=T(0);for(int e=0;e<ne;++e){int v0=edges[2*e],v1=edges[2*e+1];
      T ax=(verts[2*v0]-px)/sup,ay=(verts[2*v0+1]-py)/sup,bx=(verts[2*v1]-px)/sup,by=(verts[2*v1+1]-py)/sup;
      T c=cross(ax,ay,bx,by);if(c!=T(0))angle+=angle_value(c,ax*bx+ay*by);
     }w=angle/T(6.283185307179586);
    }value=w+bg;
   }
  }ind[r]=value;
 }
};
} // namespace boundary_native
