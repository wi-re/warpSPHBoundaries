#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_FIXED_HD __host__ __device__
#else
#define B_FIXED_HD
#endif
namespace boundary_native {
struct FixedArgs {
 const double *pos,*h,*verts,*cind; const int32_t *valid,*edges,*cstart,*citems,*cempty,*bstart,*bitems;
 int32_t *out; double *ind;
 double clo0,clo1,cell,bg,y0,dy; int64_t nx,ny,K,nb,ne;
 B_FIXED_HD static double cross(double ax,double ay,double bx,double by){
#ifdef __CUDA_ARCH__
  return __dsub_rn(__dmul_rn(ax,by),__dmul_rn(ay,bx));
#else
  volatile double a=ax*by,b=ay*bx;return a-b;
#endif
 }
 B_FIXED_HD void operator()(int64_t r) const {
  if(!valid[r])return;
  double px=pos[2*r],py=pos[2*r+1],sup=h[r];
  int64_t cx=int64_t(floor((px-clo0)/cell)),cy=int64_t(floor((py-clo1)/cell));
  bool inside=cx>=0&&cx<nx&&cy>=0&&cy<ny;
  if(inside){int64_t cid=cx*ny+cy,n=0;
   for(int i=cstart[cid];i<cstart[cid+1];++i){int e=citems[i],v0=edges[2*e],v1=edges[2*e+1];
    double ax=verts[2*v0],ay=verts[2*v0+1],dx=verts[2*v1]-ax,dyy=verts[2*v1+1]-ay;
    double t=fmin(fmax(((px-ax)*dx+(py-ay)*dyy)/fmax(dx*dx+dyy*dyy,1e-300),0.),1.);
    double ex=px-(ax+t*dx),ey=py-(ay+t*dyy);
    if(sqrt(ex*ex+ey*ey)<sup)out[r*K+n++]=e;
   }
  }
  double value=bg;bool fast=false;
  if(inside&&cempty[cx*ny+cy]){value=cind[cx*ny+cy];fast=true;}
  if(inside&&!fast){int64_t iy=int64_t(floor((py-y0)/dy));
   if(iy>=0&&iy<=nb){if(iy>=nb)iy=nb-1;double w=0.;bool boundary=false;
    for(int i=bstart[iy];i<bstart[iy+1];++i){int e=bitems[i],v0=edges[2*e],v1=edges[2*e+1];
     double ax=verts[2*v0],ay=verts[2*v0+1],bx=verts[2*v1],by=verts[2*v1+1];
     double arx=(ax-px)/sup,ary=(ay-py)/sup,brx=(bx-px)/sup,bry=(by-py)/sup;
     double c=cross(arx,ary,brx,bry);
     if(ay<=py&&py<by&&c>0.)w+=1.;if(by<=py&&py<ay&&c<0.)w-=1.;
     if(c==0.&&arx*brx+ary*bry<=0.)boundary=true;
    }
    if(boundary){double angle=0.;for(int e=0;e<ne;++e){int v0=edges[2*e],v1=edges[2*e+1];
      double ax=(verts[2*v0]-px)/sup,ay=(verts[2*v0+1]-py)/sup,bx=(verts[2*v1]-px)/sup,by=(verts[2*v1+1]-py)/sup;
      double c=cross(ax,ay,bx,by);if(c!=0.)angle+=atan2(c,ax*bx+ay*by);
     }w=angle/6.283185307179586;
    }value=w+bg;
   }
  }ind[r]=value;
 }
};
} // namespace boundary_native
