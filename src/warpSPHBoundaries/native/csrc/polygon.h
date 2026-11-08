#pragma once
#include "solid_support.h"
#include "search.h"
namespace boundary_polygon {
using namespace boundary_solid;
B_SOLID_HD inline double cross(double ax,double ay,double bx,double by){
#ifdef __CUDA_ARCH__
 return __dsub_rn(__dmul_rn(ax,by),__dmul_rn(ay,bx));
#else
 volatile double a=ax*by,b=ay*bx;return a-b;
#endif
}
B_SOLID_HD inline float outward(double x,bool up){float v=float(fmin(1e38,fmax(-1e38,x)));union{float f;uint32_t u;}a;a.f=v;if(v==0)a.u=up?1u:0x80000001u;else if((v>0)==up)++a.u;else --a.u;return a.f;}
template<class T> struct Args {
 const double *x,*h,*endpoints,*fractions,*limits,*cached,*supplied;const float* bounds;
 const int64_t *meta,*leaves;const int32_t *occupied,*starts,*items;
 int64_t *counts,*offsets,*query,*edges;double* indicator;int32_t *contained,*status;
 const T *data,*low;T *pairs,*aggregate;int64_t n,k,nodes,channels;int cells;double background;
 B_SOLID_HD int64_t traverse(int64_t qi,bool write)const{
  double p[3]={x[3*qi],x[3*qi+1],x[3*qi+2]},radius=h[qi];
  if(!std::isfinite(radius)||radius<=0||!std::isfinite(p[0])||!std::isfinite(p[1])){boundary_native::search_error(status,4);return 0;}
  if(!nodes)return 0;float lo[3],hi[3];for(int a=0;a<3;++a){lo[a]=outward(p[a]-limits[a]-radius,false);hi[a]=outward(p[a]-limits[a]+radius,true);}
  int64_t stack[64],found=0;int top=1;stack[0]=0;
  while(top){int64_t node=stack[--top];bool hit=true;for(int a=0;a<3;++a)if(bounds[6*node+a]>hi[a]||bounds[6*node+3+a]<lo[a])hit=false;if(!hit)continue;
   const int64_t* m=meta+4*node;if(m[0]>=0){stack[top++]=m[1];stack[top++]=m[0];continue;}
   for(int64_t j=0;j<m[3];++j){int64_t e=leaves[m[2]+j];const double *a=endpoints+6*e,*b=a+3;
    // Match the reference's individual outward-rounded FP32 leaf boxes as
    // well as its conservative segment predicate, including uncertain tangency.
    bool leaf_hit=true;for(int axis=0;axis<3;++axis){float lower=nextafterf(float(fmin(a[axis],b[axis])-limits[axis]),-INFINITY),upper=nextafterf(float(fmax(a[axis],b[axis])-limits[axis]),INFINITY);if(lower>hi[axis]||upper<lo[axis])leaf_hit=false;}if(!leaf_hit)continue;
    double dx=b[0]-a[0],dy=b[1]-a[1],length=sqrt(dx*dx+dy*dy),tx=dx/length,ty=dy/length;
    double px=(p[0]-a[0])/radius,py=(p[1]-a[1])/radius,t=fmin(length/radius,fmax(0.,px*tx+py*ty)),ex=px-t*tx,ey=py-t*ty;
    double margin=1.4210854715202004e-14*(1.+fabs(px)+fabs(py)+fabs(t)),limit=1.+margin;
    if(ex*ex+ey*ey>limit*limit)continue;
    if(write){edges[offsets[qi]+found]=e;query[offsets[qi]+found]=qi;}++found;
   }
  }return found;
 }
 B_SOLID_HD void count(int64_t i)const{counts[i]=traverse(i,false);}
 B_SOLID_HD void swap(int64_t a,int64_t b)const{int64_t v=edges[a];edges[a]=edges[b];edges[b]=v;}
 B_SOLID_HD void sift(int64_t first,int64_t root,int64_t size)const{while(root<size/2){int64_t child=2*root+1;if(child+1<size&&edges[first+child]<edges[first+child+1])++child;if(edges[first+root]>=edges[first+child])break;swap(first+root,first+child);root=child;}}
 B_SOLID_HD void fill(int64_t i)const{if(*status)return;if(offsets[n]>k){if(i==0)boundary_native::search_error(status,3);return;}traverse(i,true);int64_t first=offsets[i],size=offsets[i+1]-first;for(int64_t parent=size/2;parent>0;--parent)sift(first,parent-1,size);for(int64_t end=size-1;end>0;--end){swap(first,first+end);sift(first,0,end);}}
 B_SOLID_HD void classify(int64_t i,bool use_supplied)const{
  double value=0.;contained[i]=0;if(!*status){double distance=0.;for(int a=0;a<2;++a){double extent=fmax(fabs(x[3*i+a]-limits[3+a]),fabs(x[3*i+a]-limits[6+a]))/h[i];distance+=extent*extent;}if(distance<1.-1.4210854715202004e-14)contained[i]=1;
   if(use_supplied){value=supplied[i];if(!std::isfinite(value)||value<0.||value>1.){boundary_native::search_error(status,4);value=0.;}}
   else{value=background;double px=x[3*i],py=x[3*i+1];if(px>=limits[3]&&px<=limits[6]&&py>=limits[4]&&py<=limits[7]){
    int cx=int(floor((px-limits[3])/(limits[6]-limits[3])*double(cells))),cy=int(floor((py-limits[4])/(limits[7]-limits[4])*double(cells)));cx=cx<0?0:cx>=cells?cells-1:cx;cy=cy<0?0:cy>=cells?cells-1:cy;
    int cell=cx*cells+cy;if(!occupied[cell])value=cached[cell];else{int winding=0;double boundary=-1.;for(int j=starts[cy];j<starts[cy+1];++j){int e=items[j];const double *a=endpoints+6*e,*b=a+3;double ax=(a[0]-px)/h[i],ay=(a[1]-py)/h[i],bx=(b[0]-px)/h[i],by=(b[1]-py)/h[i],c=cross(ax,ay,bx,by);
      if(a[1]<=py&&py<b[1]&&c>0.)++winding;if(b[1]<=py&&py<a[1]&&c<0.)--winding;
      if(c==0.&&ax*bx+ay*by<=0.){boundary=.5;if(ax==0.&&ay==0.)boundary=fractions[2*e];else if(bx==0.&&by==0.)boundary=fractions[2*e+1];}
     }value=background+double(winding);if(boundary>=0.)value=boundary;}
   }}
  }indicator[i]=value;
 }
 B_SOLID_HD void assemble(int64_t i)const{int64_t channel=i/n,qi=i%n;double total=0.;if(!*status){double correction=contained[qi]?background:indicator[qi];if(channel==0||((channels>3)&&(channel==3||channel==5)))total=correction;for(auto j=offsets[qi];j<offsets[qi+1];++j)total+=double(pairs[channel*k+j]);}aggregate[i]=T(total);}
};
}
