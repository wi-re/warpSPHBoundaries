#pragma once
#include "solid_support.h"
#include "search.h"
#include <limits>
namespace boundary_polygon {
using namespace boundary_solid;
template<class T> B_SOLID_HD inline T cross(T ax,T ay,T bx,T by){
 // Match CPU/CUDA evaluation order without a wider or compensated predicate.
 volatile T a=ax*by,b=ay*bx;return a-b;
}
template<class T> B_SOLID_HD inline T outward(T x,bool up){return std::nextafter(x,up?std::numeric_limits<T>::infinity():-std::numeric_limits<T>::infinity());}
template<class T> struct Args {
 const T *x,*h,*endpoints,*fractions,*limits,*cached,*supplied,*bounds;
 const int64_t *meta,*leaves;const int32_t *occupied,*starts,*items;
 int64_t *counts,*offsets,*query,*edges;T* indicator;int32_t *contained,*status;
 const T *data,*low;T *pairs,*aggregate;int64_t n,k,nodes,channels;int cells;T background;
 B_SOLID_HD int64_t traverse(int64_t qi,bool write)const{
  T p[3]={x[3*qi],x[3*qi+1],x[3*qi+2]},radius=h[qi];
  if(!std::isfinite(radius)||radius<=T(0)||!std::isfinite(p[0])||!std::isfinite(p[1])){boundary_native::search_error(status,4);return 0;}
  if(!nodes)return 0;T lo[3],hi[3];for(int a=0;a<3;++a){lo[a]=outward(p[a]-limits[a]-radius,false);hi[a]=outward(p[a]-limits[a]+radius,true);}
  int64_t stack[64],found=0;int top=1;stack[0]=0;
  while(top){int64_t node=stack[--top];bool hit=true;for(int a=0;a<3;++a)if(bounds[6*node+a]>hi[a]||bounds[6*node+3+a]<lo[a])hit=false;if(!hit)continue;
   const int64_t* m=meta+4*node;if(m[0]>=0){stack[top++]=m[1];stack[top++]=m[0];continue;}
   for(int64_t j=0;j<m[3];++j){int64_t e=leaves[m[2]+j];const T *a=endpoints+6*e,*b=a+3;
    bool leaf_hit=true;for(int axis=0;axis<3;++axis){T lower=outward(std::fmin(a[axis],b[axis])-limits[axis],false),upper=outward(std::fmax(a[axis],b[axis])-limits[axis],true);if(lower>hi[axis]||upper<lo[axis])leaf_hit=false;}if(!leaf_hit)continue;
    T dx=b[0]-a[0],dy=b[1]-a[1],scale=std::fmax(std::fabs(dx),std::fabs(dy)),ux=dx/scale,uy=dy/scale,length=scale*std::sqrt(ux*ux+uy*uy),tx=dx/length,ty=dy/length;
    T px=(p[0]-a[0])/radius,py=(p[1]-a[1])/radius,t=std::fmin(length/radius,std::fmax(T(0),px*tx+py*ty)),ex=px-t*tx,ey=py-t*ty;
    T margin=T(64)*std::numeric_limits<T>::epsilon()*(T(1)+std::fabs(px)+std::fabs(py)+std::fabs(t)),limit=T(1)+margin;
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
  T value=0;contained[i]=0;if(!*status){T distance=0;for(int a=0;a<2;++a){T extent=std::fmax(std::fabs(x[3*i+a]-limits[3+a]),std::fabs(x[3*i+a]-limits[6+a]))/h[i];distance+=extent*extent;}if(distance<T(1)-T(64)*std::numeric_limits<T>::epsilon())contained[i]=1;
   if(use_supplied){value=supplied[i];if(!std::isfinite(value)||value<T(0)||value>T(1)){boundary_native::search_error(status,4);value=0;}}
   else{value=background;T px=x[3*i],py=x[3*i+1];if(px>=limits[3]&&px<=limits[6]&&py>=limits[4]&&py<=limits[7]){
    int cx=int(std::floor((px-limits[3])/(limits[6]-limits[3])*T(cells))),cy=int(std::floor((py-limits[4])/(limits[7]-limits[4])*T(cells)));cx=cx<0?0:cx>=cells?cells-1:cx;cy=cy<0?0:cy>=cells?cells-1:cy;
    int cell=cx*cells+cy;if(!occupied[cell])value=cached[cell];else{int winding=0;T boundary=-1;for(int j=starts[cy];j<starts[cy+1];++j){int e=items[j];const T *a=endpoints+6*e,*b=a+3;T ax=(a[0]-px)/h[i],ay=(a[1]-py)/h[i],bx=(b[0]-px)/h[i],by=(b[1]-py)/h[i],c=cross(ax,ay,bx,by);
      if(a[1]<=py&&py<b[1]&&c>T(0))++winding;if(b[1]<=py&&py<a[1]&&c<T(0))--winding;
      if(c==T(0)&&ax*bx+ay*by<=T(0)){boundary=T(.5);if(ax==T(0)&&ay==T(0))boundary=fractions[2*e];else if(bx==T(0)&&by==T(0))boundary=fractions[2*e+1];}
     }value=background+T(winding);if(boundary>=T(0))value=boundary;}
   }}
  }indicator[i]=value;
 }
 B_SOLID_HD void assemble(int64_t i)const{int64_t channel=i/n,qi=i%n;T total=0;if(!*status){T correction=contained[qi]?background:indicator[qi];if(channel==0||((channels>3)&&(channel==3||channel==5)))total=correction;for(auto j=offsets[qi];j<offsets[qi+1];++j)total+=pairs[channel*k+j];}aggregate[i]=total;}
};
}
