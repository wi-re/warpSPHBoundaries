#pragma once
#include "edge.h"
namespace boundary_native {
B_HD inline void search_error(int32_t* p,int code){
#ifdef __CUDA_ARCH__
 atomicMax(p,code);
#else
 int old=__atomic_load_n(p,__ATOMIC_RELAXED);while(old<code&&!__atomic_compare_exchange_n(p,&old,code,true,__ATOMIC_RELAXED,__ATOMIC_RELAXED)){}
#endif
}
struct SearchArgs {
 const double *x,*h,*bounds,*elements,*periods;const int64_t *meta,*leaves,*offsets;int64_t *counts,*keys,*query,*owner;double* shifts;int32_t* status;int64_t rows,nodes,capacity;const float* proxies=nullptr;int64_t element_count=0;
 B_HD bool intersects(const double* b,const double* world,double radius)const{double squared=0.;for(int a=0;a<3;++a){double d=maximum(0.,maximum(b[a]-world[a],world[a]-b[3+a]))/radius;squared+=d*d;}return squared<=1.+1.4210854715202004e-14;}
 B_HD int64_t traverse(int64_t qi,bool write)const{
  const double* q=x+3*qi;double radius=h[qi];
  if(!std::isfinite(radius)||radius<=0||!std::isfinite(q[0])||!std::isfinite(q[1])||!std::isfinite(q[2])){search_error(status,4);return 0;}
  if(!nodes)return 0;
  int64_t first[3],count[3],size=1;
  for(int a=0;a<3;++a){double lo=0,hi=0;
   if(periods[a]>0){double lower=(q[a]-radius-bounds[3+a])/periods[a],upper=(q[a]+radius-bounds[a])/periods[a];double margin=1.4210854715202004e-14*maximum(1.,maximum(::fabs(lower),::fabs(upper)));lo=::ceil(lower-margin);hi=::floor(upper+margin);}
   if(!std::isfinite(lo)||!std::isfinite(hi)||maximum(::fabs(lo),::fabs(hi))>4503599627370495.){search_error(status,1);return 0;}
   if(hi-lo>4095.){search_error(status,2);return 0;}
   first[a]=int64_t(lo);count[a]=hi<lo?0:int64_t(hi-lo)+1;size*=count[a];if(size>4096){search_error(status,2);return 0;}
  }
  int64_t found=0,serial=0;
  for(int64_t ix=0;ix<count[0];++ix)for(int64_t iy=0;iy<count[1];++iy)for(int64_t iz=0;iz<count[2];++iz,++serial){
   double shift[3]={double(first[0]+ix)*periods[0],double(first[1]+iy)*periods[1],double(first[2]+iz)*periods[2]},world[3]={q[0]-shift[0],q[1]-shift[1],q[2]-shift[2]};
   int64_t stack[64];int top=1;stack[0]=0;
   while(top){int64_t node=stack[--top];if(!intersects(bounds+node*6,world,radius))continue;const int64_t* m=meta+node*4;
    if(m[0]<0){for(int64_t j=0;j<m[3];++j){int64_t e=leaves[m[2]+j];if(!intersects(elements+e*6,world,radius))continue;
      if(write){int64_t pos=offsets[qi]+found;keys[pos]=e*4096+serial;for(int a=0;a<3;++a)shifts[3*pos+a]=shift[a];}
      ++found;
    }}else{stack[top++]=m[1];stack[top++]=m[0];}
   }
  }
  return found;
 }
 B_HD void count(int64_t i)const{counts[i]=traverse(i,false);}
 B_HD void exchange(int64_t a,int64_t b)const{int64_t k=keys[a];keys[a]=keys[b];keys[b]=k;for(int j=0;j<3;++j){double v=shifts[3*a+j];shifts[3*a+j]=shifts[3*b+j];shifts[3*b+j]=v;}}
 B_HD void sift(int64_t first,int64_t root,int64_t count)const{while(root<count/2){int64_t child=2*root+1;if(child+1<count&&keys[first+child]<keys[first+child+1])++child;if(keys[first+root]>=keys[first+child])break;exchange(first+root,first+child);root=child;}}
 B_HD void fill(int64_t i)const{
  if(*status)return;
  if(offsets[rows]>capacity){if(i==0)search_error(status,3);return;}
  traverse(i,true);int64_t first=offsets[i],count=offsets[i+1]-first;
  for(int64_t parent=count/2;parent>0;--parent)sift(first,parent-1,count);
  for(int64_t end=count-1;end>0;--end){exchange(first,first+end);sift(first,0,end);}
  for(int64_t j=first;j<first+count;++j){query[j]=i;owner[j]=keys[j]/4096;}
 }
};
} // namespace boundary_native
