#pragma once
#include "edge.h"
namespace boundary_native {
template<class T> struct WallArgs {
 const int32_t *start,*perm,*cand,*qs,*spec;const T *c,*h,*ind,*R,*qc,*a1;T* pool;int64_t rows,groups,nout,body,N;const T* second=nullptr;const T* plane=nullptr;
 B_HD T channel(int64_t row,int64_t lo,int64_t hi,int g,int ch,T id)const{
  if(qs[row*groups+g])return qc[row*groups*12+g*12+ch];
  T out=0;for(auto i=lo;i<hi;++i)out+=c[int64_t(perm[i])*groups*9+g*9+ch];
  if(ch==0||ch==5||ch==8)out+=id;return out;
 }
 B_HD void second_row(int64_t row)const{
  for(int64_t k=0;k<nout;++k){const int32_t* s=spec+5*k;if(s[1]!=6)continue;int g=s[0];T xx=0,xy=0,yy=0;
   for(int64_t i=start[row];i<start[row+1];++i){const T* v=second+int64_t(perm[i])*groups*3+g*3;xx+=v[0];xy+=v[1];yy+=v[2];}
   xx+=ind[row]*plane[g*3];xy+=ind[row]*plane[g*3+1];yy+=ind[row]*plane[g*3+2];
   if(qs[row*groups+g]){const T* v=qc+row*groups*12+g*12;xx=v[9];xy=v[10];yy=v[11];}
   T hh=h[row]*h[row];xx*=hh;xy*=hh;yy*=hh;T r0=R[0],r1=R[1],r2=R[2],r3=R[3];int64_t base=int64_t(s[2])+(body*N+cand[row])*4;
   pool[base]+=r0*r0*xx+T(2)*r0*r1*xy+r1*r1*yy;T off=r0*r2*xx+(r0*r3+r1*r2)*xy+r1*r3*yy;pool[base+1]+=off;pool[base+2]+=off;pool[base+3]+=r2*r2*xx+T(2)*r2*r3*xy+r3*r3*yy;
  }
 }

 B_HD void operator()(int64_t row)const{
  int64_t q=cand[row],lo=start[row],hi=start[row+1];T H=h[row],r00=R[0],r01=R[1],r10=R[2],r11=R[3];
  for(int64_t k=0;k<nout;++k){const int32_t* s=spec+5*k;int g=s[0],kind=s[1];int64_t base=int64_t(s[2])+(body*N+q)*s[3];T id=s[4]?ind[row]:T(0);
   if(kind==0)pool[base]+=channel(row,lo,hi,g,0,id);
   else if(kind==4){T sum=0;for(auto i=lo;i<hi;++i){const T* v=c+int64_t(perm[i])*groups*9+g*9;sum+=T(2)*v[0]-v[5]-v[8];}if(qs[row*groups+g]){const T* v=qc+row*groups*12+g*12;sum=T(2)*v[0]-v[5]-v[8];}pool[base]+=sum;}
   else if(kind==1||kind==5){int ch=kind==5?1:3;T scale=kind==5?H:T(1)/H;
    T vx=scale*channel(row,lo,hi,g,ch,T(0)),vy=scale*channel(row,lo,hi,g,ch+1,T(0));pool[base]+=r00*vx+r01*vy;pool[base+1]+=r10*vx+r11*vy;
   }else if(kind==2||kind==3){T a=channel(row,lo,hi,g,5,id),b=channel(row,lo,hi,g,6,id),c0=channel(row,lo,hi,g,7,id),d=channel(row,lo,hi,g,8,id);
    if(kind==2){pool[base]+=r00*(a*r00+b*r01)+r01*(c0*r00+d*r01);pool[base+1]+=r00*(a*r10+b*r11)+r01*(c0*r10+d*r11);pool[base+2]+=r10*(a*r00+b*r01)+r11*(c0*r00+d*r01);pool[base+3]+=r10*(a*r10+b*r11)+r11*(c0*r10+d*r11);}
    else{T w0=a1[body*N*2+2*q],w1=a1[body*N*2+2*q+1],l0=r00*w0+r10*w1,l1=r01*w0+r11*w1,v0=l0*a+l1*c0,v1=l0*b+l1*d;pool[base]+=r00*v0+r01*v1;pool[base+1]+=r10*v0+r11*v1;}
   }
  }
 }
};
} // namespace boundary_native
