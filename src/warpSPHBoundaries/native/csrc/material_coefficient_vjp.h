#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define B_MATERIAL_COEFFICIENT_HD __host__ __device__
#else
#define B_MATERIAL_COEFFICIENT_HD
#endif
namespace boundary_material_coefficient {
template<class T,bool Affine> struct Args {
 const T *relative,*u,*mass,*L,*fb,*rb,*pb,*gb,*bb;
 const int32_t *query,*element;
 T *out;int d,C,A;int o[4],ao[4];
 B_MATERIAL_COEFFICIENT_HD void first(T *bar,int64_t row,int i,int k,int j,T value)const{
  bar[ao[0]+(i*d+k)*d+j]+=value;bar[i*d+k]-=relative[row*3+j]*value;
 }
 B_MATERIAL_COEFFICIENT_HD void second(T *bar,int64_t row,int i,int k,int j,int l,T value)const{
  bar[ao[1]+((i*d+k)*d+j)*d+l]+=value;
  bar[ao[0]+(i*d+k)*d+l]-=relative[row*3+j]*value;
  bar[ao[0]+(i*d+k)*d+j]-=relative[row*3+l]*value;
  bar[i*d+k]+=relative[row*3+j]*relative[row*3+l]*value;
 }
 B_MATERIAL_COEFFICIENT_HD void centered(T *bar,int64_t row,int i,int j,T value)const{
  bar[ao[2]+i*d+j]+=value;bar[o[0]+i]-=relative[row*3+j]*value;
 }
 B_MATERIAL_COEFFICIENT_HD void pair(int64_t row)const{
  int q=query[row],ei=element[row];T m=mass[q],p=pb[q],*bar=out+row*C;
  for(int c=0;c<C;++c)bar[c]=T(0);
  bar[o[3]]=m*p;
  for(int i=0;i<d;++i){
   T f=m*(-fb[q*d+i]+p*u[q*d+i]);
   bar[o[0]+i]+=-f-m*p*u[q*d+i];
   for(int k=0;k<d;++k){bar[i*d+k]+=f*u[q*d+k];
    if constexpr(Affine)for(int l=0;l<d;++l)first(bar,row,i,k,l,(f-bb[q*d+i])*L[(q*d+k)*d+l]);
   }
   if constexpr(Affine){
    bar[o[0]+i]+=bb[q*d+i];
    for(int j=0;j<d;++j){T moment=m*(-gb[(q*d+i)*d+j]+p*L[(q*d+i)*d+j]);
     centered(bar,row,i,j,-moment-m*p*L[(q*d+i)*d+j]);
     for(int k=0;k<d;++k){first(bar,row,i,k,j,moment*u[q*d+k]);for(int l=0;l<d;++l)second(bar,row,i,k,j,l,moment*L[(q*d+k)*d+l]);}
    }
   }
  }
  for(int a=0;a<A;++a)for(int j=0;j<d;++j){T value=m*rb[(int64_t(ei)*A+a)*d+j];bar[o[2]+a*d+j]-=value;
   for(int i=0;i<d;++i){int c=o[1]+(a*d+j)*d+i;bar[c]+=value*u[q*d+i];
    if constexpr(Affine)for(int l=0;l<d;++l){T z=value*L[(q*d+i)*d+l];bar[ao[3]+((a*d+j)*d+i)*d+l]+=z;bar[c]-=relative[row*3+l]*z;}
   }
  }
 }
};
}
