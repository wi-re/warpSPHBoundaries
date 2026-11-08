#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define B_MATERIAL_VJP_HD __host__ __device__
#else
#define B_MATERIAL_VJP_HD
#endif
namespace boundary_material_vjp {
template<class T,bool Affine> struct Args {
 const T *values,*pairs,*relative,*u,*mass,*L,*fb,*rb,*pb,*gb,*bb;
 const int32_t *element,*start;
 T *ub,*mb,*Lb;int d,C,A;int o[4],ao[4];
 B_MATERIAL_VJP_HD T pair(int64_t row,int col)const{return pairs[row*C+col];}
 B_MATERIAL_VJP_HD T first(int64_t row,int i,int k,int j)const{return pair(row,ao[0]+(i*d+k)*d+j)-relative[row*3+j]*pair(row,i*d+k);}
 B_MATERIAL_VJP_HD T second(int64_t row,int i,int k,int j,int l)const{
  T v=pair(row,ao[1]+((i*d+k)*d+j)*d+l);v=v-relative[row*3+j]*pair(row,ao[0]+(i*d+k)*d+l);v=v-relative[row*3+l]*pair(row,ao[0]+(i*d+k)*d+j);return v+relative[row*3+j]*relative[row*3+l]*pair(row,i*d+k);
 }
 B_MATERIAL_VJP_HD void query(int64_t q)const{
  T du[3]={},dl[9]={},dm=0,m=mass[q],p=pb[q];
  if constexpr(!Affine){
   T energy=values[q*C+o[3]];
   for(int i=0;i<d;++i){T b=values[q*C+o[0]+i],f=0;for(int k=0;k<d;++k)f=f+values[q*C+i*d+k]*u[q*d+k];
    energy=energy+u[q*d+i]*(f-T(2)*b);dm=dm-fb[q*d+i]*(f-b);du[i]=du[i]+m*p*(f-T(2)*b);
    T fbar=m*(-fb[q*d+i]+p*u[q*d+i]);for(int k=0;k<d;++k)du[k]=du[k]+fbar*values[q*C+i*d+k];
   }dm=dm+p*energy;
  }
  for(int row=start[q];row<start[q+1];++row){
   if constexpr(Affine){T energy=pair(row,o[3]);
    for(int i=0;i<d;++i){T b=pair(row,o[0]+i),f=-b,correction=0;
     for(int k=0;k<d;++k){f=f+pair(row,i*d+k)*u[q*d+k];for(int j=0;j<d;++j)correction=correction+first(row,i,k,j)*L[(q*d+k)*d+j];}
     f=f+correction;energy=energy+u[q*d+i]*(f-b);dm=dm-fb[q*d+i]*f;du[i]=du[i]+m*p*(f-b);
     T fbar=m*(-fb[q*d+i]+p*u[q*d+i]);
     for(int k=0;k<d;++k){du[k]=du[k]+fbar*pair(row,i*d+k);for(int l=0;l<d;++l)dl[k*d+l]=dl[k*d+l]+(fbar-bb[q*d+i])*first(row,i,k,l);}
     for(int j=0;j<d;++j){T c=pair(row,ao[2]+i*d+j)-relative[row*3+j]*b,moment=-c;
      for(int k=0;k<d;++k){moment=moment+first(row,i,k,j)*u[q*d+k];for(int l=0;l<d;++l)moment=moment+second(row,i,k,j,l)*L[(q*d+k)*d+l];}
      energy=energy+L[(q*d+i)*d+j]*(moment-c);dm=dm-gb[(q*d+i)*d+j]*moment;dl[i*d+j]=dl[i*d+j]+m*p*(moment-c);
      T momentbar=m*(-gb[(q*d+i)*d+j]+p*L[(q*d+i)*d+j]);
      for(int k=0;k<d;++k){du[k]=du[k]+momentbar*first(row,i,k,j);for(int l=0;l<d;++l)dl[k*d+l]=dl[k*d+l]+momentbar*second(row,i,k,j,l);}
     }
    }dm=dm+p*energy;
   }
   int ei=element[row];
   for(int a=0;a<A;++a)for(int j=0;j<d;++j){T load=rb[(int64_t(ei)*A+a)*d+j],value=-pair(row,o[2]+a*d+j);
    for(int i=0;i<d;++i){T v=pair(row,o[1]+(a*d+j)*d+i);value=value+v*u[q*d+i];du[i]=du[i]+m*load*v;
     if constexpr(Affine)for(int l=0;l<d;++l){T z=pair(row,ao[3]+((a*d+j)*d+i)*d+l)-relative[row*3+l]*v;value=value+z*L[(q*d+i)*d+l];dl[i*d+l]=dl[i*d+l]+m*load*z;}
    }dm=dm+load*value;
   }
  }
  for(int i=0;i<d;++i){ub[q*d+i]=du[i];if constexpr(Affine)for(int j=0;j<d;++j)Lb[(q*d+i)*d+j]=dl[i*d+j];}mb[q]=dm;
 }
};
}
