#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define B_MATERIAL_HD __host__ __device__
#else
#define B_MATERIAL_HD
#endif
namespace boundary_material {
template<class T,bool Affine> struct Args {
 const T *values,*pairs,*relative,*velocity,*mass,*L;T *force,*reaction,*power,*gradient,*rhs;
 const int32_t *pq,*reverse,*rstart,*qstart;int d,C,A;int o[4],ao[4];
 B_MATERIAL_HD T pair(int64_t row,int col)const{return pairs[row*C+col];}
 B_MATERIAL_HD T first(int64_t row,int i,int k,int j)const{return pair(row,ao[0]+(i*d+k)*d+j)-relative[row*3+j]*pair(row,i*d+k);}
 B_MATERIAL_HD T second(int64_t row,int i,int k,int j,int l)const{
  T value=pair(row,ao[1]+((i*d+k)*d+j)*d+l);value=value-relative[row*3+j]*pair(row,ao[0]+(i*d+k)*d+l);value=value-relative[row*3+l]*pair(row,ao[0]+(i*d+k)*d+j);return value+relative[row*3+j]*relative[row*3+l]*pair(row,i*d+k);
 }
 B_MATERIAL_HD void fluid(int64_t qi)const{
  if constexpr(!Affine){T energy=values[qi*C+o[3]];for(int j=0;j<d;++j){T f=0;for(int k=0;k<d;++k)f=f+values[qi*C+j*d+k]*velocity[qi*d+k];energy=energy+velocity[qi*d+j]*(f-T(2)*values[qi*C+o[0]+j]);force[qi*d+j]=-mass[qi]*(f-values[qi*C+o[0]+j]);}power[qi]=mass[qi]*energy;}
  else{
   power[qi]=0;for(int i=0;i<d;++i){force[qi*d+i]=0;rhs[qi*d+i]=0;for(int j=0;j<d;++j)gradient[(qi*d+i)*d+j]=0;}
   for(int row=qstart[qi];row<qstart[qi+1];++row){T energy=pair(row,o[3]);
    for(int i=0;i<d;++i){T b=pair(row,o[0]+i),f=-b,correction=0;
     for(int k=0;k<d;++k){f=f+pair(row,i*d+k)*velocity[qi*d+k];for(int j=0;j<d;++j)correction=correction+first(row,i,k,j)*L[(qi*d+k)*d+j];}
     f=f+correction;force[qi*d+i]=force[qi*d+i]-mass[qi]*f;rhs[qi*d+i]=rhs[qi*d+i]+b-correction;energy=energy+velocity[qi*d+i]*(f-b);
     for(int j=0;j<d;++j){T c=pair(row,ao[2]+i*d+j)-relative[row*3+j]*b,moment=-c;
      for(int k=0;k<d;++k){moment=moment+first(row,i,k,j)*velocity[qi*d+k];for(int l=0;l<d;++l)moment=moment+second(row,i,k,j,l)*L[(qi*d+k)*d+l];}
      gradient[(qi*d+i)*d+j]=gradient[(qi*d+i)*d+j]-mass[qi]*moment;energy=energy+L[(qi*d+i)*d+j]*(moment-c);
     }
    }power[qi]=power[qi]+mass[qi]*energy;
   }
  }
 }
 B_MATERIAL_HD void react(int64_t index)const{
  int64_t ei=index/(A*d);int a=(index/d)%A,j=index%d;T total=0;
  for(int k=rstart[ei];k<rstart[ei+1];++k){int row=reverse[k],qi=pq[row];T value=-pair(row,o[2]+a*d+j);
   for(int i=0;i<d;++i){T c=pair(row,o[1]+(a*d+j)*d+i);value=value+c*velocity[qi*d+i];if constexpr(Affine){for(int l=0;l<d;++l){T moment=pair(row,ao[3]+((a*d+j)*d+i)*d+l)-relative[row*3+l]*c;value=value+moment*L[(qi*d+i)*d+l];}}}
   total=total+mass[qi]*value;
  }reaction[index]=total;
 }
};
}
