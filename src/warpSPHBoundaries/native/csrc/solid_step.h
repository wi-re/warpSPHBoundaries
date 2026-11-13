#pragma once
#include "edge.h"
namespace boundary_native {
template<class T> struct AssemblyArgs {const T* pair;const int64_t* offsets;const int32_t* status;T* out;int64_t n,k,channels;B_HD void operator()(int64_t i)const{int64_t c=i/n,q=i%n;T total=0;if(!*status)for(int64_t j=offsets[q];j<offsets[q+1];++j)total+=pair[c*k+j];out[i]=total;}};
template<class T> struct ContractArgs {const T *aggregate,*coeff,*gradient;const int32_t* status;T* out;int64_t n;int d;bool cov;B_HD void operator()(int64_t i)const{T value[3]={};if(!*status){for(int a=0;a<d;++a)value[a]=coeff[i]*aggregate[(1+a)*n+i];if(cov){int index=1+d;for(int a=0;a<d;++a)for(int b=a;b<d;++b){T c=aggregate[index++*n+i];value[a]+=c*gradient[i*d+b];if(a!=b)value[b]+=c*gradient[i*d+a];}}}for(int a=0;a<d;++a)out[i*d+a]=value[a];}};
template<class T,class S=T> struct DensityVJPArgs {
 const T *aggregate,*cotangent;const S* supports;const int32_t* status;T *positions,*support_bar;int64_t n;int d;
 B_HD void operator()(int64_t i)const{T dh=0;for(int a=0;a<d;++a)positions[i*d+a]=0;if(!*status){T trace=0;int index=1+d;for(int a=0;a<d;++a)for(int b=a;b<d;++b){T v=aggregate[index++*n+i];if(a==b)trace+=v;}for(int a=0;a<d;++a)positions[i*d+a]=cotangent[i]*aggregate[(1+a)*n+i];dh=cotangent[i]*(trace-T(d)*aggregate[i])/T(supports[i]);}support_bar[i]=dh;}
};
template<class T> struct ContractVJPArgs {
 const T *aggregate,*coefficients,*gradient,*cotangent;const int32_t* status;T *coefficient_bar,*gradient_bar,*moment_bar;int64_t n,channels;int d;bool covariance;
 B_HD void operator()(int64_t i)const{T dc=0;for(int a=0;a<d;++a)gradient_bar[i*d+a]=0;for(int64_t c=0;c<channels;++c)moment_bar[c*n+i]=0;if(!*status){for(int a=0;a<d;++a){T force_bar=cotangent[i*d+a];dc+=force_bar*aggregate[(1+a)*n+i];moment_bar[(1+a)*n+i]=force_bar*coefficients[i];}if(covariance){int index=1+d;for(int a=0;a<d;++a)for(int b=a;b<d;++b){T value=aggregate[index*n+i];gradient_bar[i*d+b]+=value*cotangent[i*d+a];T moment=cotangent[i*d+a]*gradient[i*d+b];if(a!=b){gradient_bar[i*d+a]+=value*cotangent[i*d+b];moment+=cotangent[i*d+b]*gradient[i*d+a];}moment_bar[index++*n+i]=moment;}}}coefficient_bar[i]=dc;}
};
}
