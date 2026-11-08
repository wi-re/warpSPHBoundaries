#pragma once
#include "edge.h"
namespace boundary_native {
template<class T> struct AssemblyArgs {const T* pair;const int64_t* offsets;const int32_t* status;T* out;int64_t n,k,channels;B_HD void operator()(int64_t i)const{int64_t c=i/n,q=i%n;T total=0;if(!*status)for(int64_t j=offsets[q];j<offsets[q+1];++j)total+=pair[c*k+j];out[i]=total;}};
template<class T> struct ContractArgs {const T *aggregate,*coeff,*gradient;const int32_t* status;T* out;int64_t n;int d;bool cov;B_HD void operator()(int64_t i)const{T value[3]={};if(!*status){for(int a=0;a<d;++a)value[a]=coeff[i]*aggregate[(1+a)*n+i];if(cov){int index=1+d;for(int a=0;a<d;++a)for(int b=a;b<d;++b){T c=aggregate[index++*n+i];value[a]+=c*gradient[i*d+b];if(a!=b)value[b]+=c*gradient[i*d+a];}}}for(int a=0;a<d;++a)out[i*d+a]=value[a];}};
}
