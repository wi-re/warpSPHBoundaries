#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define B_CSR_HD __host__ __device__
#else
#define B_CSR_HD
#endif
template<class T> struct CsrReduce {
 const int32_t* offsets;const T* pairs;T* values;int64_t columns;
 B_CSR_HD void operator()(int64_t index)const {
  int64_t row=index/columns,col=index%columns;T total=T(0),residual=T(0);
  for(int32_t j=offsets[row];j<offsets[row+1];++j){T term=pairs[int64_t(j)*columns+col]-residual,next=total+term;residual=(next-total)-term;total=next;}
  values[index]=total;
 }
};
