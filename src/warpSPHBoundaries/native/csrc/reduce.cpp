#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "reduce.h"
#ifdef WITH_CUDA
void csr_reduce_cuda(const at::Tensor&,const at::Tensor&,at::Tensor&);
#endif
static void csr_reduce(const at::Tensor& offsets,const at::Tensor& pairs,at::Tensor values){
 TORCH_CHECK(pairs.dim()==2&&values.dim()==2&&offsets.dim()==1&&offsets.numel()==values.size(0)+1&&pairs.size(1)==values.size(1),"Invalid CSR reduction shapes");
 TORCH_CHECK((pairs.scalar_type()==at::kFloat||pairs.scalar_type()==at::kDouble)&&values.scalar_type()==pairs.scalar_type()&&offsets.scalar_type()==at::kInt,"Invalid CSR reduction dtype");
 TORCH_CHECK(pairs.device()==values.device()&&offsets.device()==values.device()&&pairs.is_contiguous()&&offsets.is_contiguous()&&values.is_contiguous(),"Invalid CSR reduction device/strides");
 if(!values.numel())return;
 if(values.is_cuda()){
#ifdef WITH_CUDA
 csr_reduce_cuda(offsets,pairs,values);
#else
 TORCH_CHECK(false,"Native CSR reduction built for CPU only");
#endif
 }else{TORCH_CHECK(values.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(values.scalar_type(),"csr_reduce_cpu",[&]{CsrReduce<scalar_t> op{offsets.const_data_ptr<int32_t>(),pairs.const_data_ptr<scalar_t>(),values.data_ptr<scalar_t>(),values.size(1)};at::parallel_for(0,values.numel(),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("csr_reduce(Tensor offsets, Tensor pairs, Tensor values) -> ()",csr_reduce);}
