#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "reduce.h"
template<class T> __global__ void csr_reduce_kernel(CsrReduce<T> op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op(i);}
void csr_reduce_cuda(const at::Tensor& offsets,const at::Tensor& pairs,at::Tensor& values){const c10::cuda::CUDAGuard guard(values.device());auto count=values.numel();AT_DISPATCH_FLOATING_TYPES(values.scalar_type(),"csr_reduce_cuda",[&]{CsrReduce<scalar_t> op{offsets.const_data_ptr<int32_t>(),pairs.const_data_ptr<scalar_t>(),values.data_ptr<scalar_t>(),values.size(1)};csr_reduce_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(values.get_device())>>>(op,count);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
