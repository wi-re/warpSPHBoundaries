#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "search.h"
namespace boundary_native {
static inline SearchArgs search_args(at::TensorList t,const at::Tensor& periods,at::Tensor& status){return {t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<double>(),t[5].const_data_ptr<double>(),periods.const_data_ptr<double>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<int64_t>(),nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,status.mutable_data_ptr<int32_t>(),t[0].size(0),t[2].size(0),0};}
__global__ void search_kernel(SearchArgs op,bool fill){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.rows){if(fill)op.fill(i);else op.count(i);}}
void search_cuda(at::TensorList t,const at::Tensor& periods,at::Tensor& status,at::TensorList out,bool fill){const c10::cuda::CUDAGuard guard(t[0].device());auto op=search_args(t,periods,status);
 if(fill){op.offsets=out[0].const_data_ptr<int64_t>();op.keys=out[1].mutable_data_ptr<int64_t>();op.query=out[2].mutable_data_ptr<int64_t>();op.owner=out[3].mutable_data_ptr<int64_t>();op.shifts=out[4].mutable_data_ptr<double>();op.capacity=out[1].numel();}else op.counts=out[0].mutable_data_ptr<int64_t>();
 search_kernel<<<(op.rows+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(op,fill);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
