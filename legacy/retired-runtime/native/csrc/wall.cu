#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "wall.h"
namespace boundary_native {
template<class T> WallArgs<T> wall_args(at::TensorList t,int64_t body,int64_t N,at::Tensor& pool){return {t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[8].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[2].const_data_ptr<T>(),t[4].const_data_ptr<T>(),t[5].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[7].const_data_ptr<T>(),t[10].const_data_ptr<T>(),pool.mutable_data_ptr<T>(),t[3].numel(),t[8].size(1),t[9].size(0),body,N};}
template<class T> __global__ void wall_kernel(WallArgs<T> op,bool second){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.rows){if(second)op.second_row(i);else op(i);}}
void wall_cuda(at::TensorList t,int64_t body,int64_t N,at::Tensor& pool,bool second){const c10::cuda::CUDAGuard guard(pool.device());AT_DISPATCH_FLOATING_TYPES(pool.scalar_type(),"boundary_wall_cuda",[&]{auto op=wall_args<scalar_t>(t,body,N,pool);if(second){op.second=t[11].const_data_ptr<scalar_t>();op.plane=t[12].const_data_ptr<scalar_t>();}wall_kernel<<<(op.rows+127)/128,128,0,at::cuda::getCurrentCUDAStream(pool.get_device())>>>(op,second);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
