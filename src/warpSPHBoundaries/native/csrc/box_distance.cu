#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "box_distance.h"
namespace boundary_native {
template<class S> __global__ void box_distance_kernel(BoxDistanceArgs<S> a,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)a(i);}
void box_distance_cuda(const at::Tensor& x,const at::Tensor& g,const at::Tensor& outside,at::Tensor& out,at::Tensor& jac,at::Tensor& selected,bool derivatives){
 const c10::cuda::CUDAGuard guard(x.device());if(!x.size(0))return;
 auto run=[&](auto tag){using S=decltype(tag);BoxDistanceArgs<S> a{x.const_data_ptr<float>(),g.const_data_ptr<float>(),outside.const_data_ptr<bool>(),out.mutable_data_ptr<float>(),derivatives?jac.mutable_data_ptr<float>():nullptr,selected.mutable_data_ptr<int64_t>(),g.size(0)};box_distance_kernel<<<(x.size(0)+127)/128,128,0,at::cuda::getCurrentCUDAStream(x.get_device())>>>(a,x.size(0));};
 if(derivatives)run(BoxDual{});else run(float{});C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
