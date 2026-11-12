#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "fixed.h"
namespace boundary_native {
template<class T> FixedArgs<T> fixed_args(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
template<class T> __global__ void fixed_kernel(FixedArgs<T> op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op(i);}
void fixed_cuda(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[1].numel();AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"fixed_topology_cuda",[&]{fixed_kernel<scalar_t><<<(N+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(fixed_args<scalar_t>(t,dims,sc),N);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
