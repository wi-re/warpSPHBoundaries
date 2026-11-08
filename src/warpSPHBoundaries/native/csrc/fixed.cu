#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "fixed.h"
namespace boundary_native {
FixedArgs fixed_args(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
__global__ void fixed_kernel(FixedArgs op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op(i);}
void fixed_cuda(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[1].numel();fixed_kernel<<<(N+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(fixed_args(t,dims,sc),N);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
