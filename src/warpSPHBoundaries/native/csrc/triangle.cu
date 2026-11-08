#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "triangle.h"
namespace boundary_native {
TriangleArgs triangle_args(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
__global__ void triangle_kernel(TriangleArgs op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op(i);}
void triangle_cuda(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[1].numel();triangle_kernel<<<(N+63)/64,64,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(triangle_args(t,dims,sc),N);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
