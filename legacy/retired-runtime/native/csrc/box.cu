#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "box.h"
namespace boundary_native {
__global__ void box_kernel(BoxArgs op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.rows)op(i);}
void box_cuda(BoxArgs op,const at::Tensor& x){const c10::cuda::CUDAGuard guard(x.device());box_kernel<<<(op.rows+127)/128,128,0,at::cuda::getCurrentCUDAStream(x.get_device())>>>(op);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
