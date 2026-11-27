#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "contact.h"
namespace boundary_native {
ContactArgs contact_args(at::TensorList,int64_t,int64_t,double,bool);
__global__ void contact_kernel(ContactArgs op,int64_t rows){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<rows)op(i);}
void contact_cuda(at::TensorList t,int64_t N,int64_t body,double al,bool direction){const c10::cuda::CUDAGuard guard(t[0].device());auto rows=t[3].numel();contact_kernel<<<(rows+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(contact_args(t,N,body,al,direction),rows);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
