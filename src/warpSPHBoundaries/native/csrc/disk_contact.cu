#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "disk_contact.h"
namespace boundary_native {
DiskContactArgs disk_contact_args(at::TensorList,int64_t,int64_t,double,bool);
__global__ void disk_contact_kernel(DiskContactArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op(i);}
void disk_contact_cuda(at::TensorList t,int64_t K,int64_t base,double al,bool direction){const c10::cuda::CUDAGuard guard(t[0].device());auto count=t[0].numel()*(direction?1:3);disk_contact_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(disk_contact_args(t,K,base,al,direction),count);C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
