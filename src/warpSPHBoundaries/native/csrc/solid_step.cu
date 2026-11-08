#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "solid_step.h"
namespace boundary_native {
template<class T> __global__ void assemble_kernel(AssemblyArgs<T> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.n*op.channels)op(i);}
template<class T> __global__ void contract_kernel(ContractArgs<T> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.n)op(i);}
void assemble_cuda(const at::Tensor& pair,const at::Tensor& offsets,const at::Tensor& status,at::Tensor& out){const c10::cuda::CUDAGuard guard(out.device());AT_DISPATCH_FLOATING_TYPES(pair.scalar_type(),"boundary_assemble_cuda",[&]{AssemblyArgs<scalar_t> op{pair.const_data_ptr<scalar_t>(),offsets.const_data_ptr<int64_t>(),status.const_data_ptr<int32_t>(),out.mutable_data_ptr<scalar_t>(),out.size(1),pair.size(1),out.size(0)};assemble_kernel<<<(out.numel()+127)/128,128,0,at::cuda::getCurrentCUDAStream(out.get_device())>>>(op);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
void contract_cuda(const at::Tensor& aggregate,const at::Tensor& coeff,const at::Tensor& gradient,const at::Tensor& status,at::Tensor& out,bool cov){const c10::cuda::CUDAGuard guard(out.device());AT_DISPATCH_FLOATING_TYPES(out.scalar_type(),"boundary_contract_cuda",[&]{ContractArgs<scalar_t> op{aggregate.const_data_ptr<scalar_t>(),coeff.const_data_ptr<scalar_t>(),gradient.const_data_ptr<scalar_t>(),status.const_data_ptr<int32_t>(),out.mutable_data_ptr<scalar_t>(),out.size(0),int(out.size(1)),cov};contract_kernel<<<(out.size(0)+127)/128,128,0,at::cuda::getCurrentCUDAStream(out.get_device())>>>(op);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
