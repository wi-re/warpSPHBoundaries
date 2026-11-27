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
template<class T,class S> __global__ void density_vjp_kernel(DensityVJPArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.n)op(i);}
template<class T> __global__ void contract_vjp_kernel(ContractVJPArgs<T> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.n)op(i);}
void density_vjp_cuda(at::TensorList t){const c10::cuda::CUDAGuard guard(t[0].device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"boundary_density_vjp_cuda",[&]{
 auto apply=[&](auto supports){using S=std::remove_cv_t<std::remove_pointer_t<decltype(supports)>>;DensityVJPArgs<scalar_t,S> op{t[0].const_data_ptr<scalar_t>(),t[1].const_data_ptr<scalar_t>(),supports,t[3].const_data_ptr<int32_t>(),t[4].mutable_data_ptr<scalar_t>(),t[5].mutable_data_ptr<scalar_t>(),t[1].numel(),int(t[4].size(1))};density_vjp_kernel<<<(op.n+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(op);};
 if(t[2].scalar_type()==t[0].scalar_type())apply(t[2].const_data_ptr<scalar_t>());else apply(t[2].const_data_ptr<double>());
 });C10_CUDA_KERNEL_LAUNCH_CHECK();}
void contract_vjp_cuda(at::TensorList t,bool cov){const c10::cuda::CUDAGuard guard(t[0].device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"boundary_contract_vjp_cuda",[&]{ContractVJPArgs<scalar_t> op{t[0].const_data_ptr<scalar_t>(),t[1].const_data_ptr<scalar_t>(),t[2].const_data_ptr<scalar_t>(),t[3].const_data_ptr<scalar_t>(),t[4].const_data_ptr<int32_t>(),t[5].mutable_data_ptr<scalar_t>(),t[6].mutable_data_ptr<scalar_t>(),t[7].mutable_data_ptr<scalar_t>(),t[1].numel(),t[0].size(0),int(t[2].size(1)),cov};contract_vjp_kernel<<<(op.n+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(op);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
