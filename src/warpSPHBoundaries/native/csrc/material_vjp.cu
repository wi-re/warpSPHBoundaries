#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "material_vjp_args.h"
template<class T,bool Affine> __global__ void vjp_kernel(boundary_material_vjp::Args<T,Affine> op,int64_t N){int64_t q=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(q<N)op.query(q);}
void material_vjp_cuda(at::TensorList t,at::IntArrayRef x,bool affine){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[0].size(0);auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_vjp_cuda",[&]{if(N){if(affine)vjp_kernel<<<(N+127)/128,128,0,stream>>>(vjp_args<scalar_t,true>(t,x),N);else vjp_kernel<<<(N+127)/128,128,0,stream>>>(vjp_args<scalar_t,false>(t,x),N);}});C10_CUDA_KERNEL_LAUNCH_CHECK();}
