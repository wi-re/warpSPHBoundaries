#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "material_coefficient_vjp_args.h"
template<class T,bool Affine> __global__ void coefficient_kernel(boundary_material_coefficient::Args<T,Affine> op,int64_t P){int64_t row=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(row<P)op.pair(row);}
void material_coefficient_vjp_cuda(at::TensorList t,at::IntArrayRef x,bool affine){const c10::cuda::CUDAGuard guard(t[0].device());auto P=t[0].size(0);auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_coefficient_vjp_cuda",[&]{if(P){if(affine)coefficient_kernel<<<(P+127)/128,128,0,stream>>>(coefficient_args<scalar_t,true>(t,x),P);else coefficient_kernel<<<(P+127)/128,128,0,stream>>>(coefficient_args<scalar_t,false>(t,x),P);}});C10_CUDA_KERNEL_LAUNCH_CHECK();}
