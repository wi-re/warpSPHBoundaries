#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "material_control_vjp_args.h"
template<class G,bool Affine> __global__ void control_kernel(boundary_material_controls::Args<G,Affine> op,int64_t E){int64_t e=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(e<E)op.element(e);}
void material_control_vjp_cuda(at::TensorList t,at::IntArrayRef x,bool affine){const c10::cuda::CUDAGuard guard(t[0].device());auto E=t[0].size(0);auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_control_vjp_cuda",[&]{if(E){if(affine)control_kernel<<<(E+127)/128,128,0,stream>>>(control_args<scalar_t,true>(t,x),E);else control_kernel<<<(E+127)/128,128,0,stream>>>(control_args<scalar_t,false>(t,x),E);}});C10_CUDA_KERNEL_LAUNCH_CHECK();}
