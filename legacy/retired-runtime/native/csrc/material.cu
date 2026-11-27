#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "material_args.h"
template<class T> __global__ void material_fluid(boundary_material::Args<T,false> op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op.fluid(i);}
template<class T> __global__ void material_react(boundary_material::Args<T,false> op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.react(i);}
void material_cuda(at::TensorList t,at::IntArrayRef dims){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[0].size(0),count=t[11].numel();auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_cuda",[&]{auto op=material_args<scalar_t,false>(t,dims);if(N)material_fluid<<<(N+127)/128,128,0,stream>>>(op,N);if(count)material_react<<<(count+127)/128,128,0,stream>>>(op,count);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
