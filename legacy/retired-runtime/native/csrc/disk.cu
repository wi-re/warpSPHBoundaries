#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "disk.h"
namespace boundary_native {
DiskSlotsArgs disk_slots_args(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
template<class T> DiskArgs<T> disk_args(at::TensorList t,at::IntArrayRef cfg){DiskArgs<T> op{t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[7].const_data_ptr<int32_t>(),t[2].const_data_ptr<T>(),t[3].const_data_ptr<T>(),t[4].const_data_ptr<T>(),t[5].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[8].data_ptr<T>(),t[9].data_ptr<T>(),int(t[7].numel()),{}};for(int k=0;k<8;++k)op.cfg[k]=cfg[k];return op;}
__global__ void disk_slots_kernel(DiskSlotsArgs op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op(i);}
template<class T> __global__ void disk_lookup_kernel(DiskArgs<T> op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.lookup(i);}
template<class T> __global__ void disk_assemble_kernel(DiskArgs<T> op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.assemble(i);}
void disk_slots_cuda(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[1].numel();disk_slots_kernel<<<(N+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(disk_slots_args(t,dims,sc),N);C10_CUDA_KERNEL_LAUNCH_CHECK();}
void disk_cuda(at::TensorList t,at::IntArrayRef cfg){const c10::cuda::CUDAGuard guard(t[0].device());auto P=t[0].numel(),count=P*t[7].numel()*5;auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());AT_DISPATCH_FLOATING_TYPES(t[2].scalar_type(),"boundary_disk_cuda",[&]{auto op=disk_args<scalar_t>(t,cfg);disk_lookup_kernel<<<(count+127)/128,128,0,stream>>>(op,count);disk_assemble_kernel<<<(P+127)/128,128,0,stream>>>(op,P);});C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
