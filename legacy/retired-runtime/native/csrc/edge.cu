#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "edge.h"
namespace boundary_native {
template<class T, class S=T> EdgeArgs<T,S> args(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels,at::Tensor& out){
    return {q.const_data_ptr<int64_t>(),e.const_data_ptr<int64_t>(),edges.const_data_ptr<int64_t>(),x.const_data_ptr<T>(),h.const_data_ptr<T>(),v.const_data_ptr<T>(),p[0].const_data_ptr<T>(),p[5].const_data_ptr<T>(),p[3].const_data_ptr<T>(),p[6].const_data_ptr<T>(),p[7].const_data_ptr<T>(),p[1].const_data_ptr<int32_t>(),p[2].const_data_ptr<int32_t>(),p[4].const_data_ptr<int32_t>(),out.mutable_data_ptr<T>(),q.numel(),x.size(0),v.size(0),edges.size(0),int(p[1].size(0)),int(p[2].size(0)),int(p[6].numel()),int(panels),cheb};
}
template<class T,class S> __global__ void edge_kernel(EdgeArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.pairs)op(i);}
void edge_cuda(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels,at::Tensor& out){
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_edge_cuda",[&]{auto op=args<scalar_t>(q,e,x,h,v,edges,p,cheb,panels,out);edge_kernel<<<(q.numel()+127)/128,128,0,stream>>>(op);});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void edge_jacobian_cuda(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels,at::Tensor& out,at::Tensor& jac){
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_edge_cuda",[&]{auto op=args<scalar_t,EdgeDual<scalar_t>>(q,e,x,h,v,edges,p,cheb,panels,out);op.jac=jac.mutable_data_ptr<scalar_t>();edge_kernel<<<(q.numel()+127)/128,128,0,stream>>>(op);});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace boundary_native
