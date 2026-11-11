#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "fused_edge_host.h"
namespace boundary_native {
template<class T,class S> __global__ void fused_edge_terms(FusedEdgeArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.pairs*op.terms)op.term(i);}
template<class T,class S> __global__ void fused_edge_reduce(FusedEdgeArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.pairs*op.channels)op.reduce(i);}
template<class T,class S> void launch_fused_edge(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,at::Tensor& out,at::Tensor& jac,cudaStream_t stream){
    auto ta=at::zeros({q.numel(),p[1].size(0)},x.options()),tb=at::zeros_like(ta);
    auto ja=at::zeros({ta.numel(),std::is_same<S,T>::value?0:7},x.options()),jb=at::zeros_like(ja);
    auto op=fused_edge_args<T,S>(q,e,x,h,v,edges,p,ta,tb,ja,jb,out,jac);
    if(ta.numel())fused_edge_terms<<<(ta.numel()+127)/128,128,0,stream>>>(op);
    fused_edge_reduce<<<(out.numel()+127)/128,128,0,stream>>>(op);
}
void fused_edge_cuda(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool derivatives,at::Tensor& out,at::Tensor& jac){
    const c10::cuda::CUDAGuard guard(x.device());auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_fused_edge_cuda",[&]{
        if(derivatives)launch_fused_edge<scalar_t,EdgeDual<scalar_t>>(q,e,x,h,v,edges,p,out,jac,stream);
        else launch_fused_edge<scalar_t,scalar_t>(q,e,x,h,v,edges,p,out,jac,stream);
    });C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace boundary_native
