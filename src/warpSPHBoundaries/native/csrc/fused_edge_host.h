#pragma once
#include <ATen/Parallel.h>
#include "fused_edge.h"
namespace boundary_native {
template<class T,class S> FusedEdgeArgs<T,S> fused_edge_args(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,at::Tensor& ta,at::Tensor& tb,at::Tensor& ja,at::Tensor& jb,at::Tensor& out,at::Tensor& jac,int quadrature_size=0){
    return {q.const_data_ptr<int64_t>(),e.const_data_ptr<int64_t>(),edges.const_data_ptr<int64_t>(),x.const_data_ptr<T>(),h.const_data_ptr<T>(),v.const_data_ptr<T>(),p[1].const_data_ptr<int32_t>(),p[2].const_data_ptr<int32_t>(),p[7].const_data_ptr<int32_t>(),p[8].const_data_ptr<int32_t>(),p[0].const_data_ptr<T>(),p[3].const_data_ptr<T>(),p[4].const_data_ptr<T>(),p[5].const_data_ptr<T>(),p[6].const_data_ptr<T>(),ta.mutable_data_ptr<T>(),tb.mutable_data_ptr<T>(),ja.mutable_data_ptr<T>(),jb.mutable_data_ptr<T>(),out.mutable_data_ptr<T>(),jac.mutable_data_ptr<T>(),q.numel(),x.size(0),v.size(0),edges.size(0),int(p[1].size(0)),int(p[7].numel()-1),p[9].const_data_ptr<int32_t>(),int(p[9].numel()),quadrature_size};
}
template<class T,class S> void fused_edge_cpu(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,at::Tensor& out,at::Tensor& jac){
    auto ta=at::zeros({q.numel(),p[1].size(0)},x.options()),tb=at::zeros_like(ta);
    auto ja=at::zeros({ta.numel(),std::is_same<S,T>::value?0:7},x.options()),jb=at::zeros_like(ja);
    auto op=fused_edge_args<T,S>(q,e,x,h,v,edges,p,ta,tb,ja,jb,out,jac);
    at::parallel_for(0,ta.numel(),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.term(i);});
    at::parallel_for(0,out.numel(),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});
}
} // namespace boundary_native
