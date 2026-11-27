#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "edge.h"
namespace boundary_native {
#ifdef WITH_CUDA
void edge_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::TensorList,bool,int64_t,at::Tensor&);
void edge_jacobian_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::TensorList,bool,int64_t,at::Tensor&,at::Tensor&);
#endif
template<class T, class S=T> EdgeArgs<T,S> args(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels,at::Tensor& out){
    return {q.const_data_ptr<int64_t>(),e.const_data_ptr<int64_t>(),edges.const_data_ptr<int64_t>(),x.const_data_ptr<T>(),h.const_data_ptr<T>(),v.const_data_ptr<T>(),p[0].const_data_ptr<T>(),p[5].const_data_ptr<T>(),p[3].const_data_ptr<T>(),p[6].const_data_ptr<T>(),p[7].const_data_ptr<T>(),p[1].const_data_ptr<int32_t>(),p[2].const_data_ptr<int32_t>(),p[4].const_data_ptr<int32_t>(),out.mutable_data_ptr<T>(),q.numel(),x.size(0),v.size(0),edges.size(0),int(p[1].size(0)),int(p[2].size(0)),int(p[6].numel()),int(panels),cheb};
}
at::Tensor edge_channels(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels){
    TORCH_CHECK(x.scalar_type()==at::kFloat||x.scalar_type()==at::kDouble,"Expected float32/float64");
    TORCH_CHECK(x.dim()==2&&x.size(1)==2&&v.dim()==2&&v.size(1)==2&&h.dim()==1&&h.numel()==x.size(0),"Invalid geometry shape");
    TORCH_CHECK(q.dim()==1&&e.sizes()==q.sizes()&&edges.dim()==2&&edges.size(1)==2&&p.size()==8,"Invalid topology/plan shape");
    for(const auto& t:{q,e,edges})TORCH_CHECK(t.scalar_type()==at::kLong&&t.device()==x.device()&&t.is_contiguous(),"Invalid topology dtype/device/stride");
    for(const auto& t:{x,h,v})TORCH_CHECK(t.scalar_type()==x.scalar_type()&&t.device()==x.device()&&t.is_contiguous(),"Invalid geometry dtype/device/stride");
    for(int k=0;k<8;++k){bool integer=k==1||k==2||k==4;TORCH_CHECK(p[k].device()==x.device()&&p[k].is_contiguous()&&p[k].scalar_type()==(integer?at::kInt:x.scalar_type()),"Invalid plan dtype/device/stride");}
    TORCH_CHECK(p[1].dim()==2&&p[1].size(1)==9&&p[2].dim()==2&&p[2].size(1)==6&&p[3].numel()==p[2].size(0),"Invalid plan row shape");
    TORCH_CHECK(!cheb||(p[6].numel()>0&&p[6].numel()==p[7].numel()&&panels>0),"Invalid quadrature plan");
    auto out=at::zeros({q.numel(),9},x.options());if(!q.numel())return out;
    if(x.is_cuda()){
#ifdef WITH_CUDA
        edge_cuda(q,e,x,h,v,edges,p,cheb,panels,out);
#else
        TORCH_CHECK(false,"Native boundary extension was built for CPU only");
#endif
    }else{TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_edge_cpu",[&]{auto op=args<scalar_t>(q,e,x,h,v,edges,p,cheb,panels,out);at::parallel_for(0,q.numel(),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}return out;
}
at::Tensor edge_jacobian(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool cheb,int64_t panels){
    TORCH_CHECK(x.scalar_type()==at::kFloat||x.scalar_type()==at::kDouble,"Expected float32/float64");
    TORCH_CHECK(x.dim()==2&&x.size(1)==2&&v.dim()==2&&v.size(1)==2&&h.dim()==1&&h.numel()==x.size(0),"Invalid geometry shape");
    TORCH_CHECK(q.dim()==1&&e.sizes()==q.sizes()&&edges.dim()==2&&edges.size(1)==2&&p.size()==8,"Invalid topology/plan shape");
    for(const auto& t:{q,e,edges})TORCH_CHECK(t.scalar_type()==at::kLong&&t.device()==x.device()&&t.is_contiguous(),"Invalid topology dtype/device/stride");
    for(const auto& t:{x,h,v})TORCH_CHECK(t.scalar_type()==x.scalar_type()&&t.device()==x.device()&&t.is_contiguous(),"Invalid geometry dtype/device/stride");
    for(int k=0;k<8;++k){bool integer=k==1||k==2||k==4;TORCH_CHECK(p[k].device()==x.device()&&p[k].is_contiguous()&&p[k].scalar_type()==(integer?at::kInt:x.scalar_type()),"Invalid plan dtype/device/stride");}
    TORCH_CHECK(p[1].dim()==2&&p[1].size(1)==9&&p[2].dim()==2&&p[2].size(1)==6&&p[3].numel()==p[2].size(0),"Invalid plan row shape");
    TORCH_CHECK(!cheb||(p[6].numel()>0&&p[6].numel()==p[7].numel()&&panels>0),"Invalid quadrature plan");
    auto out=at::zeros({q.numel(),9},x.options());auto jac=at::zeros({q.numel(),9,7},x.options());if(!q.numel())return jac;
    if(x.is_cuda()){
#ifdef WITH_CUDA
        edge_jacobian_cuda(q,e,x,h,v,edges,p,cheb,panels,out,jac);
#else
        TORCH_CHECK(false,"Native boundary extension was built for CPU only");
#endif
    }else{TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_edge_cpu",[&]{auto op=args<scalar_t,EdgeDual<scalar_t>>(q,e,x,h,v,edges,p,cheb,panels,out);op.jac=jac.mutable_data_ptr<scalar_t>();at::parallel_for(0,q.numel(),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}return jac;
}
} // namespace boundary_native
TORCH_LIBRARY(warpsph_boundaries_native,m){m.def("edge_channels(Tensor pair_q, Tensor pair_e, Tensor positions, Tensor supports, Tensor vertices, Tensor edges, Tensor[] plan, bool cheb, int panels) -> Tensor",boundary_native::edge_channels);m.def("edge_jacobian(Tensor pair_q, Tensor pair_e, Tensor positions, Tensor supports, Tensor vertices, Tensor edges, Tensor[] plan, bool cheb, int panels) -> Tensor",boundary_native::edge_jacobian);}
