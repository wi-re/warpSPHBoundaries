#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "fused_edge_host.h"
namespace boundary_native {
#ifdef WITH_CUDA
void fused_edge_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::TensorList,bool,int64_t,at::Tensor&,at::Tensor&);
#endif
std::tuple<at::Tensor,at::Tensor> fused_edge(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool derivatives,int64_t quadrature_size){
    TORCH_CHECK(x.scalar_type()==at::kFloat||x.scalar_type()==at::kDouble,"Expected float32/float64");
    TORCH_CHECK(x.dim()==2&&x.size(1)==2&&v.dim()==2&&v.size(1)==2&&h.dim()==1&&h.numel()==x.size(0),"Invalid geometry shape");
    TORCH_CHECK(q.dim()==1&&e.sizes()==q.sizes()&&edges.dim()==2&&edges.size(1)==2&&p.size()==10,"Invalid topology/plan shape");
    for(const auto& t:{q,e,edges})TORCH_CHECK(t.scalar_type()==at::kLong&&t.device()==x.device()&&t.is_contiguous(),"Invalid topology dtype/device/stride");
    for(const auto& t:{x,h,v})TORCH_CHECK(t.scalar_type()==x.scalar_type()&&t.device()==x.device()&&t.is_contiguous(),"Invalid geometry dtype/device/stride");
    for(int k=0;k<10;++k){bool integer=k==1||k==2||k==7||k==8||k==9;TORCH_CHECK(p[k].device()==x.device()&&p[k].is_contiguous()&&p[k].scalar_type()==(integer?at::kInt:x.scalar_type()),"Invalid plan dtype/device/stride");}
    TORCH_CHECK(p[1].dim()==2&&p[1].size(1)==12&&p[4].numel()==p[1].size(0)&&p[7].dim()==1&&p[7].numel()>0&&p[8].dim()==1,"Invalid fused plan shape");
    TORCH_CHECK(quadrature_size>=0&&quadrature_size<=512&&p[9].dim()==1,"Invalid cooperative quadrature plan");
    const int64_t channels=p[7].numel()-1;
    auto out=at::zeros({q.numel(),channels},x.options());
    auto jac=at::zeros({q.numel(),channels,derivatives?7:0},x.options());
    if(!q.numel()||!channels)return {out,jac};
    if(x.is_cuda()){
#ifdef WITH_CUDA
        fused_edge_cuda(q,e,x,h,v,edges,p,derivatives,quadrature_size,out,jac);
#else
        TORCH_CHECK(false,"Native boundary extension was built for CPU only");
#endif
    }else{
        TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA");
        AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_fused_edge_cpu",[&]{
            if(derivatives)fused_edge_cpu<scalar_t,EdgeDual<scalar_t>>(q,e,x,h,v,edges,p,out,jac);
            else fused_edge_cpu<scalar_t,scalar_t>(q,e,x,h,v,edges,p,out,jac);
        });
    }return {out,jac};
}
} // namespace boundary_native
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("fused_edge(Tensor pair_q, Tensor pair_e, Tensor positions, Tensor supports, Tensor vertices, Tensor edges, Tensor[] plan, bool derivatives, int quadrature_size=0) -> (Tensor, Tensor)",boundary_native::fused_edge);}
