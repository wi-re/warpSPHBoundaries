#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "box_distance.h"
namespace boundary_native {
#ifdef WITH_CUDA
void box_distance_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor&,at::Tensor&,at::Tensor&,bool);
#endif
std::tuple<at::Tensor,at::Tensor,at::Tensor> box_distance(const at::Tensor& x,const at::Tensor& g,const at::Tensor& outside,bool derivatives){
 TORCH_CHECK(x.scalar_type()==at::kFloat&&g.scalar_type()==at::kFloat&&outside.scalar_type()==at::kBool,"Box distance expects FP32 geometry and bool solid flags");
 TORCH_CHECK(x.device()==g.device()&&x.device()==outside.device()&&x.is_contiguous()&&g.is_contiguous()&&outside.is_contiguous(),"Box distance device/stride mismatch");
 TORCH_CHECK(x.dim()==2&&x.size(1)==2&&g.dim()==2&&g.size(1)==8&&outside.dim()==1&&outside.numel()==g.size(0),"Box distance expects [N,2], [K,8], [K]");
 auto out=at::empty({x.size(0),3},x.options()),jac=at::empty({derivatives?x.size(0):0,3,10},x.options()),selected=at::empty({x.size(0)},x.options().dtype(at::kLong));
 if(x.is_cuda()){
#ifdef WITH_CUDA
  box_distance_cuda(x,g,outside,out,jac,selected,derivatives);
#else
  TORCH_CHECK(false,"Box distance was built for CPU only");
#endif
 }else{TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA box geometry");
  auto run=[&](auto tag){using S=decltype(tag);BoxDistanceArgs<S> a{x.const_data_ptr<float>(),g.const_data_ptr<float>(),outside.const_data_ptr<bool>(),out.mutable_data_ptr<float>(),derivatives?jac.mutable_data_ptr<float>():nullptr,selected.mutable_data_ptr<int64_t>(),g.size(0)};at::parallel_for(0,x.size(0),64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)a(i);});};
  if(derivatives)run(BoxDual{});else run(float{});
 }
 return {out,jac,selected};
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("box_distance(Tensor points, Tensor geometry, Tensor outside, bool derivatives) -> (Tensor, Tensor, Tensor)",boundary_native::box_distance);}
