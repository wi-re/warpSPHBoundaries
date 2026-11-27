#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "box.h"
namespace boundary_native {
#ifdef WITH_CUDA
void box_cuda(BoxArgs, const at::Tensor&);
#endif
at::Tensor box_channels(const at::Tensor& x,const at::Tensor& h,const at::Tensor& bounds,const at::Tensor& phi,const at::Tensor& phi1,const at::Tensor& breaks,int64_t degree){
 TORCH_CHECK(x.dim()==2&&x.size(1)==2&&h.dim()==1&&h.numel()==x.size(0)&&bounds.numel()==4,"Invalid box geometry shape");
 TORCH_CHECK(degree>=1&&degree<=32&&breaks.dim()==1&&breaks.numel()>=2,"Invalid box plan");
 int64_t panels=breaks.numel()-1,n=degree+1;
 TORCH_CHECK(phi.dim()==4&&phi.size(0)==panels&&phi.size(1)==panels&&phi.size(2)==n&&phi.size(3)==n&&phi1.sizes()==phi.sizes(),"Invalid coefficient shape");
 for(const auto& t:{x,h,bounds,phi,phi1,breaks})TORCH_CHECK(t.scalar_type()==at::kDouble&&t.device()==x.device()&&t.is_contiguous(),"Expected contiguous float64 box inputs on one device");
 auto out=at::empty({x.size(0),9},x.options());
 BoxArgs op{x.const_data_ptr<double>(),h.const_data_ptr<double>(),bounds.const_data_ptr<double>(),phi.const_data_ptr<double>(),phi1.const_data_ptr<double>(),breaks.const_data_ptr<double>(),out.mutable_data_ptr<double>(),int(degree),int(panels),x.size(0)};
 if(x.is_cuda()){
#ifdef WITH_CUDA
  if(x.size(0))box_cuda(op,x);
#else
  TORCH_CHECK(false,"Native boundary extension was built for CPU only");
#endif
 }else{TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA");at::parallel_for(0,x.size(0),16,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});}
 return out;
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("box_channels(Tensor positions, Tensor supports, Tensor bounds, Tensor phi, Tensor phi1, Tensor breaks, int degree) -> Tensor",boundary_native::box_channels);}
