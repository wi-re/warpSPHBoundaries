#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "solid_step.h"
namespace boundary_native {
#ifdef WITH_CUDA
void assemble_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor&);
void contract_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor&,bool);
#endif
void solid_assemble(const at::Tensor& pair,const at::Tensor& offsets,const at::Tensor& status,at::Tensor out){
 TORCH_CHECK(pair.dim()==2&&out.dim()==2&&pair.size(0)==out.size(0)&&offsets.dim()==1&&offsets.numel()==out.size(1)+1&&status.numel()==1,"Invalid assembly shapes");
 TORCH_CHECK(pair.scalar_type()==at::kFloat||pair.scalar_type()==at::kDouble,"Expected FP32/64");
 TORCH_CHECK(out.scalar_type()==pair.scalar_type()&&offsets.scalar_type()==at::kLong&&status.scalar_type()==at::kInt,"Invalid assembly dtypes");
 for(auto& t:{pair,offsets,status,out})TORCH_CHECK(t.device()==out.device()&&t.is_contiguous(),"Invalid assembly device/stride");
 if(out.is_cuda()){
#ifdef WITH_CUDA
 if(out.numel())assemble_cuda(pair,offsets,status,out);
#else
 TORCH_CHECK(false,"Native assembly was built for CPU only");
#endif
 }else{TORCH_CHECK(out.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(pair.scalar_type(),"boundary_assemble_cpu",[&]{AssemblyArgs<scalar_t> op{pair.const_data_ptr<scalar_t>(),offsets.const_data_ptr<int64_t>(),status.const_data_ptr<int32_t>(),out.mutable_data_ptr<scalar_t>(),out.size(1),pair.size(1),out.size(0)};at::parallel_for(0,out.numel(),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}
}
void solid_contract(const at::Tensor& aggregate,const at::Tensor& coeff,const at::Tensor& gradient,const at::Tensor& status,at::Tensor out,bool cov){
 TORCH_CHECK(out.dim()==2&&(out.size(1)==2||out.size(1)==3)&&aggregate.dim()==2&&aggregate.size(1)==out.size(0)&&coeff.dim()==1&&coeff.numel()==out.size(0)&&gradient.sizes()==out.sizes()&&status.numel()==1,"Invalid contraction shapes");
 int64_t d=out.size(1);TORCH_CHECK(aggregate.size(0)>=(cov?1+d+d*(d+1)/2:1+d),"Contraction channels missing");
 TORCH_CHECK(aggregate.scalar_type()==at::kFloat||aggregate.scalar_type()==at::kDouble,"Expected FP32/64");
 for(const auto& t:{aggregate,coeff,gradient,out})TORCH_CHECK(t.scalar_type()==out.scalar_type()&&t.device()==out.device()&&t.is_contiguous(),"Invalid contraction dtype/device/stride");
 TORCH_CHECK(status.device()==out.device()&&status.scalar_type()==at::kInt&&status.is_contiguous(),"Invalid contraction status");
 if(out.is_cuda()){
#ifdef WITH_CUDA
 if(out.size(0))contract_cuda(aggregate,coeff,gradient,status,out,cov);
#else
 TORCH_CHECK(false,"Native contraction was built for CPU only");
#endif
 }else{TORCH_CHECK(out.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(out.scalar_type(),"boundary_contract_cpu",[&]{ContractArgs<scalar_t> op{aggregate.const_data_ptr<scalar_t>(),coeff.const_data_ptr<scalar_t>(),gradient.const_data_ptr<scalar_t>(),status.const_data_ptr<int32_t>(),out.mutable_data_ptr<scalar_t>(),out.size(0),int(d),cov};at::parallel_for(0,out.size(0),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}
}
#ifdef WITH_CUDA
void density_vjp_cuda(at::TensorList);
void contract_vjp_cuda(at::TensorList,bool);
#endif
void solid_density_vjp(at::TensorList t){
 TORCH_CHECK(t.size()==6&&t[0].dim()==2&&t[1].dim()==1&&t[2].dim()==1&&t[3].numel()==1&&t[4].dim()==2&&t[5].dim()==1,"Invalid density VJP inputs");int64_t n=t[1].numel(),d=t[4].size(1);TORCH_CHECK((d==2||d==3)&&t[0].size(0)>=1+d+d*(d+1)/2&&t[0].size(1)==n&&t[2].numel()==n&&t[4].size(0)==n&&t[5].numel()==n,"Invalid density VJP shapes");
 auto dtype=t[0].scalar_type();TORCH_CHECK(dtype==at::kFloat||dtype==at::kDouble,"Expected FP32/FP64");for(int k=0;k<6;++k)TORCH_CHECK(t[k].device()==t[0].device()&&t[k].is_contiguous()&&t[k].scalar_type()==(k==2?t[2].scalar_type():k==3?at::kInt:dtype),"Invalid density VJP dtype/device/stride");
 TORCH_CHECK(t[2].scalar_type()==dtype||t[2].scalar_type()==at::kDouble,"Invalid density support dtype");
 if(t[0].is_cuda()){
#ifdef WITH_CUDA
 if(n)density_vjp_cuda(t);
#else
 TORCH_CHECK(false,"Native VJP was built for CPU only");
#endif
 }else{TORCH_CHECK(t[0].device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(dtype,"boundary_density_vjp_cpu",[&]{
 auto apply=[&](auto supports){using S=std::remove_cv_t<std::remove_pointer_t<decltype(supports)>>;DensityVJPArgs<scalar_t,S> op{t[0].const_data_ptr<scalar_t>(),t[1].const_data_ptr<scalar_t>(),supports,t[3].const_data_ptr<int32_t>(),t[4].mutable_data_ptr<scalar_t>(),t[5].mutable_data_ptr<scalar_t>(),n,int(d)};at::parallel_for(0,n,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});};
 if(t[2].scalar_type()==dtype)apply(t[2].const_data_ptr<scalar_t>());else apply(t[2].const_data_ptr<double>());
 });}
}
void solid_contract_vjp(at::TensorList t,bool covariance){
 TORCH_CHECK(t.size()==8&&t[0].dim()==2&&t[1].dim()==1&&t[2].dim()==2&&t[3].dim()==2&&t[4].numel()==1&&t[5].dim()==1&&t[6].dim()==2&&t[7].sizes()==t[0].sizes(),"Invalid contraction VJP inputs");int64_t n=t[1].numel(),d=t[2].size(1);TORCH_CHECK((d==2||d==3)&&t[0].size(1)==n&&t[0].size(0)>=(covariance?1+d+d*(d+1)/2:1+d)&&t[2].size(0)==n&&t[3].sizes()==t[2].sizes()&&t[5].numel()==n&&t[6].sizes()==t[2].sizes(),"Invalid contraction VJP shapes");auto dtype=t[0].scalar_type();TORCH_CHECK(dtype==at::kFloat||dtype==at::kDouble,"Expected FP32/FP64");for(int k=0;k<8;++k)TORCH_CHECK(t[k].device()==t[0].device()&&t[k].is_contiguous()&&t[k].scalar_type()==(k==4?at::kInt:dtype),"Invalid contraction VJP dtype/device/stride");
 if(t[0].is_cuda()){
#ifdef WITH_CUDA
 if(n)contract_vjp_cuda(t,covariance);
#else
 TORCH_CHECK(false,"Native VJP was built for CPU only");
#endif
 }else{TORCH_CHECK(t[0].device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(dtype,"boundary_contract_vjp_cpu",[&]{ContractVJPArgs<scalar_t> op{t[0].const_data_ptr<scalar_t>(),t[1].const_data_ptr<scalar_t>(),t[2].const_data_ptr<scalar_t>(),t[3].const_data_ptr<scalar_t>(),t[4].const_data_ptr<int32_t>(),t[5].mutable_data_ptr<scalar_t>(),t[6].mutable_data_ptr<scalar_t>(),t[7].mutable_data_ptr<scalar_t>(),n,t[0].size(0),int(d),covariance};at::parallel_for(0,n,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){
 m.def("solid_density_vjp(Tensor[] tensors) -> ()",boundary_native::solid_density_vjp);
 m.def("solid_contract_vjp(Tensor[] tensors, bool covariance) -> ()",boundary_native::solid_contract_vjp);
 m.def("solid_assemble(Tensor pairs, Tensor offsets, Tensor status, Tensor(a!) aggregate) -> ()",boundary_native::solid_assemble);
 m.def("solid_contract(Tensor aggregate, Tensor coefficients, Tensor gradients, Tensor status, Tensor(a!) out, bool covariance) -> ()",boundary_native::solid_contract);
}
