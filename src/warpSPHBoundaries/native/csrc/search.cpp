#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "search.h"
namespace boundary_native {
#ifdef WITH_CUDA
void search_cuda(at::TensorList,const at::Tensor&,at::Tensor&,at::TensorList,bool,bool);
#endif
static inline SearchArgs search_args(at::TensorList t,const at::Tensor& periods,at::Tensor& status){SearchArgs op{t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<double>(),t[5].const_data_ptr<double>(),periods.const_data_ptr<double>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<int64_t>(),nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,status.mutable_data_ptr<int32_t>(),t[0].size(0),t[2].size(0),0};op.proxies=t[6].const_data_ptr<float>();op.element_count=t[5].size(0);return op;}
void check_search(at::TensorList t,const at::Tensor& periods,const at::Tensor& status){
 TORCH_CHECK(t.size()==7&&t[0].dim()==2&&t[0].size(1)==3&&t[1].dim()==1&&t[1].numel()==t[0].size(0),"Invalid query shape");
 TORCH_CHECK(t[2].dim()==3&&t[2].size(1)==2&&t[2].size(2)==3&&t[3].dim()==2&&t[3].size(0)==t[2].size(0)&&t[3].size(1)==4&&t[4].dim()==1&&t[5].dim()==3&&t[5].size(1)==2&&t[5].size(2)==3,"Invalid search shape");
 TORCH_CHECK(t[6].sizes()==t[5].sizes(),"Invalid search proxy shape");
 for(int k=0;k<7;++k)TORCH_CHECK(t[k].device()==t[0].device()&&t[k].is_contiguous()&&t[k].scalar_type()==(k==3||k==4?at::kLong:k==6?at::kFloat:at::kDouble),"Invalid search dtype/device/stride");
 TORCH_CHECK(periods.numel()==3&&periods.scalar_type()==at::kDouble&&periods.device()==t[0].device()&&periods.is_contiguous()&&status.numel()==1&&status.scalar_type()==at::kInt&&status.device()==t[0].device()&&status.is_contiguous(),"Invalid periods/status");
}
void search_run(at::TensorList t,const at::Tensor& periods,at::Tensor status,at::TensorList out,bool fill,bool tiled){
 check_search(t,periods,status);int64_t rows=t[0].size(0);
 for(int k=0;k<out.size();++k)TORCH_CHECK(out[k].device()==t[0].device()&&out[k].is_contiguous()&&out[k].scalar_type()==(fill&&k==4?at::kDouble:at::kLong),"Invalid search output");
 TORCH_CHECK((!fill&&out.size()==1&&out[0].numel()==rows)||(fill&&out.size()==5&&out[0].numel()==rows+1&&out[2].numel()==out[1].numel()&&out[3].numel()==out[1].numel()&&out[4].dim()==2&&out[4].size(0)==out[1].numel()&&out[4].size(1)==3),"Invalid search output shapes");
 if(t[0].is_cuda()){
#ifdef WITH_CUDA
 if(rows)search_cuda(t,periods,status,out,fill,tiled);
#else
 TORCH_CHECK(false,"Native search was built for CPU only");
#endif
 }else{TORCH_CHECK(t[0].device().is_cpu(),"Expected CPU/CUDA");auto op=search_args(t,periods,status);
 if(fill){op.offsets=out[0].const_data_ptr<int64_t>();op.keys=out[1].mutable_data_ptr<int64_t>();op.query=out[2].mutable_data_ptr<int64_t>();op.owner=out[3].mutable_data_ptr<int64_t>();op.shifts=out[4].mutable_data_ptr<double>();op.capacity=out[1].numel();}else op.counts=out[0].mutable_data_ptr<int64_t>();
 at::parallel_for(0,rows,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i){if(fill)op.fill(i);else op.count(i);}});}
}
void search_count(const at::Tensor& x,const at::Tensor& h,const at::Tensor& bounds,const at::Tensor& meta,const at::Tensor& leaves,const at::Tensor& elements,const at::Tensor& proxies,const at::Tensor& periods,at::Tensor counts,at::Tensor status,bool tiled){search_run({x,h,bounds,meta,leaves,elements,proxies},periods,status,{counts},false,tiled);}
void search_fill(const at::Tensor& x,const at::Tensor& h,const at::Tensor& bounds,const at::Tensor& meta,const at::Tensor& leaves,const at::Tensor& elements,const at::Tensor& proxies,const at::Tensor& periods,const at::Tensor& offsets,at::Tensor keys,at::Tensor query,at::Tensor owner,at::Tensor shift,at::Tensor status,bool tiled){search_run({x,h,bounds,meta,leaves,elements,proxies},periods,status,{offsets,keys,query,owner,shift},true,tiled);}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){
 m.def("search_count(Tensor positions, Tensor supports, Tensor bounds, Tensor meta, Tensor leaves, Tensor elements, Tensor proxies, Tensor periods, Tensor(a!) counts, Tensor(b!) status, bool tiled) -> ()",boundary_native::search_count);
 m.def("search_fill(Tensor positions, Tensor supports, Tensor bounds, Tensor meta, Tensor leaves, Tensor elements, Tensor proxies, Tensor periods, Tensor offsets, Tensor(a!) keys, Tensor(b!) query, Tensor(c!) owner, Tensor(d!) shift, Tensor(e!) status, bool tiled) -> ()",boundary_native::search_fill);
}
