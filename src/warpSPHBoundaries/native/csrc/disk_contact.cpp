#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "disk_contact.h"
namespace boundary_native {
DiskContactArgs disk_contact_args(at::TensorList t,int64_t K,int64_t base,double al,bool direction){return {t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[2].const_data_ptr<double>(),t[3].const_data_ptr<double>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<double>(),t[6].const_data_ptr<double>(),t[7].const_data_ptr<double>(),t[8].data_ptr<double>(),K,base,al,direction};}
#ifdef WITH_CUDA
void disk_contact_cuda(at::TensorList,int64_t,int64_t,double,bool);
#endif
void disk_contact(at::TensorList t,int64_t K,int64_t base,double al,bool direction){
 TORCH_CHECK(t.size()==9&&K>0&&base>=0,"Invalid disk contact metadata");auto dev=t[0].device();for(int k=0;k<9;++k)TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(k<2?at::kInt:at::kDouble),"Invalid disk contact dtype/device/stride");
 auto P=t[0].numel(),rows=t[1].numel();TORCH_CHECK(P==rows*K&&t[2].numel()==2*rows&&t[3].numel()==rows&&t[4].numel()==2*t[5].numel()&&t[7].numel()==4&&t[8].numel()==P*(direction?1:3),"Invalid disk contact shapes");
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 if(P)disk_contact_cuda(t,K,base,al,direction);
#else
 TORCH_CHECK(false,"Native disk contact was built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");auto op=disk_contact_args(t,K,base,al,direction);at::parallel_for(0,P*(direction?1:3),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("disk_contact(Tensor[] tensors, int slots_per_row, int vector_base, float half_angle, bool direction) -> ()",boundary_native::disk_contact);}
