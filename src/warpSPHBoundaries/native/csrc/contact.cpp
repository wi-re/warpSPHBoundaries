#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "contact.h"
namespace boundary_native {
ContactArgs contact_args(at::TensorList t,int64_t N,int64_t body,double al,bool direction){return {t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[2].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[8].const_data_ptr<int32_t>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<double>(),t[6].const_data_ptr<double>(),t[7].const_data_ptr<double>(),t[9].const_data_ptr<double>(),t[10].const_data_ptr<double>(),t[11].data_ptr<double>(),N,body,al,direction};}
#ifdef WITH_CUDA
void contact_cuda(at::TensorList,int64_t,int64_t,double,bool);
#endif
void polygon_contact(at::TensorList t,int64_t N,int64_t body,double al,bool direction){
 TORCH_CHECK(t.size()==12&&N>=0&&body>=0,"Invalid contact metadata");auto device=t[0].device();
 for(int k=0;k<12;++k){bool integer=k<4||k==8;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:at::kDouble),"Invalid contact dtype/device/stride");}
 auto rows=t[3].numel();TORCH_CHECK(t[0].numel()==rows+1&&t[4].numel()==2*rows&&t[5].numel()==rows&&t[6].numel()==rows&&t[7].numel()%2==0&&t[8].numel()%2==0&&t[10].numel()==4&&t[1].numel()==t[2].numel()&&t[9].numel()>=(direction?(body+1)*N*2:N*2)&&t[11].numel()>=(direction?(body+1)*N:2*N),"Invalid contact shapes");
 if(device.is_cuda()){
#ifdef WITH_CUDA
 if(rows)contact_cuda(t,N,body,al,direction);
#else
 TORCH_CHECK(false,"Native contact was built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=contact_args(t,N,body,al,direction);at::parallel_for(0,rows,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("polygon_contact(Tensor[] tensors, int queries, int body, float half_angle, bool direction) -> ()",boundary_native::polygon_contact);}
