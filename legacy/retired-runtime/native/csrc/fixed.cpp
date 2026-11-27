#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "fixed.h"
namespace boundary_native {
template<class T> FixedArgs<T> fixed_args(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){
 return {t[0].const_data_ptr<T>(),t[1].const_data_ptr<T>(),t[3].const_data_ptr<T>(),t[7].const_data_ptr<T>(),t[2].const_data_ptr<int32_t>(),t[4].const_data_ptr<int32_t>(),t[5].const_data_ptr<int32_t>(),t[6].const_data_ptr<int32_t>(),t[8].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[10].const_data_ptr<int32_t>(),t[11].data_ptr<int32_t>(),t[12].data_ptr<T>(),T(sc[0]),T(sc[1]),T(sc[2]),T(sc[3]),T(sc[4]),T(sc[5]),dims[0],dims[1],dims[2],dims[3],t[4].numel()/2};
}
template FixedArgs<float> fixed_args<float>(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
template FixedArgs<double> fixed_args<double>(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
#ifdef WITH_CUDA
void fixed_cuda(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
#endif
void fixed_topology(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){
 TORCH_CHECK(t.size()==13&&dims.size()==4&&sc.size()==6,"Invalid fixed topology metadata");
 auto real_dtype=t[0].scalar_type();TORCH_CHECK(real_dtype==at::kFloat||real_dtype==at::kDouble,"Expected FP32/FP64 fixed topology");
 auto dev=t[0].device();for(int k=0;k<13;++k){bool real=k==0||k==1||k==3||k==7||k==12;TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(real?real_dtype:at::kInt),"Invalid fixed topology dtype/device/stride");}
 int64_t N=t[1].numel(),nx=dims[0],ny=dims[1],K=dims[2],nb=dims[3];
 TORCH_CHECK(nx>0&&ny>0&&K>0&&nb>0&&sc[2]>0&&sc[5]>0&&t[0].numel()==2*N&&t[2].numel()==N&&t[3].numel()%2==0&&t[4].numel()%2==0&&t[5].numel()==nx*ny+1&&t[7].numel()==nx*ny&&t[8].numel()==nx*ny&&t[9].numel()==nb+1&&t[11].numel()==N*K&&t[12].numel()==N,"Invalid fixed topology shapes");
 if(dev.is_cuda()){
#ifdef WITH_CUDA
  if(N)fixed_cuda(t,dims,sc);
#else
  TORCH_CHECK(false,"Native fixed topology was built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(real_dtype,"fixed_topology_cpu",[&]{auto op=fixed_args<scalar_t>(t,dims,sc);at::parallel_for(0,N,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("fixed_topology(Tensor[] tensors, int[] dimensions, float[] scalars) -> ()",boundary_native::fixed_topology);}
