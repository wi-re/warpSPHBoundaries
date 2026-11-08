#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "disk.h"
namespace boundary_native {
DiskSlotsArgs disk_slots_args(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){return {t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[3].const_data_ptr<double>(),t[4].const_data_ptr<double>(),t[2].const_data_ptr<int32_t>(),t[5].const_data_ptr<int32_t>(),t[6].const_data_ptr<int32_t>(),t[7].data_ptr<int32_t>(),sc[0],sc[1],sc[2],dims[0],dims[1],dims[2]};}
template<class T> DiskArgs<T> disk_args(at::TensorList t,at::IntArrayRef cfg){DiskArgs<T> op{t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[7].const_data_ptr<int32_t>(),t[2].const_data_ptr<T>(),t[3].const_data_ptr<T>(),t[4].const_data_ptr<T>(),t[5].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[8].data_ptr<T>(),t[9].data_ptr<T>(),int(t[7].numel()),{}};for(int k=0;k<8;++k)op.cfg[k]=cfg[k];return op;}
#ifdef WITH_CUDA
void disk_slots_cuda(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
void disk_cuda(at::TensorList,at::IntArrayRef);
#endif
void disk_slots(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){
 TORCH_CHECK(t.size()==8&&dims.size()==3&&sc.size()==3,"Invalid disk slot metadata");auto dev=t[0].device();for(int k=0;k<8;++k){bool real=k==0||k==1||k==3||k==4;TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(real?at::kDouble:at::kInt),"Invalid disk slot dtype/device/stride");}
 int64_t N=t[1].numel(),nx=dims[0],ny=dims[1],K=dims[2];TORCH_CHECK(nx>0&&ny>0&&K>0&&sc[2]>0&&t[0].numel()==2*N&&t[2].numel()==N&&t[3].numel()==2*t[4].numel()&&t[5].numel()==nx*ny+1&&t[6].numel()==t[4].numel()&&t[7].numel()==N*K,"Invalid disk slot shapes");
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 if(N)disk_slots_cuda(t,dims,sc);
#else
 TORCH_CHECK(false,"Native disk slots were built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");auto op=disk_slots_args(t,dims,sc);at::parallel_for(0,N,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});}
}
void disk_channels(at::TensorList t,at::IntArrayRef cfg){
 TORCH_CHECK(t.size()==10&&cfg.size()==8,"Invalid disk channel metadata");auto dev=t[2].device();TORCH_CHECK(t[2].scalar_type()==at::kFloat||t[2].scalar_type()==at::kDouble,"Expected FP32/64");
 for(int k=0;k<10;++k){bool integer=k==0||k==1||k==7;TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:t[2].scalar_type()),"Invalid disk dtype/device/stride");}
 auto P=t[0].numel(),G=t[7].numel();TORCH_CHECK(G>0&&t[1].numel()==P&&t[2].numel()==2*t[3].numel()&&t[4].numel()==2*t[5].numel()&&t[8].numel()==P*G*5&&t[9].numel()==P*G*9,"Invalid disk channel shapes");
 for(auto k:cfg)TORCH_CHECK(k>0,"Invalid disk table resolution");TORCH_CHECK(cfg[2]<=12&&cfg[3]<=12&&cfg[6]<=12&&cfg[7]<=12,"Disk polynomial exceeds existing order limit");
 auto block=6*cfg[0]*cfg[1]*cfg[2]*cfg[3]*5+cfg[4]*cfg[5]*cfg[6]*cfg[7]*5;TORCH_CHECK(t[6].numel()==G*block,"Invalid disk coefficient shape");
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 if(P)disk_cuda(t,cfg);
#else
 TORCH_CHECK(false,"Native disk channels were built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(t[2].scalar_type(),"boundary_disk_cpu",[&]{auto op=disk_args<scalar_t>(t,cfg);at::parallel_for(0,P*G*5,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.lookup(i);});at::parallel_for(0,P,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.assemble(i);});});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("disk_slots(Tensor[] tensors, int[] dimensions, float[] scalars) -> ()",boundary_native::disk_slots);m.def("disk_channels(Tensor[] tensors, int[] config) -> ()",boundary_native::disk_channels);}
