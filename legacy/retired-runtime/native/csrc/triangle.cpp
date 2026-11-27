#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "triangle.h"
namespace boundary_native {
TriangleArgs triangle_args(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){
 return {t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[3].const_data_ptr<double>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<double>(),t[7].const_data_ptr<double>(),t[8].const_data_ptr<double>(),t[9].const_data_ptr<double>(),t[10].const_data_ptr<double>(),t[11].const_data_ptr<double>(),t[2].const_data_ptr<int32_t>(),t[6].const_data_ptr<int32_t>(),t[12].data_ptr<double>(),t[13].data_ptr<double>(),t[14].data_ptr<int32_t>(),{int(dims[0]),int(dims[1]),int(dims[2])},int(t[4].numel()),int(t[5].numel()),int(t[8].numel()),int(dims[3]),sc[0],sc[1],sc[2],sc[3],sc[4]};
}
#ifdef WITH_CUDA
void triangle_cuda(at::TensorList,at::IntArrayRef,at::ArrayRef<double>);
#endif
void triangle_channels(at::TensorList t,at::IntArrayRef dims,at::ArrayRef<double> sc){
 TORCH_CHECK(t.size()==15&&dims.size()==4&&sc.size()==5,"Invalid triangle metadata");
 auto device=t[0].device();for(int k=0;k<15;++k)TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==((k==2||k==6||k==14)?at::kInt:at::kDouble),"Invalid triangle dtype/device/stride");
 int64_t N=t[1].numel();TORCH_CHECK(t[0].numel()==2*N&&t[2].numel()==N&&t[3].numel()==6&&t[4].numel()<=2&&t[5].numel()==t[6].numel()&&t[6].numel()==t[7].numel()&&t[8].numel()>=2&&t[9].numel()==56&&t[10].numel()==56&&t[11].numel()==12&&t[12].numel()==12*N&&t[13].numel()==12*N&&t[14].numel()==N,"Invalid triangle shapes");
 TORCH_CHECK(dims[0]>=0&&dims[0]<3&&dims[1]>=0&&dims[1]<3&&dims[2]>=0&&dims[2]<3&&dims[3]>0&&sc[4]>0.,"Invalid triangle order/tolerance/budget");
 if(device.is_cuda()){
#ifdef WITH_CUDA
 if(N)triangle_cuda(t,dims,sc);
#else
 TORCH_CHECK(false,"Native triangles were built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=triangle_args(t,dims,sc);at::parallel_for(0,N,1,[&](int64_t lo,int64_t hi){for(auto row=lo;row<hi;++row)op(row);});}
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("triangle_channels(Tensor[] tensors, int[] dimensions, float[] scalars) -> ()",boundary_native::triangle_channels);}
