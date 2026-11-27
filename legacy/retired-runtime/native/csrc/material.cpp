#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "material_args.h"
#ifdef WITH_CUDA
void material_cuda(at::TensorList,at::IntArrayRef);
#endif
static void apply(at::TensorList t,at::IntArrayRef dims){
 TORCH_CHECK(t.size()==15&&dims.size()==11,"Invalid material metadata");auto dev=t[0].device();TORCH_CHECK(t[0].scalar_type()==at::kFloat||t[0].scalar_type()==at::kDouble,"Expected FP32/64 material arithmetic");
 for(int k=0;k<15;++k){bool integer=k>=2&&k<=5;TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:t[0].scalar_type()),"Invalid material dtype/device/stride");}
 auto N=t[0].size(0),P=t[1].size(0),E=t[11].size(0),d=dims[0],C=dims[1],A=dims[2];TORCH_CHECK((d==2||d==3)&&C>0&&A>0&&t[0].dim()==2&&t[0].size(1)==C&&t[1].dim()==2&&t[1].size(1)==C&&t[2].numel()==P&&t[3].numel()==P&&t[4].numel()==E+1&&t[5].numel()==N+1&&t[6].dim()==2&&t[6].size(0)==P&&t[6].size(1)==3&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==d&&t[8].numel()==N&&t[10].sizes()==t[7].sizes()&&t[11].dim()==3&&t[11].size(1)==A&&t[11].size(2)==d&&t[12].numel()==N,"Invalid material shapes");
 TORCH_CHECK(dims[3]>=0&&dims[3]+d<=C&&dims[4]>=0&&dims[4]+A*d*d<=C&&dims[5]>=0&&dims[5]+A*d<=C&&dims[6]>=0&&dims[6]<C,"Invalid material offsets");
 if constexpr(false){TORCH_CHECK(t[9].dim()==3&&t[9].size(0)==N&&t[9].size(1)==d&&t[9].size(2)==d&&t[13].sizes()==t[9].sizes()&&t[14].sizes()==t[7].sizes(),"Invalid affine arrays");TORCH_CHECK(dims[7]>=0&&dims[7]+d*d*d<=C&&dims[8]>=0&&dims[8]+d*d*d*d<=C&&dims[9]>=0&&dims[9]+d*d<=C&&dims[10]>=0&&dims[10]+A*d*d*d<=C,"Invalid affine offsets");}
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 material_cuda(t,dims);
#else
 TORCH_CHECK(false,"Native material was built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_cpu",[&]{auto op=material_args<scalar_t,false>(t,dims);at::parallel_for(0,N,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.fluid(i);});at::parallel_for(0,E*A*d,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.react(i);});});}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("material_apply(Tensor[] tensors, int[] dimensions) -> ()",apply);}
