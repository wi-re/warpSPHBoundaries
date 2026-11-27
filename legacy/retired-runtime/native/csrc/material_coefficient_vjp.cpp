#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "material_coefficient_vjp_args.h"
#ifdef WITH_CUDA
void material_coefficient_vjp_cuda(at::TensorList,at::IntArrayRef,bool);
#endif
template<bool Affine> static void cpu(at::TensorList t,at::IntArrayRef x){AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_coefficient_vjp_cpu",[&]{auto op=coefficient_args<scalar_t,Affine>(t,x);at::parallel_for(0,t[0].size(0),32,[&](int64_t lo,int64_t hi){for(auto row=lo;row<hi;++row)op.pair(row);});});}
static void apply(at::TensorList t,at::IntArrayRef x,bool affine){
 TORCH_CHECK(t.size()==12&&x.size()==11,"Invalid material coefficient VJP metadata");auto dev=t[0].device();auto dtype=t[0].scalar_type();TORCH_CHECK(dtype==at::kFloat||dtype==at::kDouble,"Expected FP32/64 coefficient VJP arithmetic");
 for(int k=0;k<12;++k)TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==((k==1||k==2)?at::kInt:dtype),"Invalid coefficient VJP dtype/device/stride");
 auto d=x[0],C=x[1],A=x[2];TORCH_CHECK((d==2||d==3)&&C>=d*d&&A>0&&t[0].dim()==2&&t[0].size(1)==3&&t[3].dim()==2&&t[3].size(1)==d,"Invalid coefficient VJP dimensions");auto P=t[0].size(0),N=t[3].size(0);
 TORCH_CHECK(t[1].dim()==1&&t[1].numel()==P&&t[2].dim()==1&&t[2].numel()==P&&t[4].dim()==1&&t[4].numel()==N&&t[6].sizes()==t[3].sizes()&&t[7].dim()==3&&t[7].size(1)==A&&t[7].size(2)==d&&t[8].sizes()==t[4].sizes()&&t[11].dim()==2&&t[11].size(0)==P&&t[11].size(1)==C,"Invalid coefficient VJP input/output shapes");
 TORCH_CHECK(x[3]>=0&&x[3]+d<=C&&x[4]>=0&&x[4]+A*d*d<=C&&x[5]>=0&&x[5]+A*d<=C&&x[6]>=0&&x[6]<C,"Invalid coefficient VJP offsets");
 if(affine){TORCH_CHECK(t[5].dim()==3&&t[5].size(0)==N&&t[5].size(1)==d&&t[5].size(2)==d&&t[9].sizes()==t[5].sizes()&&t[10].sizes()==t[3].sizes(),"Invalid affine coefficient VJP arrays");TORCH_CHECK(x[7]>=0&&x[7]+d*d*d<=C&&x[8]>=0&&x[8]+d*d*d*d<=C&&x[9]>=0&&x[9]+d*d<=C&&x[10]>=0&&x[10]+A*d*d*d<=C,"Invalid affine coefficient VJP offsets");}
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 material_coefficient_vjp_cuda(t,x,affine);
#else
 TORCH_CHECK(false,"Native coefficient VJP was built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");if(affine)cpu<true>(t,x);else cpu<false>(t,x);}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("material_coefficient_vjp(Tensor[] tensors, int[] dimensions, bool affine) -> ()",apply);}
