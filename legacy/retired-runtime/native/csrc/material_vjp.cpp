#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "material_vjp_args.h"
#ifdef WITH_CUDA
void material_vjp_cuda(at::TensorList,at::IntArrayRef,bool);
#endif
template<bool Affine> static void cpu(at::TensorList t,at::IntArrayRef x){AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"material_vjp_cpu",[&]{auto op=vjp_args<scalar_t,Affine>(t,x);at::parallel_for(0,t[0].size(0),32,[&](int64_t lo,int64_t hi){for(auto q=lo;q<hi;++q)op.query(q);});});}
static void apply(at::TensorList t,at::IntArrayRef x,bool affine){
 TORCH_CHECK(t.size()==16&&x.size()==11,"Invalid material VJP metadata");auto dev=t[0].device();auto dtype=t[0].scalar_type();TORCH_CHECK(dtype==at::kFloat||dtype==at::kDouble,"Expected FP32/64 material VJP arithmetic");
 for(int k=0;k<16;++k)TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==((k==2||k==3)?at::kInt:dtype),"Invalid material VJP dtype/device/stride");
 auto d=x[0],C=x[1],A=x[2];TORCH_CHECK((d==2||d==3)&&C>0&&A>0&&t[0].dim()==2&&t[0].size(1)==C&&t[1].dim()==2&&t[1].size(1)==C,"Invalid material VJP moment shapes");auto N=t[0].size(0),P=t[1].size(0);
 TORCH_CHECK(t[2].dim()==1&&t[2].numel()==P&&t[3].dim()==1&&t[3].numel()==N+1&&t[4].dim()==2&&t[4].size(0)==P&&t[4].size(1)==3,"Invalid material VJP adjacency");
 TORCH_CHECK(t[5].dim()==2&&t[5].size(0)==N&&t[5].size(1)==d&&t[6].dim()==1&&t[6].numel()==N&&t[8].sizes()==t[5].sizes()&&t[9].dim()==3&&t[9].size(1)==A&&t[9].size(2)==d&&t[10].sizes()==t[6].sizes()&&t[13].sizes()==t[5].sizes()&&t[14].sizes()==t[6].sizes(),"Invalid material VJP input/output shapes");
 TORCH_CHECK(x[3]>=0&&x[3]+d<=C&&x[4]>=0&&x[4]+A*d*d<=C&&x[5]>=0&&x[5]+A*d<=C&&x[6]>=0&&x[6]<C,"Invalid material VJP offsets");
 if(affine){TORCH_CHECK(t[7].dim()==3&&t[7].size(0)==N&&t[7].size(1)==d&&t[7].size(2)==d&&t[11].sizes()==t[7].sizes()&&t[12].sizes()==t[5].sizes()&&t[15].sizes()==t[7].sizes(),"Invalid affine VJP arrays");TORCH_CHECK(x[7]>=0&&x[7]+d*d*d<=C&&x[8]>=0&&x[8]+d*d*d*d<=C&&x[9]>=0&&x[9]+d*d<=C&&x[10]>=0&&x[10]+A*d*d*d<=C,"Invalid affine VJP offsets");}
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 material_vjp_cuda(t,x,affine);
#else
 TORCH_CHECK(false,"Native material VJP was built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");if(affine)cpu<true>(t,x);else cpu<false>(t,x);}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("material_vjp(Tensor[] tensors, int[] dimensions, bool affine) -> ()",apply);}
