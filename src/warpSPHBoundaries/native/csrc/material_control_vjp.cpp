#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "material_control_vjp_args.h"
#ifdef WITH_CUDA
void material_control_vjp_cuda(at::TensorList,at::IntArrayRef,bool);
#endif
template<bool Affine> static void cpu(at::TensorList t,at::IntArrayRef x){AT_DISPATCH_FLOATING_TYPES(t[0].scalar_type(),"control_vjp_cpu",[&]{auto op=control_args<scalar_t,Affine>(t,x);at::parallel_for(0,t[0].size(0),16,[&](int64_t lo,int64_t hi){for(auto e=lo;e<hi;++e)op.element(e);});});}
static void apply(at::TensorList t,at::IntArrayRef x,bool affine){
 TORCH_CHECK(t.size()==20&&x.size()==15,"Invalid material control VJP metadata");auto dev=t[0].device();TORCH_CHECK(t[0].scalar_type()==at::kFloat||t[0].scalar_type()==at::kDouble,"Expected FP32/64 packed-field cotangents");
 for(int k=0;k<20;++k)TORCH_CHECK(t[k].device()==dev&&t[k].is_contiguous()&&t[k].scalar_type()==(k==0?t[0].scalar_type():(k>=6&&k<=14?at::kInt:at::kDouble)),"Invalid control VJP dtype/device/stride");
 auto d=x[0],C=x[1],A=x[2],AR=x[11],RA=x[12],UA=x[13],DA=x[14];TORCH_CHECK((d==2||d==3)&&C>=d*d&&A>0&&AR>0&&RA>0&&UA>0&&DA>0&&t[0].dim()==3&&t[0].size(2)==C,"Invalid control VJP dimensions");auto E=t[0].size(0);
 TORCH_CHECK(t[1].sizes()==at::IntArrayRef({E,RA,d,d})&&t[2].sizes()==at::IntArrayRef({E,UA,d})&&t[3].sizes()==at::IntArrayRef({E,DA,d})&&t[4].sizes()==at::IntArrayRef({E,RA,AR})&&t[5].sizes()==at::IntArrayRef({E,UA,A}),"Invalid control VJP polynomial shapes");
 TORCH_CHECK(t[6].sizes()==at::IntArrayRef({RA})&&t[7].sizes()==at::IntArrayRef({DA})&&t[8].sizes()==at::IntArrayRef({RA,UA})&&t[9].sizes()==at::IntArrayRef({UA,DA})&&t[10].sizes()==at::IntArrayRef({UA,RA})&&t[11].sizes()==at::IntArrayRef({RA,d})&&t[12].sizes()==at::IntArrayRef({RA,d,d})&&t[13].sizes()==at::IntArrayRef({DA,d})&&t[14].sizes()==at::IntArrayRef({UA,RA,d}),"Invalid control VJP index maps");
 TORCH_CHECK(t[15].sizes()==t[1].sizes()&&t[16].sizes()==t[2].sizes()&&t[17].sizes()==t[3].sizes()&&t[18].sizes()==at::IntArrayRef({E,AR,d,d})&&t[19].sizes()==at::IntArrayRef({E,A,d}),"Invalid control VJP output shapes");
 TORCH_CHECK(x[3]>=0&&x[3]+d<=C&&x[4]>=0&&x[4]+A*d*d<=C&&x[5]>=0&&x[5]+A*d<=C&&x[6]>=0&&x[6]<C,"Invalid control VJP offsets");
 if(affine)TORCH_CHECK(x[7]>=0&&x[7]+d*d*d<=C&&x[8]>=0&&x[8]+d*d*d*d<=C&&x[9]>=0&&x[9]+d*d<=C&&x[10]>=0&&x[10]+A*d*d*d<=C,"Invalid affine control VJP offsets");
 if(dev.is_cuda()){
#ifdef WITH_CUDA
 material_control_vjp_cuda(t,x,affine);
#else
 TORCH_CHECK(false,"Native control VJP built for CPU only");
#endif
 }else{TORCH_CHECK(dev.is_cpu(),"Expected CPU/CUDA");if(affine)cpu<true>(t,x);else cpu<false>(t,x);}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("material_control_vjp(Tensor[] tensors, int[] dimensions, bool affine) -> ()",apply);}
