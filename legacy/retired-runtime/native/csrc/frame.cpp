#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "frame.h"
namespace boundary_native::frame {
using OptionalTensors=std::vector<std::optional<at::Tensor>>;
#ifdef WITH_CUDA
void cuda_products(at::TensorList,const OptionalTensors&,const OptionalTensors&,at::TensorList,at::TensorList,int,int);
#endif
template<class T> Inputs<T> views(at::TensorList v){Inputs<T> a;for(int k=0;k<7;++k)if(v[k].defined()){a.p[k]=v[k].const_data_ptr<T>();a.stride[k]=v[k].stride(0);}return a;}
OptionalTensors products(at::TensorList v,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t mode,int64_t threads){
 TORCH_CHECK(v.size()==7&&bars.size()==4&&directions.size()==7,"Frame products require seven input/direction slots and four cotangents");
 TORCH_CHECK(mode>=0&&mode<=2&&mask>=0&&mask<128,"Invalid frame mode/mask");
 TORCH_CHECK(threads==32||threads==64||threads==128||threads==256,"Invalid frame block size");
 const auto& x=v[0];TORCH_CHECK((x.is_cpu()||x.is_cuda())&&(x.scalar_type()==at::kFloat||x.scalar_type()==at::kDouble),"Frame inputs require CPU/CUDA FP32/FP64");
 TORCH_CHECK(x.dim()==2&&x.size(1)==2&&v[1].dim()==2&&v[1].size(1)==2,"Frames require planar positions/centers");
 const int64_t N=x.size(0),B=v[1].size(0);
 for(int k=0;k<7;++k){
  const bool scalar=k==4||k==6;const auto& t=v[k];
  TORCH_CHECK(t.device()==x.device()&&t.scalar_type()==x.scalar_type(),"Frame dtype/device mismatch");
  TORCH_CHECK(t.dim()==(scalar?1:2)&&t.size(0)==(k==0?N:B)&&(scalar||(t.size(1)==2&&t.stride(1)==1)),"Invalid frame shape/component stride");
  if(directions[k]){const auto& d=*directions[k];TORCH_CHECK(d.device()==x.device()&&d.scalar_type()==x.scalar_type()&&d.sizes()==t.sizes()&&d.is_contiguous(),"Invalid frame direction");}
 }
 for(const auto& b:bars)if(b)TORCH_CHECK(b->device()==x.device()&&b->scalar_type()==x.scalar_type()&&b->sizes()==at::IntArrayRef({B,N,2})&&b->is_contiguous(),"Invalid frame cotangent");
 std::vector<at::Tensor> out,grads(7);OptionalTensors result;
 if(mode==1){for(int k=0;k<7;++k){if(mask&(int64_t(1)<<k))grads[k]=at::empty(v[k].sizes(),x.options());result.push_back(grads[k].defined()?std::optional<at::Tensor>(grads[k]):std::nullopt);}}
 else for(int k=0;k<4;++k){out.push_back(at::empty({B,N,2},x.options()));result.push_back(out.back());}
 if(x.is_cuda()){
#ifdef WITH_CUDA
  cuda_products(v,bars,directions,grads,out,int(mode),int(threads));
#else
  TORCH_CHECK(false,"Native frames were built for CPU only");
#endif
 }else AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"frame_cpu",[&]{
  auto a=views<scalar_t>(v);a.particles=N;a.bodies=B;
  std::vector<at::Tensor> ds;for(const auto& d:directions)ds.push_back(d?*d:at::Tensor{});auto d=views<scalar_t>(ds);
  Outputs<scalar_t> g;Bars<scalar_t> w;for(int k=0;k<7;++k)if(grads[k].defined())g.p[k]=grads[k].mutable_data_ptr<scalar_t>();
  for(int k=0;k<4;++k)if(bars[k])w.p[k]=bars[k]->const_data_ptr<scalar_t>();
  if(mode==1){
   if(g.p[0])at::parallel_for(0,N,128,[&](int64_t lo,int64_t hi){for(int64_t n=lo;n<hi;++n){scalar_t sum[2]={};for(int64_t b=0;b<B;++b){scalar_t q[2],r[10];reverse(a,w,b,n,q,r);for(int j=0;j<2;++j)sum[j]+=q[j];}for(int j=0;j<2;++j)g.p[0][2*n+j]=sum[j];}});
   if(mask&126)at::parallel_for(0,B,1,[&](int64_t lo,int64_t hi){for(int64_t b=lo;b<hi;++b){scalar_t sum[10]={};for(int64_t n=0;n<N;++n){scalar_t q[2],r[10];reverse(a,w,b,n,q,r);for(int j=0;j<10;++j)sum[j]+=r[j];}store_body(g,b,sum);}});
  }else {
   scalar_t* p[4];for(int k=0;k<4;++k)p[k]=out[k].mutable_data_ptr<scalar_t>();
   at::parallel_for(0,B*N,128,[&](int64_t lo,int64_t hi){for(int64_t row=lo;row<hi;++row){scalar_t value[4][2];if(mode==0)forward(a,row/N,row%N,value);else tangent(a,d,row/N,row%N,value);for(int k=0;k<4;++k)for(int j=0;j<2;++j)p[k][2*row+j]=value[k][j];}});
  }
 });
 return result;
}
}
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("frame_products(Tensor[] inputs, Tensor?[] bars, Tensor?[] directions, int mask, int mode, int threads) -> Tensor?[]",boundary_native::frame::products);}
