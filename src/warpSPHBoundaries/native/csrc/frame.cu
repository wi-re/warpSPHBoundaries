#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "frame.h"
namespace boundary_native::frame {
using OptionalTensors=std::vector<std::optional<at::Tensor>>;
template<class T> Inputs<T> gpu_views(at::TensorList v){Inputs<T> a;for(int k=0;k<7;++k)if(v[k].defined()){a.p[k]=v[k].const_data_ptr<T>();a.stride[k]=v[k].stride(0);}return a;}
template<class T,bool Tangent> __global__ void forward_kernel(Inputs<T> a,Inputs<T> d,Outputs<T> out){
 for(int64_t row=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<a.bodies*a.particles;row+=int64_t(blockDim.x)*gridDim.x){
  T value[4][2];if constexpr(Tangent)tangent(a,d,row/a.particles,row%a.particles,value);else forward(a,row/a.particles,row%a.particles,value);
  #pragma unroll
  for(int k=0;k<4;++k)for(int j=0;j<2;++j)out.p[k][2*row+j]=value[k][j];
 }
}
template<class T> __global__ void reverse_rows(Inputs<T> a,Bars<T> w,Outputs<T> out,T* partial){
 for(int64_t n=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;n<a.particles;n+=int64_t(blockDim.x)*gridDim.x){
  T sum[2]={};for(int64_t b=0;b<a.bodies;++b){T point[2],body[10];reverse(a,w,b,n,point,body);for(int j=0;j<2;++j)sum[j]+=point[j];if(partial)for(int j=0;j<10;++j)partial[(b*a.particles+n)*10+j]=body[j];}
  if(out.p[0])for(int j=0;j<2;++j)out.p[0][2*n+j]=sum[j];
 }
}
template<class T> __device__ void sum_block(T (&sum)[10]){
 __shared__ T warp_sum[10][8];const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 #pragma unroll
 for(int j=0;j<10;++j){T q=sum[j];for(int offset=16;offset;offset/=2)q+=__shfl_down_sync(0xffffffff,q,offset);if(lane==0)warp_sum[j][warp]=q;}
 __syncthreads();
 if(warp==0){
  #pragma unroll
  for(int j=0;j<10;++j){T q=lane<int(blockDim.x/32)?warp_sum[j][lane]:T(0);for(int offset=16;offset;offset/=2)q+=__shfl_down_sync(0xffffffff,q,offset);sum[j]=q;}
 }
}
template<class T> __global__ void reverse_body_tiles(const T* rows,Outputs<T> out,T* partial,int64_t N,int64_t tiles,int work){
 const int64_t b=blockIdx.x/tiles,tile=blockIdx.x%tiles;T sum[10]={};
 const int64_t stop=(tile+1)*work<N?(tile+1)*work:N;
 for(int64_t n=tile*work+threadIdx.x;n<stop;n+=blockDim.x){
  #pragma unroll
  for(int j=0;j<10;++j)sum[j]+=rows[(b*N+n)*10+j];
 }
 sum_block(sum);
 if(threadIdx.x==0){if(tiles==1)store_body(out,b,sum);else for(int j=0;j<10;++j)partial[(b*tiles+tile)*10+j]=sum[j];}
}
template<class T> __global__ void reverse_body_finish(const T* partial,Outputs<T> out,int64_t tiles){
 const int64_t b=blockIdx.x;T sum[10]={};
 for(int64_t tile=threadIdx.x;tile<tiles;tile+=blockDim.x){
  #pragma unroll
  for(int j=0;j<10;++j)sum[j]+=partial[(b*tiles+tile)*10+j];
 }
 sum_block(sum);if(threadIdx.x==0)store_body(out,b,sum);
}

void cuda_products(at::TensorList v,const OptionalTensors& bars,const OptionalTensors& directions,at::TensorList grads,at::TensorList outputs,int mode,int threads){
 const c10::cuda::CUDAGuard guard(v[0].device());const auto stream=at::cuda::getCurrentCUDAStream(v[0].get_device());
 AT_DISPATCH_FLOATING_TYPES(v[0].scalar_type(),"frame_cuda",[&]{
  auto a=gpu_views<scalar_t>(v);a.particles=v[0].size(0);a.bodies=v[1].size(0);
  std::vector<at::Tensor> ds;for(const auto& d:directions)ds.push_back(d?*d:at::Tensor{});auto d=gpu_views<scalar_t>(ds);
  Outputs<scalar_t> out;Bars<scalar_t> w;
  if(mode==1){
   bool body_requested=false;for(int k=0;k<7;++k)if(grads[k].defined()){out.p[k]=grads[k].mutable_data_ptr<scalar_t>();if(k)body_requested=true;}
   for(int k=0;k<4;++k)if(bars[k])w.p[k]=bars[k]->const_data_ptr<scalar_t>();
   const auto partial=body_requested?at::empty({a.bodies,a.particles,10},v[0].options()):at::Tensor{};
   if(a.particles)reverse_rows<<<std::min<int64_t>(65535,(a.particles+threads-1)/threads),threads,0,stream>>>(a,w,out,partial.defined()?partial.mutable_data_ptr<scalar_t>():nullptr);
   if(a.bodies&&body_requested){
    const int work=threads*8;const int64_t tiles=std::max<int64_t>(1,a.particles/work+(a.particles%work!=0));
    TORCH_CHECK(a.bodies*tiles<=2147483647LL,"Rigid frame reduction grid too large");
    const auto sums=tiles>1?at::empty({a.bodies,tiles,10},v[0].options()):at::Tensor{};
    reverse_body_tiles<<<a.bodies*tiles,threads,0,stream>>>(partial.const_data_ptr<scalar_t>(),out,sums.defined()?sums.mutable_data_ptr<scalar_t>():nullptr,a.particles,tiles,work);
    if(tiles>1)reverse_body_finish<<<a.bodies,threads,0,stream>>>(sums.const_data_ptr<scalar_t>(),out,tiles);
   }
  }else{
   for(int k=0;k<4;++k)out.p[k]=outputs[k].mutable_data_ptr<scalar_t>();const auto rows=a.particles*a.bodies;
   if(rows){const auto blocks=std::min<int64_t>(65535,(rows+threads-1)/threads);if(mode==0)forward_kernel<scalar_t,false><<<blocks,threads,0,stream>>>(a,d,out);else forward_kernel<scalar_t,true><<<blocks,threads,0,stream>>>(a,d,out);}
  }
 });C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
