#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "search.h"
namespace boundary_native {
static inline SearchArgs search_args(at::TensorList t,const at::Tensor& periods,at::Tensor& status){SearchArgs op{t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<double>(),t[5].const_data_ptr<double>(),periods.const_data_ptr<double>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<int64_t>(),nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,status.mutable_data_ptr<int32_t>(),t[0].size(0),t[2].size(0),0};op.proxies=t[6].const_data_ptr<float>();op.element_count=t[5].size(0);return op;}
__global__ void search_kernel(SearchArgs op,bool fill){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.rows){if(fill)op.fill(i);else op.count(i);}}
// Bounded nonperiodic meshes: all lanes filter independent element boxes.
// FP32 outward boxes are a conservative broadphase only. The accepted pair
// predicate remains the original normalized FP64 ball/AABB test.
__device__ __forceinline__ float outward_proxy(double x,bool up){
 float v=float(minimum(1e38,maximum(-1e38,x)));union Bits{float f;uint32_t u;};Bits a;a.f=v;
 if(v==0)a.u=up?1u:0x80000001u;else if((v>0)==up)++a.u;else --a.u;return a.f;
}
__device__ __forceinline__ bool tile_hit(SearchArgs op,int64_t e,const double* q,double h,const float* lo,const float* hi){
 const float* b=op.proxies+6*e;
 if(b[3]<lo[0]||b[0]>hi[0]||b[4]<lo[1]||b[1]>hi[1]||b[5]<lo[2]||b[2]>hi[2])return false;
 return op.intersects(op.elements+6*e,q,h);
}
__global__ void tiled_count(SearchArgs op){
 int64_t qi=blockIdx.x;int lane=threadIdx.x;const double* q=op.x+3*qi;double h=op.h[qi];
 if(op.periods[0]||op.periods[1]||op.periods[2]){if(lane==0)op.count(qi);return;}
 if(!std::isfinite(h)||h<=0||!std::isfinite(q[0])||!std::isfinite(q[1])||!std::isfinite(q[2])){if(lane==0){op.counts[qi]=0;search_error(op.status,4);}return;}
 float lo[3],hi[3];double extent=h*(1.+1.4210854715202004e-14);
 for(int a=0;a<3;++a){lo[a]=outward_proxy(q[a]-extent,false);hi[a]=outward_proxy(q[a]+extent,true);}
 int64_t found=0;for(int64_t e=lane;e<op.element_count;e+=128)found+=tile_hit(op,e,q,h,lo,hi);
 __shared__ int64_t totals[128];totals[lane]=found;__syncthreads();
 for(int stride=64;stride;stride/=2){if(lane<stride)totals[lane]+=totals[lane+stride];__syncthreads();}
 if(lane==0)op.counts[qi]=totals[0];
}
__global__ void tiled_fill(SearchArgs op){
 int64_t qi=blockIdx.x;int tid=threadIdx.x,lane=tid%32,warp=tid/32;
 if(*op.status)return;
 if(op.offsets[op.rows]>op.capacity){if(qi==0&&tid==0)search_error(op.status,3);return;}
 if(op.periods[0]||op.periods[1]||op.periods[2]){if(tid==0)op.fill(qi);return;}
 const double* q=op.x+3*qi;double h=op.h[qi],extent=h*(1.+1.4210854715202004e-14);float lo[3],hi[3];
 for(int a=0;a<3;++a){lo[a]=outward_proxy(q[a]-extent,false);hi[a]=outward_proxy(q[a]+extent,true);}
 int64_t cursor=op.offsets[qi];__shared__ int warp_counts[4];
 for(int64_t base=0;base<op.element_count;base+=128){int64_t e=base+tid;bool hit=e<op.element_count&&tile_hit(op,e,q,h,lo,hi);
  unsigned mask=__ballot_sync(0xffffffffu,hit);int rank=__popc(mask&((1u<<lane)-1u));if(lane==0)warp_counts[warp]=__popc(mask);__syncthreads();
  int previous=0,total=0;for(int w=0;w<4;++w){if(w<warp)previous+=warp_counts[w];total+=warp_counts[w];}
  if(hit){int64_t pos=cursor+previous+rank;op.keys[pos]=e*4096;op.query[pos]=qi;op.owner[pos]=e;for(int a=0;a<3;++a)op.shifts[pos*3+a]=0.;}
  cursor+=total;__syncthreads();
 }
}
void search_cuda(at::TensorList t,const at::Tensor& periods,at::Tensor& status,at::TensorList out,bool fill,bool tiled){const c10::cuda::CUDAGuard guard(t[0].device());auto op=search_args(t,periods,status);
 if(fill){op.offsets=out[0].const_data_ptr<int64_t>();op.keys=out[1].mutable_data_ptr<int64_t>();op.query=out[2].mutable_data_ptr<int64_t>();op.owner=out[3].mutable_data_ptr<int64_t>();op.shifts=out[4].mutable_data_ptr<double>();op.capacity=out[1].numel();}else op.counts=out[0].mutable_data_ptr<int64_t>();
 auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());
 if(tiled&&op.element_count>0&&op.element_count<=4096){if(fill)tiled_fill<<<op.rows,128,0,stream>>>(op);else tiled_count<<<op.rows,128,0,stream>>>(op);}
 else{int threads=op.rows<32768?32:128;search_kernel<<<(op.rows+threads-1)/threads,threads,0,stream>>>(op,fill);}
 C10_CUDA_KERNEL_LAUNCH_CHECK();}
}
