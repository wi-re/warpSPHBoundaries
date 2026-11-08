#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "wall.h"
namespace boundary_native {
#ifdef WITH_CUDA
void wall_cuda(at::TensorList,int64_t,int64_t,at::Tensor&,bool);
#endif
template<class T> WallArgs<T> wall_args(at::TensorList t,int64_t body,int64_t N,at::Tensor& pool){return {t[0].const_data_ptr<int32_t>(),t[1].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[8].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[2].const_data_ptr<T>(),t[4].const_data_ptr<T>(),t[5].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[7].const_data_ptr<T>(),t[10].const_data_ptr<T>(),pool.mutable_data_ptr<T>(),t[3].numel(),t[8].size(1),t[9].size(0),body,N};}
void wall_contract(const at::Tensor& start,const at::Tensor& perm,const at::Tensor& c,const at::Tensor& cand,const at::Tensor& h,const at::Tensor& ind,const at::Tensor& R,const at::Tensor& qc,const at::Tensor& qs,const at::Tensor& spec,const at::Tensor& a1,int64_t body,int64_t N,at::Tensor pool,const at::Tensor& second,const at::Tensor& plane,bool use_second){
 std::vector<at::Tensor> t{start,perm,c,cand,h,ind,R,qc,qs,spec,a1};
 TORCH_CHECK(pool.scalar_type()==at::kFloat||pool.scalar_type()==at::kDouble,"Expected FP32/64");
 for(int k=0;k<11;++k){bool integer=k==0||k==1||k==3||k==8||k==9;TORCH_CHECK(t[k].device()==pool.device()&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:pool.scalar_type()),"Invalid wall input dtype/device/stride");}
 if(use_second)TORCH_CHECK(second.scalar_type()==pool.scalar_type()&&plane.scalar_type()==pool.scalar_type()&&second.device()==pool.device()&&plane.device()==pool.device()&&second.is_contiguous()&&plane.is_contiguous()&&second.dim()==2&&second.size(0)==c.size(0)&&second.size(1)==qs.size(1)*3&&plane.numel()==qs.size(1)*3,"Invalid second channels");
 auto rows=cand.numel();TORCH_CHECK(start.dim()==1&&start.numel()==rows+1&&cand.dim()==1&&h.numel()==rows&&ind.numel()==rows&&R.numel()==4&&qs.dim()==2&&qs.size(0)==rows&&qc.dim()==2&&qc.size(0)==rows&&qc.size(1)==qs.size(1)*12&&c.dim()==2&&c.size(1)==qs.size(1)*9&&spec.dim()==2&&spec.size(1)==5&&pool.is_contiguous(),"Invalid wall shapes");
 if(pool.is_cuda()){
#ifdef WITH_CUDA
 if(rows)wall_cuda(use_second?std::vector<at::Tensor>{start,perm,c,cand,h,ind,R,qc,qs,spec,a1,second,plane}:t,body,N,pool,use_second);
#else
 TORCH_CHECK(false,"Native wall was built for CPU only");
#endif
 }else{TORCH_CHECK(pool.device().is_cpu(),"Expected CPU/CUDA");AT_DISPATCH_FLOATING_TYPES(pool.scalar_type(),"boundary_wall_cpu",[&]{auto op=wall_args<scalar_t>(t,body,N,pool);if(use_second){op.second=second.const_data_ptr<scalar_t>();op.plane=plane.const_data_ptr<scalar_t>();}at::parallel_for(0,rows,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i){if(use_second)op.second_row(i);else op(i);}});});}
}
} // namespace boundary_native
TORCH_LIBRARY_FRAGMENT(warpsph_boundaries_native,m){m.def("wall_contract(Tensor start, Tensor perm, Tensor channels, Tensor candidates, Tensor supports, Tensor indicator, Tensor rotation, Tensor quadrature, Tensor status, Tensor spec, Tensor a1, int body, int queries, Tensor(a!) pool, Tensor second, Tensor plane, bool use_second) -> ()",boundary_native::wall_contract);}
