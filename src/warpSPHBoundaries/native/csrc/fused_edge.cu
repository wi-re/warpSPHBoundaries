#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "fused_edge_host.h"
namespace boundary_native {
template<class T,class S> __global__ void fused_edge_terms(FusedEdgeArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.pairs*op.terms)op.term(i);}
template<class T,class S> __global__ void fused_edge_reduce(FusedEdgeArgs<T,S> op){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<op.pairs*op.channels)op.reduce(i);}
// Each selected pair/term owns a block. Independent node contributions are
// computed in parallel; lane zero adds only valid nodes in the original order.
template<class T,class S> __global__ void fused_edge_quadrature(FusedEdgeArgs<T,S> op){
    int64_t pair=blockIdx.x/op.cooperative_count;
    int t=op.cooperative_ids[blockIdx.x%op.cooperative_count];
    const int32_t* row=op.rows+12*t;
    typename FusedEdgeArgs<T,S>::Frame frame;
    if(!op.geometry(pair,row,frame))return; // uniform across this block
    extern __shared__ __align__(16) unsigned char storage[];
    T* values=reinterpret_cast<T*>(storage);
    T* jac=values+op.quadrature_size;
    bool* valid=reinterpret_cast<bool*>(values+op.quadrature_size*(std::is_same<S,T>::value?1:8));
    int count=2*(row[10]+1)*row[9];
    for(int i=threadIdx.x;i<count;i+=blockDim.x){
        bool active;S value=op.node(frame,row,i,active);valid[i]=active;store(values,jac,i,value);
    }
    __syncthreads();
    if(threadIdx.x==0){S total=0;for(int i=0;i<count;++i)if(valid[i])total+=op.load(values,jac,i);
        op.finish(pair*op.terms+t,row,frame,total);
    }
}
template<class T,class S> void launch_fused_edge(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,at::Tensor& out,at::Tensor& jac,cudaStream_t stream,int quadrature_size){
    auto ta=at::zeros({q.numel(),p[1].size(0)},x.options()),tb=at::zeros_like(ta);
    auto ja=at::zeros({ta.numel(),std::is_same<S,T>::value?0:7},x.options()),jb=at::zeros_like(ja);
    auto op=fused_edge_args<T,S>(q,e,x,h,v,edges,p,ta,tb,ja,jb,out,jac,quadrature_size);
    if(ta.numel())fused_edge_terms<<<(ta.numel()+127)/128,128,0,stream>>>(op);
    if(op.quadrature_size&&op.cooperative_count){
        size_t shared=op.quadrature_size*((std::is_same<S,T>::value?1:8)*sizeof(T)+sizeof(bool));
        fused_edge_quadrature<<<op.pairs*op.cooperative_count,128,shared,stream>>>(op);
    }
    fused_edge_reduce<<<(out.numel()+127)/128,128,0,stream>>>(op);
}
void fused_edge_cuda(const at::Tensor& q,const at::Tensor& e,const at::Tensor& x,const at::Tensor& h,const at::Tensor& v,const at::Tensor& edges,at::TensorList p,bool derivatives,int64_t quadrature_size,at::Tensor& out,at::Tensor& jac){
    const c10::cuda::CUDAGuard guard(x.device());auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"boundary_fused_edge_cuda",[&]{
        if(derivatives)launch_fused_edge<scalar_t,EdgeDual<scalar_t>>(q,e,x,h,v,edges,p,out,jac,stream,int(quadrature_size));
        else launch_fused_edge<scalar_t,scalar_t>(q,e,x,h,v,edges,p,out,jac,stream,int(quadrature_size));
    });C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace boundary_native
