"""Standalone conditioned polygon integration and ordinary field contraction."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge.conditioned_plan import ELEMENT
from ._planar_code import CPP as PLANAR_CPP
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def conditioned_build(precision,*,pair_loads=False):
    if precision not in ('float32','float64'):raise ValueError('conditioned quadrature supports ordinary fp32/fp64 only')
    base='float' if precision=='float32' else 'double';suffix='f' if precision=='float32' else '';epsilon='1.1920928955078125e-7' if precision=='float32' else '2.220446049250313e-16'
    source=ELEMENT.replace('SCALAR',base).replace('SQRT','sqrt'+suffix).replace('ATAN2','atan2'+suffix).replace('FMA','fma'+suffix).replace('EPSILON',epsilon).replace('wp::address','address').replace('wp::array_store','array_store')
    if 'wp::' in source:raise RuntimeError('Unexpected Warp ABI in conditioned source')
    common=(Path(__file__).parent/'csrc'/'general_support.h').read_text()+'\nnamespace boundary_general {using Base='+base+';using Vec3=Vector3<Base>;\n'
    common+='''struct Plan{Array<int32_t,2> requests;Array<Base,3> coefficients;Array<int32_t,2> lengths;Array<Base,2> bounds;Array<Base,1> constants,nodes,weights;int dimension,surface,compact;};
B_GENERAL_HD inline Base power(Base x,int n){Base value=1;for(int k=0;k<(n<0?-n:n);++k)value=value*x;return n<0?Base(1)/value:value;}
'''
    common+='B_GENERAL_HD inline void element(Vec3 query,Base h,Array<Vec3,2> facets,int first,int last,Plan plan,Array<Base,2> work,int64_t row){\n'+source+'}\n'
    common+='''struct Args{
 const Base *queries,*supports;const int32_t *pq,*pe,*starts,*offsets,*scales;Array<Vec3,2> facets;Plan plan;Array<Base,2> work;Base *pairs,*values;int64_t columns;
 B_GENERAL_HD void integrate(int64_t row)const{int qi=pq[row],ei=pe[row];Base h=supports[qi];Vec3 query={{queries[3*row],queries[3*row+1],queries[3*row+2]}};element(query,h,facets,starts[ei],starts[ei+1],plan,work,row);int C=plan.requests.shape[0];for(int c=0;c<C;++c)pairs[row*columns+c]=(*address(work,row,c)+*address(work,row,C+c))*power(h,scales[c]);}
 B_GENERAL_HD void reduce(int64_t i)const{int64_t row=i/columns,c=i%columns;Base total=0,residual=0;for(int k=offsets[row];k<offsets[row+1];++k){Base term=pairs[int64_t(k)*columns+c]-residual,next=total+term;residual=(next-total)-term;total=next;}values[i]=total;}
};
struct FieldArgs{Args base;Array<int32_t,2> terms;Array<Base,1> factors;Array<Base,3> coefficients;
 B_GENERAL_HD void run(int64_t row,bool integrate)const{int qi=base.pq[row],ei=base.pe[row],C=base.plan.requests.shape[0];Base h=base.supports[qi];Vec3 query={{base.queries[3*row],base.queries[3*row+1],base.queries[3*row+2]}};if(integrate)element(query,h,base.facets,base.starts[ei],base.starts[ei+1],base.plan,base.work,row);
  for(int64_t col=0;col<base.columns;++col){Base total=0,residual=0;for(int t=0;t<terms.shape[0];++t){Base coefficient=*address(coefficients,ei,*address(terms,t,0),col);if(coefficient!=Base(0)){int c=*address(terms,t,1);Base normalized=*address(base.work,row,c)+*address(base.work,row,C+c);Base value=(*address(factors,t)*normalized)*power(h,base.scales[c]);for(int j=0;j<3;++j)value=value*power(query[j],*address(terms,t,2+j));value=coefficient*value;Base term=value-residual,next=total+term;residual=(next-total)-term;total=next;}}base.pairs[row*base.columns+col]=total;}
 }
};
'''
    planar=PLANAR_CPP.replace('PLANAR_SQRT','::sqrt'+suffix).replace('Pair(0)','Base(0)').replace('int start=base.plan.f.shape[0]+base.plan.b.shape[0]+base.plan.v.shape[0];','int start=0;').replace('Base normalized=DS(*address(base.work,row,start+c)).value();','Base normalized=*address(base.work,row,c)+*address(base.work,row,base.plan.requests.shape[0]+c);')
    assert 'DS(' not in planar and 'Pair(' not in planar
    common+=planar+'}\n'
    end=common.rfind('\n}\n');assert end>=0
    common=common[:end+1]+'struct TransposeArgs{FieldArgs field;Array<int32_t,1> reverse,offsets;Array<Base,2> loads;Array<Base,1> volumes;Array<Base,3> out;\n B_GENERAL_HD void run(int64_t index)const{int c=index%out.shape[2],a=(index/out.shape[2])%out.shape[1],ei=index/(out.shape[1]*out.shape[2]);\n Base total=0;\n for(int k=*address(offsets,ei);k<*address(offsets,ei+1);++k){int row=*address(reverse,k),qi=field.base.pq[row],R=field.base.plan.requests.shape[0];Base h=field.base.supports[qi],weight=0;Vec3 delta={{field.base.queries[3*row],field.base.queries[3*row+1],field.base.queries[3*row+2]}};\n  for(int t=0;t<field.terms.shape[0];++t)if(*address(field.terms,t,0)==a){int col=*address(field.terms,t,1);Base normalized=*address(field.base.work,row,col)+*address(field.base.work,row,R+col);Base value=(*address(field.factors,t)*normalized)*power(h,field.base.scales[col]);for(int j=0;j<3;++j)value=value*power(delta[j],*address(field.terms,t,2+j));weight=weight+value;}\n  total=total+*address(volumes,qi)* *address(loads,qi,c)*weight;\n }*address(out,ei,a,c)=total;\n }\n};\n'+common[end+1:]
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    if pair_loads:
        # Separate extension identity: the qualified primal/query transpose
        # generated sources remain unchanged when this opt-in flag is absent.
        common=common.replace('*address(volumes,qi)','Base(1)').replace('*address(loads,qi,c)','*address(loads,row,c)')
    identity=hashlib.sha256((common+str(cuda)+repr((flags,gpu_flags))).encode()).hexdigest()[:16];name='warpsph_boundaries_conditioned_'+identity;ns='boundary_conditioned_'+identity;common=common.replace('boundary_general',ns)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'conditioned_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker='''template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Args arguments(at::TensorList t,at::IntArrayRef dims){using namespace NS;Plan p{view<int32_t,2>(t[11]),view<Base,3>(t[12]),view<int32_t,2>(t[13]),view<Base,2>(t[14]),view<Base,1>(t[15]),view<Base,1>(t[16]),view<Base,1>(t[17]),2,0,int(dims[2])};return {t[0].const_data_ptr<Base>(),t[1].const_data_ptr<Base>(),t[2].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[4].const_data_ptr<int32_t>(),t[10].const_data_ptr<int32_t>(),view<Vec3,2>(t[8]),p,view<Base,2>(t[5]),t[6].data_ptr<Base>(),t[7].data_ptr<Base>(),t[6].size(1)};}
static NS::FieldArgs field_arguments(at::TensorList t,at::IntArrayRef dims){return {arguments(t,dims),view<int32_t,2>(t[18]),view<NS::Base,1>(t[19]),view<NS::Base,3>(t[20])};}
static NS::PlanarArgs planar_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace NS;return {arguments(t,dims),g[0].const_data_ptr<Base>(),g[1].const_data_ptr<Base>(),g[2].const_data_ptr<Base>(),view<int32_t,2>(g[3]),int(t[5].size(1)),int(g[3].size(0))};}
'''
    maker+='static NS::TransposeArgs transpose_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace NS;return {field_arguments(t,dims),view<int32_t,1>(g[0]),view<int32_t,1>(g[1]),view<Base,2>(g[2]),view<Base,1>(g[3]),view<Base,3>(g[4])};}\n'
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "conditioned_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList,at::IntArrayRef,int,bool,at::TensorList);
#endif
static void check(at::TensorList t,at::IntArrayRef dims,bool field){
 TORCH_CHECK(t.size()==(field?21:18)&&dims.size()==3&&dims[0]==2&&dims[1]==0,"Invalid conditioned metadata");auto device=t[0].device();
 for(int k=0;k<int(t.size());++k){bool integer=k==2||k==3||k==4||k==9||k==10||k==11||k==13||k==18;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid conditioned dtype/device/stride");}
 auto P=t[2].numel(),N=t[1].numel(),R=t[11].size(0),C=t[6].size(1);
 TORCH_CHECK(t[0].dim()==2&&t[0].size(0)==P&&t[0].size(1)==3&&t[3].numel()==P&&t[4].numel()==N+1&&t[5].dim()==2&&t[5].size(0)==P&&t[5].size(1)==2*R&&t[6].dim()==2&&t[6].size(0)==P&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==C&&t[8].dim()==3&&t[8].size(1)==3&&t[8].size(2)==3&&t[10].numel()==R&&t[11].dim()==2&&t[11].size(1)==8&&t[12].dim()==3&&t[13].dim()==2&&t[14].dim()==2&&t[14].size(1)==2&&t[16].numel()==t[17].numel(),"Invalid conditioned shapes");
 if(field){TORCH_CHECK(t[18].dim()==2&&t[18].size(1)==5&&t[19].numel()==t[18].size(0)&&t[20].dim()==3&&t[20].size(0)+1==t[9].numel()&&t[20].size(1)==R&&t[20].size(2)==C,"Invalid conditioned field shapes");}else{TORCH_CHECK(C==R,"Invalid conditioned output width");}
}
static void run(at::TensorList t,at::IntArrayRef dims,bool field,bool integrate){
 check(t,dims,field);auto P=t[2].numel(),outputs=t[7].numel();if(!outputs)return;
 if(t[0].is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,dims,field?1:0,integrate,{});
#else
 TORCH_CHECK(false,"Native conditioned operators built for CPU only");
#endif
 }else{TORCH_CHECK(t[0].device().is_cpu(),"Expected CPU/CUDA");auto op=arguments(t,dims);if(field){auto f=field_arguments(t,dims);at::parallel_for(0,P,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)f.run(i,integrate);});}else at::parallel_for(0,P,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.integrate(i);});at::parallel_for(0,outputs,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});}
}
static void launch(at::TensorList t,at::IntArrayRef dims){run(t,dims,false,true);}
static void field_launch(at::TensorList t,at::IntArrayRef dims,bool integrate){run(t,dims,true,integrate);}
static void planar_launch(at::TensorList t,at::IntArrayRef dims,at::TensorList g){
 check(t,dims,false);auto N=t[1].numel();TORCH_CHECK(g.size()==4,"Invalid conditioned planar metadata");
 for(int k=0;k<4;++k)TORCH_CHECK(g[k].device()==t[0].device()&&g[k].is_contiguous()&&g[k].scalar_type()==(k==3?at::kInt:DTYPE),"Invalid conditioned planar dtype/device/stride");
 TORCH_CHECK(t[2].numel()==N&&t[8].size(0)==4*N&&g[0].numel()==N&&g[1].numel()==N&&g[2].dim()==2&&g[2].size(0)==N&&g[2].size(1)==3&&g[3].dim()==2&&g[3].size(0)==4&&g[3].size(1)==3,"Invalid conditioned planar shapes");
 if(!t[7].numel())return;
 if(t[0].is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,dims,2,true,g);
#else
 TORCH_CHECK(false,"Native conditioned planar built for CPU only");
#endif
 }else{auto op=planar_arguments(t,dims,g);at::parallel_for(0,N,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.run(i);});}
}
TORCH_LIBRARY(NAME,m){m.def("launch(Tensor[] tensors, int[] dimensions) -> ()",launch);m.def("field_launch(Tensor[] tensors, int[] dimensions, bool integrate) -> ()",field_launch);m.def("planar_launch(Tensor[] tensors, int[] dimensions, Tensor[] geometry) -> ()",planar_launch);}
'''
    wrapper=wrapper.replace('TORCH_LIBRARY(NAME,m){','\n#ifdef WITH_CUDA\nvoid NAME_cuda_transpose(at::TensorList,at::IntArrayRef,at::TensorList);\n#endif\nstatic void transpose_launch(at::TensorList t,at::IntArrayRef dims,at::TensorList g){\n check(t,dims,true);\n TORCH_CHECK(g.size()==5,"Invalid field transpose metadata");auto device=t[0].device();for(int k=0;k<5;++k)TORCH_CHECK(g[k].device()==device&&g[k].is_contiguous()&&g[k].scalar_type()==(k<2?at::kInt:DTYPE),"Invalid field transpose dtype/device/stride");\n auto E=t[20].size(0),A=t[20].size(1),C=t[20].size(2),N=t[1].numel(),P=t[2].numel();\n TORCH_CHECK(g[0].dim()==1&&g[0].numel()==P&&g[1].dim()==1&&g[1].numel()==E+1&&g[2].dim()==2&&g[2].size(0)==N&&g[2].size(1)==C&&g[3].dim()==1&&g[3].numel()==N&&g[4].dim()==3&&g[4].size(0)==E&&g[4].size(1)==A&&g[4].size(2)==C,"Invalid field transpose shapes");\n if(device.is_cuda()){\n#ifdef WITH_CUDA\n NAME_cuda_transpose(t,dims,g);\n#else\n TORCH_CHECK(false,"Native transpose was built for CPU only");\n#endif\n }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=transpose_arguments(t,dims,g);at::parallel_for(0,g[4].numel(),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.run(i);});}\n}\n\nTORCH_LIBRARY(NAME,m){m.def("transpose_launch(Tensor[] tensors, int[] dimensions, Tensor[] transpose) -> ()",transpose_launch);',1)
    gpu='''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "conditioned_generated.h"
'''+maker+'''
__global__ void integrate_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.integrate(i);}
__global__ void field_kernel(NS::FieldArgs op,int64_t n,bool integrate){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.run(i,integrate);}
__global__ void planar_kernel(NS::PlanarArgs op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.run(i);}
__global__ void reduce_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.reduce(i);}
void NAME_cuda(at::TensorList t,at::IntArrayRef dims,int mode,bool integrate,at::TensorList g){const c10::cuda::CUDAGuard guard(t[0].device());auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());auto P=t[2].numel(),outputs=t[7].numel();if(mode==2){auto N=t[1].numel();planar_kernel<<<(N+127)/128,128,0,stream>>>(planar_arguments(t,dims,g),N);}else{auto op=arguments(t,dims);if(P){if(mode==1)field_kernel<<<(P+127)/128,128,0,stream>>>(field_arguments(t,dims),P,integrate);else integrate_kernel<<<(P+127)/128,128,0,stream>>>(op,P);}if(outputs)reduce_kernel<<<(outputs+127)/128,128,0,stream>>>(op,outputs);}C10_CUDA_KERNEL_LAUNCH_CHECK();}
'''
    gpu+='\n__global__ void transpose_kernel(NS::TransposeArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.run(i);}\nvoid NAME_cuda_transpose(at::TensorList t,at::IntArrayRef dims,at::TensorList g){const c10::cuda::CUDAGuard guard(t[0].device());auto count=g[4].numel();if(count)transpose_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(transpose_arguments(t,dims,g),count);C10_CUDA_KERNEL_LAUNCH_CHECK();}\n'
    def finish(text):return text.replace('NS',ns).replace('NAME',name).replace('DTYPE','at::kFloat' if precision=='float32' else 'at::kDouble')
    if pair_loads:wrapper=wrapper.replace('g[2].size(0)==N&&g[2].size(1)==C','g[2].size(0)==P&&g[2].size(1)==C')
    with _lock:
        for path,text in ((root/'conditioned_generated.h',common),(root/'conditioned.cpp',finish(wrapper)),(root/'conditioned.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'conditioned.cpp')]+([str(root/'conditioned.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
