"""Owned native weighted-disk sample/reduction ABI; original expression order."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge.weighted_plan import COMMON,SAMPLE,BOUNDED_TRIG,INTEGRATE
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def weighted_build(precision):
    if precision not in ('float64','float32'):raise ValueError('weighted disk supports ordinary fp32/fp64 only')
    base='double' if precision=='float64' else 'float'
    common=(Path(__file__).parent/'csrc'/'general_support.h').read_text()
    common+='\nnamespace boundary_general {using Base='+base+''';
struct Vec{Base v[3];B_GENERAL_HD Vec(Base x=0,Base y=0,Base z=0):v{x,y,z}{} B_GENERAL_HD Base operator[](int i)const{return v[i];}
 B_GENERAL_HD Vec operator*(Base x)const{return Vec(v[0]*x,v[1]*x,v[2]*x);} B_GENERAL_HD Vec operator+(Vec x)const{return Vec(v[0]+x[0],v[1]+x[1],v[2]+x[2]);}};
using Pair=Vector2<Base>;
struct Plan{Array<int32_t,2> requests,terms;Array<Vec,1> coefficients;Array<Pair,1> angular;};
struct Rules{Array<Vec,1> radial,normals;Array<int32_t,1> offsets,query;};
'''
    prelude=COMMON.replace('SCALAR',base)
    trig='T s=::sin(theta),c=::cos(theta);'
    if precision=='float32':prelude+=BOUNDED_TRIG;trig='T s,c;bounded_trig(theta,s,c);'
    sample=prelude+SAMPLE.replace('FB_TRIG',trig)
    reduce=COMMON.replace('SCALAR',base)+INTEGRATE
    def adapt(source):
        return source.replace('wp::address','address').replace('wp::array_store','array_store').replace('wp::abs','::fabs')
    common+='B_GENERAL_HD inline void sample(Plan plan,Rules rules,Array<Vec,2> scratch,int radial,int angular){\n'+adapt(sample)+'}\n'
    common+='B_GENERAL_HD inline Base integrate(Plan plan,Rules rules,Array<Vec,2> scratch,int row,int column){\n'+adapt(reduce)+'}\n'
    common+='''struct Args{Plan plan;Rules rules;Array<Vec,2> scratch;const Base* supports;const int32_t* scales;Array<Base,2> work,values;
 B_GENERAL_HD void prepare(int64_t index)const{int angular=plan.angular.shape[0];sample(plan,rules,scratch,index/angular,index%angular);}
 B_GENERAL_HD void reduce(int64_t index)const{int cols=plan.requests.shape[0],row=index/cols,col=index%cols;Base value=integrate(plan,rules,scratch,row,col),scale=1;int degree=scales[col];for(int k=0;k<(degree<0?-degree:degree);++k)scale*=supports[row];if(degree<0)scale=Base(1)/scale;*address(work,row,col)=value;*address(values,row,col)=value*scale;}
};
}
'''
    if 'wp::' in common:raise RuntimeError('Unexpected Warp ABI in weighted source')
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    identity=hashlib.sha256((common+str(cuda)+repr((flags,gpu_flags))).encode()).hexdigest()[:16];name='warpsph_boundaries_weighted_'+identity;ns='boundary_weighted_'+identity
    common=common.replace('boundary_general',ns)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'weighted_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker='''template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Args arguments(at::TensorList t){using namespace NS;return {{view<int32_t,2>(t[0]),view<int32_t,2>(t[1]),view<Vec,1>(t[2]),view<Pair,1>(t[3])},{view<Vec,1>(t[4]),view<Vec,1>(t[7]),view<int32_t,1>(t[5]),view<int32_t,1>(t[6])},view<Vec,2>(t[10]),t[8].const_data_ptr<Base>(),t[9].const_data_ptr<int32_t>(),view<Base,2>(t[11]),view<Base,2>(t[12])};}
'''
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "weighted_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList);
#endif
static void launch(at::TensorList t){
 TORCH_CHECK(t.size()==13,"Invalid weighted tensor count");auto device=t[0].device();
 for(int k=0;k<13;++k){bool integer=k==0||k==1||k==5||k==6||k==9;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid weighted dtype/device/stride");}
 auto rows=t[8].numel(),cols=t[0].size(0),radial=t[4].size(0),angular=t[3].size(0);
 TORCH_CHECK(t[0].dim()==2&&t[0].size(1)==5&&t[1].dim()==2&&t[1].size(1)==3&&t[2].numel()==3*t[1].size(0)&&t[3].size(1)==2&&t[4].size(1)==3&&t[5].numel()==rows+1&&t[6].numel()==radial&&t[7].numel()==3*rows&&t[9].numel()==cols&&t[10].numel()==6*radial*angular&&t[11].dim()==2&&t[11].size(0)==rows&&t[11].size(1)==cols&&t[12].sizes()==t[11].sizes(),"Invalid weighted shapes");
 if(!rows||!cols)return;
 if(device.is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t);
#else
 TORCH_CHECK(false,"Native weighted operators were built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=arguments(t);at::parallel_for(0,radial*angular,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.prepare(i);});at::parallel_for(0,rows*cols,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});}
}
TORCH_LIBRARY(NAME,m){m.def("launch(Tensor[] tensors) -> ()",launch);}
'''
    gpu='''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "weighted_generated.h"
'''+maker+'''
__global__ void prepare_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.prepare(i);}
__global__ void reduce_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.reduce(i);}
void NAME_cuda(at::TensorList t){const c10::cuda::CUDAGuard guard(t[0].device());auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());auto op=arguments(t);int64_t samples=t[4].size(0)*t[3].size(0),outputs=t[11].numel();if(samples)prepare_kernel<<<(samples+127)/128,128,0,stream>>>(op,samples);reduce_kernel<<<(outputs+127)/128,128,0,stream>>>(op,outputs);C10_CUDA_KERNEL_LAUNCH_CHECK();}
'''
    def finish(text):return text.replace('NS',ns).replace('NAME',name).replace('DTYPE','at::kDouble' if precision=='float64' else 'at::kFloat')
    with _lock:
        for path,text in ((root/'weighted_generated.h',common),(root/'weighted.cpp',finish(wrapper)),(root/'weighted.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'weighted.cpp')]+([str(root/'weighted.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
