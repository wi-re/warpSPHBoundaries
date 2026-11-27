"""Native spherical-shell samples and contraction with an owned array ABI."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge.shell_plan import COMMON,BUILD,INTEGRATE,PLANE_CUTS,PLANE_BOUNDS,SPHERE_CUTS,SPHERE_BOUNDS
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def shell_build(precision,geometry):
    if precision not in ('float32','float64') or geometry not in ('plane','sphere'):raise ValueError('ordinary precision and plane/sphere shell required')
    base='double' if precision=='float64' else 'float';sqrt='sqrt' if precision=='float64' else 'sqrtf';fma='fma' if precision=='float64' else 'fmaf'
    common=(Path(__file__).parent/'csrc'/'general_support.h').read_text()
    common+='\nnamespace boundary_general {using Base='+base+''';
struct Vec{Base v[3];B_GENERAL_HD Vec(Base x=0,Base y=0,Base z=0):v{x,y,z}{} B_GENERAL_HD Base operator[](int i)const{return v[i];}
 B_GENERAL_HD Vec operator*(Base x)const{return Vec(v[0]*x,v[1]*x,v[2]*x);} B_GENERAL_HD Vec operator/(Base x)const{return Vec(v[0]/x,v[1]/x,v[2]/x);} B_GENERAL_HD Vec operator+(Vec x)const{return Vec(v[0]+x[0],v[1]+x[1],v[2]+x[2]);}};
B_GENERAL_HD inline Base length(Vec x){return SQRT(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);}
B_GENERAL_HD inline Vec normalize(Vec x){return x/length(x);}
B_GENERAL_HD inline Vec cross(Vec x,Vec y){return Vec(x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]);}
using Pair=Vector2<Base>;
struct Plan{Array<int32_t,2> requests,terms;Array<Vec,1> coefficients;Array<Pair,1> radial,polar,azimuth;int cubic,capacity;};
'''.replace('SQRT',sqrt)
    build=BUILD.replace('GEOMETRY_CUTS',PLANE_CUTS if geometry=='plane' else SPHERE_CUTS).replace('GEOMETRY_BOUNDS',PLANE_BOUNDS if geometry=='plane' else SPHERE_BOUNDS)
    def adapt(source):
        return source.replace('SCALAR',base).replace('SQRT',sqrt).replace('FMA',fma).replace('wp::address','address').replace('wp::array_store','array_store').replace('wp::abs','::fabs').replace('wp::normalize','normalize').replace('wp::length','length').replace('wp::cross','cross').replace('wp::cast_int','int')
    common+='B_GENERAL_HD inline void sample(Base lo,Base hi,Vec normal,Plan plan,Array<Vec,2> facets,int row,int index){\n'+adapt(COMMON+build)+'}\n'
    common+='B_GENERAL_HD inline Base integrate(Plan plan,Array<Vec,2> facets,int row,int column){\n'+adapt(COMMON+INTEGRATE)+'}\n'
    common+='''struct Args{Plan plan;const Base *lower,*upper,*supports;const Vec* normals;const int32_t* scales;Array<Vec,2> facets;Array<Base,2> work,values;
 B_GENERAL_HD void prepare(int64_t index)const{int row=index/plan.capacity,k=index%plan.capacity;sample(lower[row],upper[row],normals[row],plan,facets,row,k);}
 B_GENERAL_HD void reduce(int64_t index)const{int cols=plan.requests.shape[0],row=index/cols,col=index%cols;Base value=integrate(plan,facets,row,col),scale=1;int degree=scales[col];for(int k=0;k<(degree<0?-degree:degree);++k)scale*=supports[row];if(degree<0)scale=Base(1)/scale;*address(work,row,col)=value;*address(values,row,col)=value*scale;}
};
}
'''
    if 'wp::' in common:raise RuntimeError('Unexpected Warp ABI in shell source')
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    identity=hashlib.sha256((common+str(cuda)+repr((flags,gpu_flags))).encode()).hexdigest()[:16];name='warpsph_boundaries_shell_'+identity;ns='boundary_shell_'+identity;common=common.replace('boundary_general',ns)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'shell_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker='''template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Args arguments(at::TensorList t,int64_t cubic,int64_t capacity){using namespace NS;return {{view<int32_t,2>(t[0]),view<int32_t,2>(t[1]),view<Vec,1>(t[2]),view<Pair,1>(t[3]),view<Pair,1>(t[4]),view<Pair,1>(t[5]),int(cubic),int(capacity)},t[6].const_data_ptr<Base>(),t[7].const_data_ptr<Base>(),t[9].const_data_ptr<Base>(),reinterpret_cast<const Vec*>(t[8].data_ptr()),t[10].const_data_ptr<int32_t>(),view<Vec,2>(t[11]),view<Base,2>(t[12]),view<Base,2>(t[13])};}
'''
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "shell_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList,int64_t,int64_t);
#endif
static void launch(at::TensorList t,int64_t cubic,int64_t capacity){
 TORCH_CHECK(t.size()==14,"Invalid shell tensor count");auto device=t[0].device();
 for(int k=0;k<14;++k){bool integer=k==0||k==1||k==10;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid shell dtype/device/stride");}
 auto rows=t[6].numel(),cols=t[0].size(0);TORCH_CHECK(capacity==4*t[3].size(0)*t[4].size(0)*t[5].size(0)&&capacity>0,"Invalid shell capacity");
 TORCH_CHECK(t[0].dim()==2&&t[0].size(1)==6&&t[1].dim()==2&&t[1].size(1)==3&&t[2].numel()==3*t[1].size(0)&&t[3].size(1)==2&&t[4].size(1)==2&&t[5].size(1)==2&&t[7].numel()==rows&&t[8].numel()==3*rows&&t[9].numel()==rows&&t[10].numel()==cols&&t[11].numel()==9*rows*capacity&&t[12].dim()==2&&t[12].size(0)==rows&&t[12].size(1)==cols&&t[13].sizes()==t[12].sizes(),"Invalid shell shapes");
 if(!rows||!cols)return;
 if(device.is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,cubic,capacity);
#else
 TORCH_CHECK(false,"Native shell operators were built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=arguments(t,cubic,capacity);at::parallel_for(0,rows*capacity,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.prepare(i);});at::parallel_for(0,rows*cols,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});}
}
TORCH_LIBRARY(NAME,m){m.def("launch(Tensor[] tensors, int cubic, int capacity) -> ()",launch);}
'''
    gpu='''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "shell_generated.h"
'''+maker+'''
__global__ void prepare_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.prepare(i);}
__global__ void reduce_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.reduce(i);}
void NAME_cuda(at::TensorList t,int64_t cubic,int64_t capacity){const c10::cuda::CUDAGuard guard(t[0].device());auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());auto op=arguments(t,cubic,capacity);int64_t samples=t[6].numel()*capacity,outputs=t[12].numel();if(samples)prepare_kernel<<<(samples+127)/128,128,0,stream>>>(op,samples);reduce_kernel<<<(outputs+127)/128,128,0,stream>>>(op,outputs);C10_CUDA_KERNEL_LAUNCH_CHECK();}
'''
    def finish(text):return text.replace('NS',ns).replace('NAME',name).replace('DTYPE','at::kDouble' if precision=='float64' else 'at::kFloat')
    with _lock:
        for path,text in ((root/'shell_generated.h',common),(root/'shell.cpp',finish(wrapper)),(root/'shell.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'shell.cpp')]+([str(root/'shell.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
