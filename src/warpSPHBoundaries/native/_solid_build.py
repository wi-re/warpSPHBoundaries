'Compile one fixed qualified solid profile without a Warp runtime.'
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from threading import Lock
import torch
from ..fluxbridge.solid_plan import solid_source
from ._compiler import host_flags

_lock=Lock()

@lru_cache(maxsize=None)
def solid_build(dimension,kernel,precision,bundle,conditioning):
    source=solid_source(dimension,kernel,precision,bundle,conditioning)
    # Adapt only the generated array accessor ABI. All mathematical expressions
    # and protected elementary functions are the reference generator's output.
    source=source.replace('#define LD(...) (*wp::address(__VA_ARGS__))', '#define LD(...) native_at(__VA_ARGS__)')
    # NVCC does not inherit execution qualifiers for a local class's members.
    source=source.replace('\n FB_PAIR_INLINE ', '\n B_SOLID_HD FB_PAIR_INLINE ')
    source=source.replace('#define FB_PAIR_INLINE inline', '#define FB_PAIR_INLINE inline __attribute__((always_inline))')
    if 'wp::' in source:raise RuntimeError('Unexpected Warp ABI in solid source')
    base='float' if precision=='float32' else 'double'
    common='#include "solid_support.h"\nnamespace boundary_solid {\n'
    common+=f'B_SOLID_HD inline {base} element(Vector3<{base}> x,{base} h,int64_t tet,Matrix<{base}> output,int64_t row,Geometry<{base}> g){{\n'+source+'}\n'
    common+=f'''B_SOLID_HD inline void pair(int64_t i,const {base}* x,const {base}* h,const int64_t* ids,int64_t count,const {base}* data,const {base}* low,const int32_t* edges,{base}* out,int64_t width){{
 Geometry<{base}> g{{{{data,width}},{{low,width}},edges}};
 element(Vector3<{base}>{{x[3*i],x[3*i+1],x[3*i+2]}},h[i],ids[i],Matrix<{base}>{{out,count}},i,g);
}}
B_SOLID_HD inline void indexed(int64_t i,const double* x,const double* h,const int64_t* query,const int64_t* ids,const double* shifts,const int64_t* offsets,int64_t queries,const int32_t* status,int64_t capacity,const {base}* data,const {base}* low,const int32_t* edges,{base}* out,int64_t width){{
 if(*status || i>=offsets[queries])return;
 int64_t qi=query[i];
 element(Vector3<{base}>{{{base}(x[3*qi]-shifts[3*i]),{base}(x[3*qi+1]-shifts[3*i+1]),{base}(x[3*qi+2]-shifts[3*i+2])}},{base}(h[qi]),ids[i],Matrix<{base}>{{out,capacity}},i,Geometry<{base}>{{{{data,width}},{{low,width}},edges}});
}}
}} // namespace boundary_solid
'''
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda'
    support=Path(__file__).parent/'csrc'/'solid_support.h'
    # Match the reference solid factory's fuse_fp=True policy. Generic edge,
    # lookup and search families retain strict unfused arithmetic.
    cpu_flags=tuple('-ffp-contract=fast' if x=='-ffp-contract=off' else x for x in host_flags())
    cuda_flags=['-O2','--fmad=true','--diag-error=20011,20014']
    key=hashlib.sha256((common+support.read_text()+str(cuda)+repr((cpu_flags,cuda_flags))+'cpu-pointer-hoist-v1').encode()).hexdigest()[:16]
    name='warpsph_boundaries_solid_'+key
    from torch.utils.cpp_extension import load, get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'solid_sources'/key
    root.mkdir(parents=True,exist_ok=True)
    head=root/'solid_generated.h'
    cpu=root/'solid.cpp'; gpu=root/'solid.cu'
    dtype='at::kFloat' if precision=='float32' else 'at::kDouble'
    wrapper=f'''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "solid_generated.h"
#ifdef WITH_CUDA
void launch_solid_cuda(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,at::Tensor&);
#endif
at::Tensor evaluate(const at::Tensor& x,const at::Tensor& h,const at::Tensor& ids,const at::Tensor& data,const at::Tensor& low,const at::Tensor& edges,int64_t channels){{
 TORCH_CHECK(x.dim()==2&&x.size(1)==3&&h.dim()==1&&h.numel()==x.size(0)&&ids.dim()==1&&ids.numel()==x.size(0),"Invalid pair geometry shape");
 TORCH_CHECK(data.dim()==3&&data.size(1)=={9 if dimension==2 else 26}&&data.size(2)==3&&low.sizes()==data.sizes()&&edges.dim()==2&&edges.size(1)==4&&edges.size(0)=={3 if dimension==2 else 6},"Invalid static geometry shape");
 TORCH_CHECK(channels==CHANNELS,"Invalid output channels");
 for(const auto& t:{{x,h,data,low}})TORCH_CHECK(t.scalar_type()=={dtype}&&t.device()==x.device()&&t.is_contiguous(),"Invalid geometry dtype/device/stride");
 TORCH_CHECK(ids.scalar_type()==at::kLong&&edges.scalar_type()==at::kInt&&ids.device()==x.device()&&edges.device()==x.device()&&ids.is_contiguous()&&edges.is_contiguous(),"Invalid topology");
 auto out=at::empty({{channels,x.size(0)}},x.options());if(!x.size(0))return out;
 if(x.is_cuda()){{
#ifdef WITH_CUDA
  launch_solid_cuda(x,h,ids,data,low,edges,out);
#else
  TORCH_CHECK(false,"Native solid was built for CPU only");
#endif
 }}else{{TORCH_CHECK(x.device().is_cpu(),"Expected CPU/CUDA");at::parallel_for(0,x.size(0),32,[&](int64_t lo,int64_t hi){{for(int64_t i=lo;i<hi;++i)boundary_solid::pair(i,x.const_data_ptr<{base}>(),h.const_data_ptr<{base}>(),ids.const_data_ptr<int64_t>(),x.size(0),data.const_data_ptr<{base}>(),low.const_data_ptr<{base}>(),edges.const_data_ptr<int32_t>(),out.mutable_data_ptr<{base}>(),data.size(1));}});}}
 return out;
}}
#ifdef WITH_CUDA
void launch_workspace_cuda(at::TensorList,at::Tensor&);
#endif
void evaluate_workspace(at::TensorList t,at::Tensor out){{
 TORCH_CHECK(t.size()==10&&out.dim()==2&&out.size(0)==CHANNELS&&out.scalar_type()=={dtype}&&out.is_contiguous(),"Invalid solid workspace output");
 TORCH_CHECK(t[0].dim()==2&&t[0].size(1)==3&&t[1].numel()==t[0].size(0)&&t[2].numel()==out.size(1)&&t[3].numel()==out.size(1)&&t[4].dim()==2&&t[4].size(0)==out.size(1)&&t[4].size(1)==3&&t[5].numel()==t[0].size(0)+1&&t[6].numel()==1,"Invalid solid workspace inputs");
 for(int k=0;k<10;++k){{auto want=k==2||k==3||k==5?at::kLong:k==6||k==9?at::kInt:k==0||k==1||k==4?at::kDouble:{dtype};TORCH_CHECK(t[k].scalar_type()==want&&t[k].device()==out.device()&&t[k].is_contiguous(),"Invalid solid workspace dtype/device/stride");}}
 if(out.is_cuda()){{
#ifdef WITH_CUDA
 if(out.size(1))launch_workspace_cuda(t,out);
#else
 TORCH_CHECK(false,"Native solid was built for CPU only");
#endif
 }}else{{at::parallel_for(0,out.size(1),32,[&](int64_t lo,int64_t hi){{for(auto i=lo;i<hi;++i)boundary_solid::indexed(i,t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<int64_t>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<int64_t>(),t[0].size(0),t[6].const_data_ptr<int32_t>(),out.size(1),t[7].const_data_ptr<{base}>(),t[8].const_data_ptr<{base}>(),t[9].const_data_ptr<int32_t>(),out.mutable_data_ptr<{base}>(),t[7].size(1));}});}}
}}
TORCH_LIBRARY({name},m){{m.def("evaluate(Tensor positions, Tensor supports, Tensor indices, Tensor data, Tensor low, Tensor edges, int channels) -> Tensor",evaluate);m.def("evaluate_workspace(Tensor[] inputs, Tensor(a!) out) -> ()",evaluate_workspace);}}
'''
    # Fetch checked Tensor pointers once, outside all pair iterations.
    # The generated element/indexed arithmetic and traversal are untouched.
    old='at::parallel_for(0,x.size(0),32,[&](int64_t lo,int64_t hi){for(int64_t i=lo;i<hi;++i)boundary_solid::pair(i,x.const_data_ptr<BASE>(),h.const_data_ptr<BASE>(),ids.const_data_ptr<int64_t>(),x.size(0),data.const_data_ptr<BASE>(),low.const_data_ptr<BASE>(),edges.const_data_ptr<int32_t>(),out.mutable_data_ptr<BASE>(),data.size(1));});'.replace('BASE',base)
    new='auto xp=x.const_data_ptr<BASE>(),hp=h.const_data_ptr<BASE>(),dp=data.const_data_ptr<BASE>(),lp=low.const_data_ptr<BASE>();auto ip=ids.const_data_ptr<int64_t>();auto ep=edges.const_data_ptr<int32_t>();auto op=out.mutable_data_ptr<BASE>();auto count=x.size(0),width=data.size(1);at::parallel_for(0,count,32,[&](int64_t lo,int64_t hi){for(int64_t i=lo;i<hi;++i)boundary_solid::pair(i,xp,hp,ip,count,dp,lp,ep,op,width);});'.replace('BASE',base)
    if old not in wrapper:raise RuntimeError('Solid pair wrapper changed')
    wrapper=wrapper.replace(old,new,1)
    old='at::parallel_for(0,out.size(1),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)boundary_solid::indexed(i,t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<int64_t>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<int64_t>(),t[0].size(0),t[6].const_data_ptr<int32_t>(),out.size(1),t[7].const_data_ptr<BASE>(),t[8].const_data_ptr<BASE>(),t[9].const_data_ptr<int32_t>(),out.mutable_data_ptr<BASE>(),t[7].size(1));});'.replace('BASE',base)
    new='auto xp=t[0].const_data_ptr<double>(),hp=t[1].const_data_ptr<double>(),sp=t[4].const_data_ptr<double>();auto qp=t[2].const_data_ptr<int64_t>(),ip=t[3].const_data_ptr<int64_t>(),offsets=t[5].const_data_ptr<int64_t>();auto status=t[6].const_data_ptr<int32_t>(),edges=t[9].const_data_ptr<int32_t>();auto data=t[7].const_data_ptr<BASE>(),low=t[8].const_data_ptr<BASE>();auto op=out.mutable_data_ptr<BASE>();auto count=t[0].size(0),capacity=out.size(1),width=t[7].size(1);at::parallel_for(0,capacity,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)boundary_solid::indexed(i,xp,hp,qp,ip,sp,offsets,count,status,capacity,data,low,edges,op,width);});'.replace('BASE',base)
    if old not in wrapper:raise RuntimeError('Solid indexed wrapper changed')
    wrapper=wrapper.replace(old,new,1)
    from .solid import labels
    wrapper=wrapper.replace('CHANNELS',str(len(labels(dimension,bundle))))
    cu=f'''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "solid_generated.h"
__global__ void solid_kernel(const {base}* x,const {base}* h,const int64_t* ids,int64_t n,const {base}* data,const {base}* low,const int32_t* edges,{base}* out,int64_t width){{int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)boundary_solid::pair(i,x,h,ids,n,data,low,edges,out,width);}}
void launch_solid_cuda(const at::Tensor& x,const at::Tensor& h,const at::Tensor& ids,const at::Tensor& data,const at::Tensor& low,const at::Tensor& edges,at::Tensor& out){{const c10::cuda::CUDAGuard guard(x.device());solid_kernel<<<(x.size(0)+127)/128,128,0,at::cuda::getCurrentCUDAStream(x.get_device())>>>(x.const_data_ptr<{base}>(),h.const_data_ptr<{base}>(),ids.const_data_ptr<int64_t>(),x.size(0),data.const_data_ptr<{base}>(),low.const_data_ptr<{base}>(),edges.const_data_ptr<int32_t>(),out.mutable_data_ptr<{base}>(),data.size(1));C10_CUDA_KERNEL_LAUNCH_CHECK();}}
__global__ void workspace_kernel(const double* x,const double* h,const int64_t* query,const int64_t* ids,const double* shift,const int64_t* offsets,int64_t n,const int32_t* status,int64_t capacity,const {base}* data,const {base}* low,const int32_t* edges,{base}* out,int64_t width){{int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<capacity)boundary_solid::indexed(i,x,h,query,ids,shift,offsets,n,status,capacity,data,low,edges,out,width);}}
void launch_workspace_cuda(at::TensorList t,at::Tensor& out){{const c10::cuda::CUDAGuard guard(out.device());workspace_kernel<<<(out.size(1)+127)/128,128,0,at::cuda::getCurrentCUDAStream(out.get_device())>>>(t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<int64_t>(),t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<int64_t>(),t[0].size(0),t[6].const_data_ptr<int32_t>(),out.size(1),t[7].const_data_ptr<{base}>(),t[8].const_data_ptr<{base}>(),t[9].const_data_ptr<int32_t>(),out.mutable_data_ptr<{base}>(),t[7].size(1));C10_CUDA_KERNEL_LAUNCH_CHECK();}}
'''
    with _lock:
        for path,text in ((head,common),(cpu,wrapper),(gpu,cu)):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(cpu)]+([str(gpu)] if cuda else []),extra_include_paths=[str(support.parent)],extra_cflags=list(cpu_flags)+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=cuda_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
