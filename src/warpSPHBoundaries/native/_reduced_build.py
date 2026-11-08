"""Native plane/sphere/circle/cylinder expression adapter and owned ABI."""
from functools import lru_cache
import hashlib,os
from pathlib import Path
from threading import Lock
import torch
from ..fluxbridge._radial_code import arithmetic,ELEMENT as RADIAL
from ..fluxbridge._disk_code import definitions,ELEMENT as DISK
from ..fluxbridge._round_code import ELEMENT as ROUND
from ._compiler import host_flags

_lock=Lock()

@lru_cache(None)
def reduced_build(mode,precision,solid='inside'):
    if precision not in ('float64','float32','float32_compensated'):raise ValueError('unknown precision')
    if mode not in ('radial','circle','cylinder','disk'):raise ValueError('unknown reduced geometry')
    if solid not in ('inside','outside') or (solid=='outside' and mode in ('radial','disk')):raise ValueError('unsupported reduced solid')
    base='double' if precision=='float64' else 'float';radial=mode=='radial';cylinder=mode=='cylinder'
    source=(arithmetic(precision)+RADIAL.replace('FB_BETA_EARLY_EXIT','1' if precision=='float32' else '0')) if radial else definitions(precision)+(DISK if mode=='disk' else ROUND.replace('CYLINDER',str(int(cylinder))).replace('OUTSIDE',str(int(solid=='outside'))).replace('FINE',str(int(precision=='float64'))))
    source=source.replace('CUDA_CALLABLE','B_GENERAL_HD B_GENERAL_INLINE').replace('wp::address','address').replace('wp::load','native_load').replace('wp::store','native_store').replace('wp::vec2f','Pair').replace('wp::vec3f','Vec3')
    if 'wp::' in source:raise RuntimeError('Unexpected Warp ABI in reduced source')
    fields=[('powers','int32_t',1),('radial_powers','int32_t',1),('profiles','int32_t',1),('bounds','Pair',1),('coefficients','Pair',1)] if radial else [('bounds','Pair',1),('coefficients','Pair',3),('lengths','int32_t',2),('offsets','Pair',2),('constants','Pair',1),('nodes','Pair',1),('weights','Pair',1)]
    support=Path(__file__).parent/'csrc'/'general_support.h'
    common=support.read_text()+f'\nnamespace boundary_general {{using Base={base};using Pair=Vector2<Base>;using Vec3=Vector3<Base>;\n'
    common+='template<class T> B_GENERAL_HD B_GENERAL_INLINE T native_load(T* p){return *p;}\ntemplate<class T> B_GENERAL_HD B_GENERAL_INLINE void native_store(T* p,T v){*p=v;}\n'
    common+='struct Plan{'+''.join(f'Array<{t},{rank}> {name};' for name,t,rank in fields)+'};\n'
    common+='B_GENERAL_HD inline void element(Base distance,Base radius,Base h,int kind,Plan plan,Array<Base,2> work,int64_t row){\n'+source+'}\n'
    common+="""struct Args {
 const Base *distances,*radii,*supports,*normals,*axes;const int32_t *requests;Array<Base,2> work,out;Plan plan;int kind;int64_t columns;
 B_GENERAL_HD void operator()(int64_t row)const {
  element(distances[row],radii[row],supports[row],kind,plan,work,row);
  for(int64_t col=0;col<columns;++col){const int32_t* req=requests+4*col;int degree=req[0],i=req[1],j=req[2],order=req[3];Base value=0;
   if(degree==0&&order==0)value=*address(work,row,0);
   else if(degree==1&&order==0)value=(*address(work,row,1))*normals[row*3+i];
   else if(degree==0&&order==1)value=(*address(work,row,4))*normals[row*3+i];
   else{int tangent=2,radial=3;if(order==1){tangent=5;radial=6;}else if(order==2){tangent=7;radial=8;}
    Base t=*address(work,row,tangent);value=((*address(work,row,radial))-t)*normals[row*3+i]*normals[row*3+j];if(i==j)value+=t;
    if(CYLINDER){Base axial=*address(work,row,9);if(order==1)axial=*address(work,row,0);else if(order==2)axial=Base(0);value+=(axial-t)*axes[row*3+i]*axes[row*3+j];}
   }*address(out,row,col)=value;
  }
 }
};
}
""".replace('CYLINDER',str(int(cylinder)))
    requested=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if requested not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if requested=='auto' else requested=='cuda';flags=list(host_flags());cuda_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    identity=hashlib.sha256((common+str(cuda)+repr((flags,cuda_flags))).encode()).hexdigest()[:16];name='warpsph_boundaries_reduced_'+identity;unique='boundary_reduced_'+identity
    common=common.replace('boundary_general',unique)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'reduced_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker="""template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Args arguments(at::TensorList t,int64_t kind){using namespace NS;Plan plan;
"""
    maker+=''.join(f'plan.{field}=view<{t},{rank}>(t[{8+k}]);\n' for k,(field,t,rank) in enumerate(fields))
    maker+='return {t[0].const_data_ptr<Base>(),t[1].const_data_ptr<Base>(),t[2].const_data_ptr<Base>(),t[3].const_data_ptr<Base>(),t[4].const_data_ptr<Base>(),t[7].const_data_ptr<int32_t>(),view<Base,2>(t[5]),view<Base,2>(t[6]),plan,int(kind),t[6].size(1)};}\n'
    dtype='at::kDouble' if precision=='float64' else 'at::kFloat';integer_indices=[7]+[8+k for k,(_,t,_) in enumerate(fields) if t=='int32_t']
    check_integer='||'.join(f'k=={k}' for k in integer_indices)
    wrapper="""#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "reduced_generated.h"
"""+maker+"""
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList,int64_t);
#endif
static void launch(at::TensorList t,int64_t kind){
 TORCH_CHECK(t.size()==COUNT,"Invalid reduced batch metadata");auto device=t[0].device();
 for(int k=0;k<COUNT;++k){bool integer=INTEGER;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid reduced dtype/device/stride");}
 auto N=t[0].numel(),C=t[6].size(1);TORCH_CHECK(t[1].numel()==N&&t[2].numel()==N&&t[3].numel()==3*N&&t[4].numel()==3*N&&t[5].dim()==2&&t[5].size(0)==N&&t[5].size(1)==WIDTH&&t[6].dim()==2&&t[6].size(0)==N&&t[7].dim()==2&&t[7].size(0)==C&&t[7].size(1)==4,"Invalid reduced shapes");
 if(!N||!C)return;
 if(device.is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,kind);
#else
 TORCH_CHECK(false,"Native reduced operators were built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=arguments(t,kind);at::parallel_for(0,N,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op(i);});}
}
TORCH_LIBRARY(NAME,m){m.def("launch(Tensor[] tensors, int kind) -> ()",launch);}
"""
    gpu="""#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "reduced_generated.h"
"""+maker+"""
__global__ void reduced_kernel(NS::Args op,int64_t N){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<N)op(i);}
void NAME_cuda(at::TensorList t,int64_t kind){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[0].numel();reduced_kernel<<<(N+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(arguments(t,kind),N);C10_CUDA_KERNEL_LAUNCH_CHECK();}
"""
    def finish(text):return text.replace('NS',unique).replace('NAME',name).replace('COUNT',str(8+len(fields))).replace('INTEGER',check_integer).replace('DTYPE',dtype).replace('WIDTH','9' if mode in ('radial','disk') else '10')
    with _lock:
        for path,text in ((root/'reduced_generated.h',common),(root/'reduced.cpp',finish(wrapper)),(root/'reduced.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'reduced.cpp')]+([str(root/'reduced.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=cuda_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name),tuple(name for name,_,_ in fields)
