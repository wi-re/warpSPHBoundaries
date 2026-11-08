"""Owned C++/CUDA count/scan/fill angular-panel preparation ABI."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge.panel_code import TOOLS,DISJOINT,SECTOR
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def panel_build(precision):
    if precision not in ('float32','float64'):raise ValueError('ordinary panel output precision required')
    base='float' if precision=='float32' else 'double'
    common=(Path(__file__).parent/'csrc'/'general_support.h').read_text()+'\n#include <atomic>\nnamespace boundary_general {using Base='+base+';using VecD=Vector3<double>;using Vec=Vector3<Base>;using Counts=Vector2<int64_t>;\n'
    common+='''template<class T> B_GENERAL_HD inline T minimum(T a,T b){return a<b?a:b;}
template<class T> B_GENERAL_HD inline T maximum(T a,T b){return a>b?a:b;}
B_GENERAL_HD inline void fail(int32_t* status,int32_t code){
#ifdef __CUDA_ARCH__
 atomicMax(status,code);
#else
 std::atomic_ref<int32_t> value(*status);int32_t old=value.load(std::memory_order_relaxed);while(old<code&&!value.compare_exchange_weak(old,code,std::memory_order_relaxed)){}
#endif
}
'''
    def adapt(source):return source.replace('wp::address','address').replace('wp::min','minimum').replace('wp::max','maximum').replace('wp::vec_t<2,int64_t>','Counts').replace('FB_REAL',base)
    disjoint=adapt(TOOLS+DISJOINT);sector=adapt(TOOLS+SECTOR)
    assert 'wp::' not in disjoint+sector
    common+='B_GENERAL_HD inline int disjoint(Array<VecD,2> facets,int start,VecD query,double h){\n'+disjoint+'}\n'
    common+='B_GENERAL_HD inline Counts sector(Array<VecD,2> facets,int start,VecD query,double h,int sector,int order,int cubic,Array<double,1> points,Array<double,1> gauss_weights,int write,int node_first,int cache_first,Array<double,2> info,Array<int32_t,2> flags){\n'+sector+'}\n'
    fields=[('facets','VecD',2),('starts','int32_t',1),('elements','int32_t',1),('queries','VecD',1),('supports','double',1),('skip','int32_t',1),('points','double',1),('gauss','double',1),('info','double',2),('flags','int32_t',2),('counts','int64_t',1),('cached','int64_t',1),('failure','int32_t',1),('offsets','int64_t',1),('cache_offsets','int64_t',1),('nodes','int32_t',1),('profile_offsets','int32_t',1),('tile_counts','int32_t',1),('tile_offsets','int32_t',1),('tile_rows','int32_t',1),('directions','Vec',1),('weights','Base',1),('radii','Base',1),('indices','int32_t',1),('kinds','int32_t',1)]
    common+='struct Args{'+''.join(f'Array<{typ},{rank}> {key};' for key,typ,rank in fields)+'int order,cubic;\n'
    common+='''B_GENERAL_HD void reject(int64_t row)const{*address(skip,row)=disjoint(facets,*address(starts,*address(elements,row)),*address(queries,row),*address(supports,row));}
 B_GENERAL_HD void count(int64_t branch)const{int row=branch/24;if(*address(skip,row)==0){auto size=sector(facets,*address(starts,*address(elements,row)),*address(queries,row),*address(supports,row),branch%24,order,cubic,points,gauss,0,0,0,info,flags);if(size[0]<0)fail(address(failure,0),1);*address(counts,branch+1)=maximum(size[0],int64_t(0));*address(cached,branch+1)=maximum(size[1],int64_t(0));}}
 B_GENERAL_HD void rows(int64_t row)const{*address(nodes,row)=int(*address(offsets,24*row));*address(profile_offsets,row)=int(*address(cache_offsets,24*row));if(row+1<nodes.shape[0]){int64_t size=*address(offsets,24*(row+1))-*address(offsets,24*row);if(size>2000000)fail(address(failure,0),3);*address(tile_counts,row+1)=(int(size)+255)/256;}}
 B_GENERAL_HD void fill(int64_t branch)const{int row=branch/24;if(*address(skip,row)==0){auto size=sector(facets,*address(starts,*address(elements,row)),*address(queries,row),*address(supports,row),branch%24,order,cubic,points,gauss,1,int(*address(offsets,branch)),int(*address(cache_offsets,branch)),info,flags);if(size[0]!=*address(offsets,branch+1)-*address(offsets,branch)||size[1]!=*address(cache_offsets,branch+1)-*address(cache_offsets,branch))fail(address(failure,0),2);}}
 B_GENERAL_HD void generate(int64_t node)const{int interval=node/order,j=node%order;
  if(*address(flags,interval,1)==2){double b=(*address(points,j)+double(1))/double(2);double x=*address(info,interval,0)+b*(*address(info,interval,3)),y=*address(info,interval,1)+b*(*address(info,interval,4)),z=*address(info,interval,2)+b*(*address(info,interval,5));double radius=sqrt(x*x+y*y+z*z);int index=*address(flags,interval,0)+j;Vec u={{Base(x/radius),Base(y/radius),Base(z/radius)}};*address(directions,node)=u;*address(weights,node)=Base((*address(info,interval,9))*(*address(gauss,j)));*address(radii,index)=Base(radius);*address(indices,node)=index;*address(kinds,index)=1;return;}
  double theta=*address(info,interval,6)+(*address(info,interval,7))*(*address(points,j)),sn=sin(theta),cs=cos(theta);
  Vec u={{Base((*address(info,interval,0))*cs+(*address(info,interval,3))*sn),Base((*address(info,interval,1))*cs+(*address(info,interval,4))*sn),Base((*address(info,interval,2))*cs+(*address(info,interval,5))*sn)}};*address(directions,node)=u;
  *address(weights,node)=Base(((*address(info,interval,9))*(*address(gauss,j)))*sn);bool outer=*address(flags,interval,1)!=0;int index=*address(flags,interval,0);if(!outer)index=index+j;*address(indices,node)=index;
  if(*address(flags,interval,2)!=0&&(!outer||j==0)){double radius=1.;if(!outer)radius=*address(info,interval,8)/cs;*address(radii,index)=Base(radius);*address(kinds,index)=0;}
 }
 B_GENERAL_HD void tiles(int64_t row)const{for(int tile=*address(tile_offsets,row);tile<*address(tile_offsets,row+1);++tile)*address(tile_rows,tile)=row;}
};
}
'''
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    identity=hashlib.sha256((common+str(cuda)+repr((flags,gpu_flags))).encode()).hexdigest()[:16];name='warpsph_boundaries_panels_'+identity;ns='boundary_panels_'+identity;common=common.replace('boundary_general',ns)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'panel_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker='''template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Args arguments(at::TensorList t,int64_t order,int64_t cubic){using namespace NS;return {'''+','.join(f'view<{typ},{rank}>(t[{j}])' for j,(_,typ,rank) in enumerate(fields))+''',int(order),int(cubic)};}
'''
    ints=[j for j,(_,typ,_) in enumerate(fields) if typ=='int32_t'];longs=[j for j,(_,typ,_) in enumerate(fields) if typ=='int64_t'];i32='||'.join('k=='+str(j) for j in ints);i64='||'.join('k=='+str(j) for j in longs)
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "panel_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList,int64_t,int64_t,int64_t);
#endif
static void run(at::TensorList t,int64_t mode,int64_t order,int64_t cubic){TORCH_CHECK(t.size()==25&&mode>=0&&mode<=4&&order>=8&&order<=64&&(cubic==0||cubic==1),"Invalid panel metadata");auto device=t[0].device();for(int k=0;k<25;++k){bool integer=I32,wide=I64;auto dtype=wide?at::kLong:(integer?at::kInt:(k>=20?DTYPE:at::kDouble));TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==dtype,"Invalid panel dtype/device/stride");}
 auto P=t[2].numel(),B=24*P;TORCH_CHECK(t[0].dim()==3&&t[0].size(1)==3&&t[0].size(2)==3&&t[3].dim()==2&&t[3].size(0)==P&&t[3].size(1)==3&&t[4].numel()==P&&t[5].numel()==P&&t[6].numel()==order&&t[7].numel()==order&&t[8].dim()==2&&t[8].size(1)==10&&t[9].dim()==2&&t[9].size(1)==3&&t[9].size(0)==t[8].size(0)&&t[10].numel()==B+1&&t[11].numel()==B+1&&t[12].numel()==1&&t[13].numel()==B+1&&t[14].numel()==B+1&&t[20].dim()==2&&t[20].size(1)==3&&t[21].numel()==t[20].size(0)&&t[23].numel()==t[21].numel()&&t[24].numel()==t[22].numel(),"Invalid panel shapes");
 if(mode>=1){TORCH_CHECK(t[15].numel()==P+1&&t[16].numel()==P+1&&t[17].numel()==P+1&&t[18].numel()==P+1,"Invalid panel row shapes");}
 if(mode>=2){TORCH_CHECK(t[21].numel()%order==0&&t[8].size(0)==t[21].numel()/order,"Invalid panel interval shapes");}
 if(device.is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,mode,order,cubic);
#else
 TORCH_CHECK(false,"Native panel preparation built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=arguments(t,order,cubic);auto loop=[&](int64_t n,auto fn){at::parallel_for(0,n,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)fn(i);});};if(mode==0){loop(P,[&](int64_t i){op.reject(i);});loop(B,[&](int64_t i){op.count(i);});}else if(mode==1)loop(P+1,[&](int64_t i){op.rows(i);});else if(mode==2)loop(B,[&](int64_t i){op.fill(i);});else if(mode==3)loop(t[21].numel(),[&](int64_t i){op.generate(i);});else loop(P,[&](int64_t i){op.tiles(i);});}
}
TORCH_LIBRARY(NAME,m){m.def("run(Tensor[] tensors, int mode, int order, int cubic) -> ()",run);}
'''
    gpu='''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "panel_generated.h"
'''+maker+'''
__global__ void panel_kernel(NS::Args op,int mode,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n){if(mode==0)op.reject(i);else if(mode==1)op.count(i);else if(mode==2)op.rows(i);else if(mode==3)op.fill(i);else if(mode==4)op.generate(i);else op.tiles(i);}}
void NAME_cuda(at::TensorList t,int64_t mode,int64_t order,int64_t cubic){const c10::cuda::CUDAGuard guard(t[0].device());auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());auto op=arguments(t,order,cubic);auto P=t[2].numel();if(mode==0){if(P)panel_kernel<<<(P+127)/128,128,0,stream>>>(op,0,P);auto B=24*P;if(B)panel_kernel<<<(B+127)/128,128,0,stream>>>(op,1,B);}else{int kernel=mode==1?2:(mode==2?3:(mode==3?4:5));auto n=mode==1?P+1:(mode==2?24*P:(mode==3?t[21].numel():P));if(n)panel_kernel<<<(n+127)/128,128,0,stream>>>(op,kernel,n);}C10_CUDA_KERNEL_LAUNCH_CHECK();}
'''
    def finish(text):return text.replace('NS',ns).replace('NAME',name).replace('DTYPE','at::kFloat' if precision=='float32' else 'at::kDouble').replace('I32',i32).replace('I64',i64)
    with _lock:
        for path,text in ((root/'panel_generated.h',common),(root/'panel.cpp',finish(wrapper)),(root/'panel.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'panel.cpp')]+([str(root/'panel.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
