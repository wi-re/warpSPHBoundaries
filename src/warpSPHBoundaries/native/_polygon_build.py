"""Fixed compact-edge flux plus bounded exact-segment CSR, CPU/CUDA."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge import _solid_code
from ..fluxbridge.solid_plan import _condition_source
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def polygon_build(kernel,precision,bundle,derivatives=False,activity=False,cover_mode='area',topology_precision=None):
    topology_precision=precision if topology_precision is None else topology_precision
    if (precision,topology_precision) not in (('float32','float32'),('float32','float64'),('float64','float64')):
        raise ValueError('Expected matching precisions or FP64 topology with FP32 execution')
    mixed=precision!=topology_precision
    base='float' if precision=='float32' else 'double';dtype='at::kFloat' if precision=='float32' else 'at::kDouble'
    conditioning='protected' if precision=='float32' else 'raw'
    source=_condition_source(_solid_code.triangle(kernel,bundle,precision,compact_edge=True,derivatives=derivatives,activity=activity,cover_mode=cover_mode),conditioning)
    source=source.replace('#define LD(...) (*wp::address(__VA_ARGS__))','#define LD(...) native_at(__VA_ARGS__)').replace('\n FB_PAIR_INLINE ','\n B_SOLID_HD FB_PAIR_INLINE ').replace('#define FB_PAIR_INLINE inline','#define FB_PAIR_INLINE inline __attribute__((always_inline))')
    if activity:
        # Guard metadata only: export the raw protected flux before the ordinary
        # output cast/scaling. Pair's scalar conversion would narrow hi+lo first.
        source=source.replace('FB_RAW_LAPLACIAN','(double(lap.hi)+double(lap.lo))' if precision=='float32' else 'double(lap)')
    if 'wp::' in source:raise RuntimeError('Unexpected Warp ABI')
    support=Path(__file__).parent/'csrc'
    common='#include "polygon.h"\nnamespace boundary_polygon {\n'
    common+=f'B_SOLID_HD inline {base} element(Vector3<{base}> x,{base} h,int64_t tet,int side,int unsplit,Matrix<{base}> output,int64_t row,Geometry<{base}> g){{\n'+source+'}\n'
    common+=f'''B_SOLID_HD inline void evaluate(int64_t i,Args<{base}> a){{if(*a.status||i>=a.offsets[a.n])return;int64_t qi=a.query[i],e=a.edges[i];const double *p=a.x+3*qi,*v=a.endpoints+6*e;double ax=(v[0]-p[0])/a.h[qi],ay=(v[1]-p[1])/a.h[qi],bx=(v[3]-p[0])/a.h[qi],by=(v[4]-p[1])/a.h[qi];double c=cross(ax,ay,bx,by);int side=c>0.?1:c<0.?-1:0;element(Vector3<{base}>{{{base}(p[0]),{base}(p[1]),{base}(p[2])}},{base}(a.h[qi]),e,side,a.contained[qi],Matrix<{base}>{{a.pairs,a.k}},i,Geometry<{base}>{{{{a.data,4}},{{a.low,4}},nullptr}});}}
}}
'''
    if derivatives:
        common=common[:-2]+f'''B_SOLID_HD inline void assemble_products(int64_t i,Args<{base}> a){{int64_t c=i/a.n,q=i%a.n;double total=0.;if(!*a.status)for(auto j=a.offsets[q];j<a.offsets[q+1];++j)total+=double(a.pairs[c*a.k+j]);a.aggregate[i]={base}(total);}}\n}}\n'''
    if activity:
        common=common.replace('Matrix<'+base+'> output,int64_t row','Matrix<'+base+'> output,Matrix<double> activity,int64_t row')
        common=common.replace('evaluate(int64_t i,Args<'+base+'> a)', 'evaluate(int64_t i,Args<'+base+'> a,double *activity)')
        common=common.replace('Matrix<'+base+'>{a.pairs,a.k},i,', 'Matrix<'+base+'>{a.pairs,a.k},Matrix<double>{activity,a.k},i,')
        common=common[:-2]+f'''B_SOLID_HD inline void assemble_activity(int64_t i,Args<{base}> a,const double *pairs,double *out){{if(i>=a.n)return;double total=0.;if(!*a.status)for(auto j=a.offsets[i];j<a.offsets[i+1];++j)total+=pairs[j];out[i]=total;}}\n}}\n'''
    if mixed:
        # Keep the integral source, pair outputs and all arithmetic templates
        # FP32. Only topology ingress and the existing FP64 row sum are wider.
        if derivatives:
            common=common.replace(f'assemble_products(int64_t i,Args<{base}> a)',f'assemble_products(int64_t i,Args<{base}> a,double *out)')
            common=common.replace(f'a.aggregate[i]={base}(total);','out[i]=total;')
        else:
            common=common[:-2]+'''B_SOLID_HD inline void assemble_wide(int64_t i,Args<float> a,double *out){int64_t channel=i/a.n,qi=i%a.n;double total=0.;if(!*a.status){double correction=a.contained[qi]?a.background:a.indicator[qi];if(channel==0||((a.channels>3)&&(channel==3||channel==5)))total=correction;for(auto j=a.offsets[qi];j<a.offsets[qi+1];++j)total+=double(a.pairs[channel*a.k+j]);}out[i]=total;}
}\n'''
        # A wider topology input is not permission to evaluate unrepresentable
        # FP32 coordinates/supports. Fail through the ordinary device status.
        common=common[:-2]+'''B_SOLID_HD inline void count_mixed(int64_t i,Args<float> a){if(!std::isfinite(float(a.x[3*i]))||!std::isfinite(float(a.x[3*i+1]))||!std::isfinite(float(a.h[i]))||float(a.h[i])<=0.f){a.counts[i]=0;boundary_native::search_error(a.status,4);return;}a.count(i);}
}\n'''
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    key=hashlib.sha256((common+(support/'polygon.h').read_text()+(support/'solid_support.h').read_text()+(support/'search.h').read_text()+repr((flags,gpu_flags,cuda))).encode()).hexdigest()[:16];name='warpsph_boundaries_polygon_'+key
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'polygon_sources'/key;root.mkdir(parents=True,exist_ok=True)
    maker=f'''static boundary_polygon::Args<{base}> arguments(at::TensorList t,int64_t cells,double background){{return {{
 t[0].const_data_ptr<double>(),t[1].const_data_ptr<double>(),t[5].const_data_ptr<double>(),t[6].const_data_ptr<double>(),t[7].const_data_ptr<double>(),t[9].const_data_ptr<double>(),t[19].const_data_ptr<double>(),t[2].const_data_ptr<float>(),
 t[3].const_data_ptr<int64_t>(),t[4].const_data_ptr<int64_t>(),t[8].const_data_ptr<int32_t>(),t[10].const_data_ptr<int32_t>(),t[11].const_data_ptr<int32_t>(),
 t[12].mutable_data_ptr<int64_t>(),t[13].mutable_data_ptr<int64_t>(),t[14].mutable_data_ptr<int64_t>(),t[15].mutable_data_ptr<int64_t>(),t[16].mutable_data_ptr<double>(),t[17].mutable_data_ptr<int32_t>(),t[18].mutable_data_ptr<int32_t>(),
 t[20].const_data_ptr<{base}>(),t[21].const_data_ptr<{base}>(),t[22].mutable_data_ptr<{base}>(),t[23].mutable_data_ptr<{base}>(),t[0].size(0),t[14].numel(),t[2].size(0),t[23].size(0),int(cells),background}};}}
'''
    from .solid import labels
    channels=(18 if derivatives is True else 12 if derivatives=='extras' else 3) if derivatives else len(labels(2,bundle))
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "polygon_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_cuda(at::TensorList,int64_t,int64_t,double,bool);
#endif
void run(at::TensorList t,int64_t mode,int64_t cells,double background,bool supplied){
 TORCH_CHECK(t.size()==24&&mode>=0&&mode<=4&&cells>=1&&cells<=512&&(background==0.||background==1.),"Invalid polygon metadata");auto d=t[0].device();
 for(int j=0;j<24;++j){auto dtype=j==2?at::kFloat:(j==3||j==4||j==12||j==13||j==14||j==15?at::kLong:(j==8||j==10||j==11||j==17||j==18?at::kInt:(j>=20?DTYPE:at::kDouble)));TORCH_CHECK(t[j].scalar_type()==dtype&&t[j].device()==d&&t[j].is_contiguous(),"Invalid polygon dtype/device/stride");}
 int64_t n=t[0].size(0),k=t[14].numel(),e=t[6].size(0);TORCH_CHECK(t[0].dim()==2&&t[0].size(1)==3&&t[1].numel()==n&&t[2].dim()==3&&t[2].size(1)==2&&t[2].size(2)==3&&t[3].dim()==2&&t[3].size(0)==t[2].size(0)&&t[3].size(1)==4&&t[4].numel()==e&&t[5].dim()==2&&t[5].size(0)==2*e&&t[5].size(1)==3&&t[6].dim()==2&&t[6].size(1)==2&&t[7].numel()==9&&t[8].numel()==cells*cells&&t[9].numel()==cells*cells&&t[10].numel()==cells+1&&t[12].numel()==n&&t[13].numel()==n+1&&t[15].numel()==k&&t[16].numel()==n&&t[17].numel()==n&&t[18].numel()==1&&t[19].numel()==n&&t[20].dim()==3&&t[20].size(0)==e&&t[20].size(1)==4&&t[20].size(2)==3&&t[21].sizes()==t[20].sizes()&&t[22].dim()==2&&t[22].size(0)==CHANNELS&&(t[22].size(1)==k||(mode<=2&&t[22].size(1)==0))&&t[23].dim()==2&&t[23].size(0)==CHANNELS&&t[23].size(1)==n,"Invalid polygon shapes");
 if(d.is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,mode,cells,background,supplied);
#else
 TORCH_CHECK(false,"Native polygon built for CPU only");
#endif
 }else{TORCH_CHECK(d.is_cpu(),"Expected CPU/CUDA");auto a=arguments(t,cells,background);int64_t count=mode==3?k:mode==4?t[23].numel():n;at::parallel_for(0,count,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i){if(mode==0)a.count(i);else if(mode==1)a.fill(i);else if(mode==2)a.classify(i,supplied);else if(mode==3)boundary_polygon::evaluate(i,a);else a.assemble(i);}});}
}
TORCH_LIBRARY(NAME,m){m.def("run(Tensor[] tensors, int mode, int cells, float background, bool supplied) -> ()",run);}
'''
    gpu=f'''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "polygon_generated.h"
'''+maker+f'''
__global__ void polygon_kernel(boundary_polygon::Args<{base}> a,int mode,int64_t count,bool supplied){{int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count){{if(mode==0)a.count(i);else if(mode==1)a.fill(i);else if(mode==2)a.classify(i,supplied);else if(mode==3)boundary_polygon::evaluate(i,a);else a.assemble(i);}}}}
void NAME_cuda(at::TensorList t,int64_t mode,int64_t cells,double background,bool supplied){{const c10::cuda::CUDAGuard guard(t[0].device());auto a=arguments(t,cells,background);int64_t count=mode==3?a.k:mode==4?t[23].numel():a.n;if(count)polygon_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(a,mode,count,supplied);C10_CUDA_KERNEL_LAUNCH_CHECK();}}
'''
    if derivatives:
        wrapper=wrapper.replace('a.assemble(i)', 'boundary_polygon::assemble_products(i,a)')
        gpu=gpu.replace('a.assemble(i)', 'boundary_polygon::assemble_products(i,a)')
    if activity:
        wrapper=wrapper.replace('t.size()==24','t.size()==26').replace('j<24','j<26').replace('j>=20?DTYPE','j>=20&&j<24?DTYPE')
        wrapper=wrapper.replace(' if(d.is_cuda()){',' TORCH_CHECK(t[24].dim()==1&&(t[24].numel()==k||(mode<=2&&t[24].numel()==0))&&t[25].dim()==1&&t[25].numel()==n,"Invalid polygon activity shapes");\n if(d.is_cuda()){')
        wrapper=wrapper.replace('boundary_polygon::evaluate(i,a)', 'boundary_polygon::evaluate(i,a,t[24].mutable_data_ptr<double>())')
        wrapper=wrapper.replace('else a.assemble(i);','else {a.assemble(i);boundary_polygon::assemble_activity(i,a,t[24].const_data_ptr<double>(),t[25].mutable_data_ptr<double>());}')
        gpu=gpu.replace('int64_t count,bool supplied)', 'int64_t count,bool supplied,double *activityPairs,double *activityOut)')
        gpu=gpu.replace('boundary_polygon::evaluate(i,a)', 'boundary_polygon::evaluate(i,a,activityPairs)')
        gpu=gpu.replace('else a.assemble(i);','else {a.assemble(i);boundary_polygon::assemble_activity(i,a,activityPairs,activityOut);}')
        gpu=gpu.replace('(a,mode,count,supplied);','(a,mode,count,supplied,t[24].mutable_data_ptr<double>(),t[25].mutable_data_ptr<double>());')
    if mixed:
        # Args<float>::aggregate is unused by this mode; never reinterpret the
        # FP64 public output as an FP32 array. Pass its pointer separately.
        wrapper=wrapper.replace('t[23].mutable_data_ptr<float>()','nullptr')
        gpu=gpu.replace('t[23].mutable_data_ptr<float>()','nullptr')
        wrapper=wrapper.replace('auto dtype=j==2?', 'auto dtype=j==23?at::kDouble:j==2?')
        wrapper=wrapper.replace('a.count(i)', 'boundary_polygon::count_mixed(i,a)')
        gpu=gpu.replace('a.count(i)', 'boundary_polygon::count_mixed(i,a)')
        assembled='boundary_polygon::assemble_products' if derivatives else 'boundary_polygon::assemble_wide'
        old='boundary_polygon::assemble_products(i,a)' if derivatives else 'a.assemble(i)'
        wrapper=wrapper.replace(old,assembled+'(i,a,t[23].mutable_data_ptr<double>())')
        gpu=gpu.replace(old,assembled+'(i,a,wideOutput)')
        gpu=gpu.replace('int64_t count,bool supplied','int64_t count,bool supplied,double *wideOutput')
        gpu=gpu.replace('(a,mode,count,supplied', '(a,mode,count,supplied,t[23].mutable_data_ptr<double>()')
    with _lock:
        for path,text in ((root/'polygon_generated.h',common),(root/'polygon.cpp',wrapper.replace('NAME',name).replace('DTYPE',dtype).replace('CHANNELS',str(channels))),(root/'polygon.cu',gpu.replace('NAME',name))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'polygon.cpp')]+([str(root/'polygon.cu')] if cuda else []),extra_include_paths=[str(support)],extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
