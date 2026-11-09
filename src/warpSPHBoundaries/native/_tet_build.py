"""Native prepared tetrahedral profile/tile/row and field-forward execution."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import hashlib,os
import torch
from ..fluxbridge.tet_plan import COMMON,INTEGRATE
from ._compiler import host_flags
_lock=Lock()

@lru_cache(None)
def tet_build(precision,*,pair_loads=False):
    if precision not in ('float32','float64'):raise ValueError('tet quadrature supports ordinary fp32/fp64 only')
    base='float' if precision=='float32' else 'double';fma='::fmaf' if precision=='float32' else '::fma'
    common=(Path(__file__).parent/'csrc'/'general_support.h').read_text()+'\nnamespace boundary_general {using Base='+base+';using Vec=Vector3<Base>;\n'
    fields=[('requests','int32_t',2),('coefficients','Base',3),('lengths','int32_t',2),('bounds','Base',2),('constants','Base',1),('inner_scaled','Base',2),('inner_lengths','int32_t',1),('directions','Vec',1),('radii','Base',1),('weights','Base',1),('node_offsets','int32_t',1),('profile_index','int32_t',1),('profile_offsets','int32_t',1),('profile_kind','int32_t',1),('bound_queries','Vec',1),('bound_supports','Base',1),('profiles','Base',2),('partials','Base',2),('tile_offsets','int32_t',1),('tile_rows','int32_t',1)]
    common+='struct Plan{'+''.join(f'Array<{typ},{rank}> {key};' for key,typ,rank in fields)+'};\n'
    common+='B_GENERAL_HD inline Base fused(Base x,Base y,Base z){return '+fma+'(x,y,z);}\n'
    common+='''B_GENERAL_HD inline Base power(Base x,int n){Base result=1;for(int k=0;k<(n<0?-n:n);++k)result=result*x;return n<0?Base(1)/result:result;}
B_GENERAL_HD inline bool bound(Vec query,Base h,Plan p,int row){if(row<0||row>=p.bound_supports.shape[0]||h!=*address(p.bound_supports,row))return false;auto expected=*address(p.bound_queries,row);for(int j=0;j<3;++j)if(query[j]!=expected[j])return false;return true;}
B_GENERAL_HD inline Base profile(Plan p,Base radius,int index){
 Base result=*address(p.constants,index);if(radius<Base(1)){int piece=0;for(int j=1;j<p.bounds.shape[0];++j)if(radius>=*address(p.bounds,j,0))piece=j;
 Base lo=*address(p.bounds,piece,0),hi=*address(p.bounds,piece,1),x=Base(2)*(radius-lo)/(hi-lo)-Base(1),b1=0,b2=0;
 for(int k=*address(p.lengths,index,piece)-1;k>0;--k){Base value=fused(Base(2)*x,b1,*address(p.coefficients,index,piece,k)-b2);b2=b1;b1=value;}
 result=fused(x,b1,*address(p.coefficients,index,piece,0)-b2);}return result;
}
B_GENERAL_HD inline Base sampled(Plan p,Base radius,int index,int kind){
 Base result=0;if(kind!=0&&radius<*address(p.bounds,0,1)){Base x=Base(2)*radius/(*address(p.bounds,0,1))-Base(1),b1=0,b2=0;
 for(int k=*address(p.inner_lengths,index)-1;k>0;--k){Base value=fused(Base(2)*x,b1,*address(p.inner_scaled,index,k)-b2);b2=b1;b1=value;}
 result=fused(x,b1,*address(p.inner_scaled,index,0)-b2);
 }else{result=profile(p,radius,index);if(kind!=0)result=result/(radius*radius*radius);}return result;
}
'''
    integral=(COMMON+INTEGRATE).replace('SCALAR',base).replace('wp::address','address').replace('wp::abs','::fabs')
    assert 'wp::' not in integral
    common+='B_GENERAL_HD inline Base integral(Plan plan,int first,int last,int column){\n'+integral+'}\n'
    common+='''struct Prepare{Plan plan;Array<Base,2> work;
 B_GENERAL_HD void profiles(int64_t i)const{int R=plan.constants.shape[0],k=i/R,j=i%R;*address(plan.profiles,k,j)=sampled(plan,*address(plan.radii,k),j,*address(plan.profile_kind,k));}
 B_GENERAL_HD void tiles(int64_t i)const{int R=plan.requests.shape[0],tile=i/R,col=i%R,row=*address(plan.tile_rows,tile);int first=*address(plan.node_offsets,row)+256*(tile-*address(plan.tile_offsets,row)),last=first+256;if(last>*address(plan.node_offsets,row+1))last=*address(plan.node_offsets,row+1);*address(plan.partials,tile,col)=integral(plan,first,last,col);}
 B_GENERAL_HD void rows(int64_t i)const{int R=plan.requests.shape[0],row=i/R,col=i%R;Base total=0,residual=0;for(int tile=*address(plan.tile_offsets,row);tile<*address(plan.tile_offsets,row+1);++tile){Base value=*address(plan.partials,tile,col),next=total+value;if(::fabs(total)>=::fabs(value))residual=residual+((total-next)+value);else residual=residual+((value-next)+total);total=next;}*address(work,row,col)=total+residual;}
};
struct Args{Array<Vec,1> queries;Array<Base,1> supports;Array<int32_t,1> pq,pe,offsets;Array<Base,2> work,pairs,values;Array<int32_t,1> scales;Plan plan;
 B_GENERAL_HD void physical(int64_t i)const{int R=plan.requests.shape[0],row=i/R,col=i%R,qi=*address(pq,row);Base h=*address(supports,qi),value=Base(NAN);if(bound(*address(queries,row),h,plan,row))value=(*address(work,row,col))*power(h,*address(scales,col));*address(pairs,row,col)=value;}
 B_GENERAL_HD void reduce(int64_t i)const{int C=values.shape[1],row=i/C,col=i%C;Base total=0,residual=0;for(int k=*address(offsets,row);k<*address(offsets,row+1);++k){Base term=*address(pairs,k,col)-residual,next=total+term;residual=(next-total)-term;total=next;}*address(values,row,col)=total;}
};
struct FieldArgs{Args base;Array<int32_t,2> terms;Array<Base,1> factors;Array<Base,3> coefficients;Array<int32_t,1> term_offsets;Array<Base,2> weights,errors;
 B_GENERAL_HD void translate(int64_t i)const{int R=weights.shape[1],row=i/R,a=i%R,qi=*address(base.pq,row);Base h=*address(base.supports,qi);auto delta=*address(base.queries,row);Base total=0,residual=0;
 if(*address(base.plan.node_offsets,row)!=*address(base.plan.node_offsets,row+1))for(int t=*address(term_offsets,a);t<*address(term_offsets,a+1);++t){int col=*address(terms,t,1);Base moment=*address(base.work,row,col),factor=*address(factors,t),value=factor*moment,correction=fused(factor,moment,-value),scale=power(h,*address(base.scales,col)),next=value*scale;
 correction=fused(correction,scale,fused(value,scale,-next));value=next;
 for(int j=0;j<3;++j)for(int k=0;k<*address(terms,t,2+j);++k){next=value*delta[j];correction=fused(correction,delta[j],fused(value,delta[j],-next));value=next;}
 residual=residual+correction;next=total+value;if(::fabs(total)>=::fabs(value))residual=residual+((total-next)+value);else residual=residual+((value-next)+total);total=next;
 }
 Base result=total+residual,error=::fabs(total)>=::fabs(residual)?(total-result)+residual:(residual-result)+total;
 if(!bound(delta,h,base.plan,row))result=Base(NAN);*address(weights,row,a)=result;*address(errors,row,a)=error;
 }
 B_GENERAL_HD void contract(int64_t i)const{int C=base.pairs.shape[1],row=i/C,col=i%C,ei=*address(base.pe,row);Base total=0,residual=0;
 for(int a=0;a<weights.shape[1];++a){Base coefficient=*address(coefficients,ei,a,col),weight=*address(weights,row,a),value=coefficient*weight;residual=residual+fused(coefficient,*address(errors,row,a),fused(coefficient,weight,-value));Base next=total+value;if(::fabs(total)>=::fabs(value))residual=residual+((total-next)+value);else residual=residual+((value-next)+total);total=next;}*address(base.pairs,row,col)=total+residual;
 }
};
}
'''
    end=common.rfind('\n}\n');assert end>=0
    common=common[:end+1]+'struct TransposeArgs{FieldArgs field;Array<int32_t,1> reverse,offsets;Array<Base,2> loads;Array<Base,1> volumes;Array<Base,3> out;\n B_GENERAL_HD void run(int64_t index)const{int c=index%out.shape[2],a=(index/out.shape[2])%out.shape[1],ei=index/(out.shape[1]*out.shape[2]);\n Base total=0,residual=0;\n for(int k=*address(offsets,ei);k<*address(offsets,ei+1);++k){int row=*address(reverse,k),qi=*address(field.base.pq,row);Base volume=*address(volumes,qi),load=*address(loads,qi,c),value=volume*load* *address(field.weights,row,a);\n  residual=residual+volume*load* *address(field.errors,row,a);\n  if(!bound(*address(field.base.queries,row),*address(field.base.supports,qi),field.base.plan,row))value=Base(NAN);\n  Base next=total+value;if(::fabs(total)>=::fabs(value))residual=residual+((total-next)+value);else residual=residual+((value-next)+total);total=next;\n }*address(out,ei,a,c)=total+residual;\n }\n};\n'+common[end+1:]
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda';flags=list(host_flags());gpu_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    if pair_loads:
        # Separate extension identity: the qualified primal/query transpose
        # generated sources remain unchanged when this opt-in flag is absent.
        common=common.replace('*address(volumes,qi)','Base(1)').replace('*address(loads,qi,c)','*address(loads,row,c)')
    identity=hashlib.sha256((common+str(cuda)+repr((flags,gpu_flags))+('cpu-split-prepare-v1' if not cuda else '')).encode()).hexdigest()[:16];name='warpsph_boundaries_tet_'+identity;ns='boundary_tet_'+identity;common=common.replace('boundary_general',ns)
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'tet_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    maker='''template<class T,int Rank> static NS::Array<T,Rank> view(const at::Tensor& t){NS::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
static NS::Plan plan(at::TensorList t,int offset){using namespace NS;return {'''+','.join(f'view<{typ},{rank}>(t[offset+{j}])' for j,(_,typ,rank) in enumerate(fields))+'''};}
static NS::Args arguments(at::TensorList t){using namespace NS;return {view<Vec,1>(t[0]),view<Base,1>(t[1]),view<int32_t,1>(t[2]),view<int32_t,1>(t[3]),view<int32_t,1>(t[4]),view<Base,2>(t[5]),view<Base,2>(t[6]),view<Base,2>(t[7]),view<int32_t,1>(t[8]),plan(t,9)};}
static NS::FieldArgs field_arguments(at::TensorList t){using namespace NS;return {arguments(t),view<int32_t,2>(t[29]),view<Base,1>(t[30]),view<Base,3>(t[31]),view<int32_t,1>(t[32]),view<Base,2>(t[33]),view<Base,2>(t[34])};}
'''
    integer_plan=[j for j,(_,typ,rank) in enumerate(fields) if typ=='int32_t'];plan_int='||'.join('k=='+str(j) for j in integer_plan)
    maker+='static NS::TransposeArgs transpose_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace NS;return {field_arguments(t),view<int32_t,1>(g[0]),view<int32_t,1>(g[1]),view<Base,2>(g[2]),view<Base,1>(g[3]),view<Base,3>(g[4])};}\n'
    wrapper='''#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "tet_generated.h"
'''+maker+'''
#ifdef WITH_CUDA
void NAME_prepare(at::TensorList,at::Tensor);
void NAME_cuda(at::TensorList,int,bool);
#endif
static void check_plan(at::TensorList p,const at::Tensor& work){
 TORCH_CHECK(p.size()==20&&(work.scalar_type()==DTYPE)&&work.dim()==2&&work.is_contiguous(),"Invalid prepared tetrahedral plan/work");
 for(int k=0;k<20;++k){bool integer=INTEGER_PLAN;TORCH_CHECK(p[k].device()==work.device()&&p[k].is_contiguous()&&p[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid tetrahedral plan dtype/device/stride");}
 auto P=work.size(0),R=p[0].size(0);TORCH_CHECK(p[0].dim()==2&&p[0].size(1)==10&&work.size(1)==R&&p[7].dim()==2&&p[7].size(1)==3&&p[7].size(0)==p[9].numel()&&p[10].numel()==P+1&&p[11].numel()==p[9].numel()&&p[12].numel()==P+1&&p[13].numel()==p[8].numel()&&p[14].dim()==2&&p[14].size(0)==P&&p[14].size(1)==3&&p[15].numel()==P&&p[16].dim()==2&&p[16].size(0)==p[8].numel()&&p[16].size(1)==p[4].numel()&&p[17].dim()==2&&p[17].size(1)==R&&p[18].numel()==P+1&&p[19].numel()==p[17].size(0),"Invalid tetrahedral prepared shapes");
}
static __attribute__((noinline)) void profiles_cpu(const NS::Prepare& op,int64_t count){at::parallel_for(0,count,64,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.profiles(i);});}
static __attribute__((noinline)) void tiles_cpu(const NS::Prepare& op,int64_t count){at::parallel_for(0,count,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.tiles(i);});}
static __attribute__((noinline)) void rows_cpu(const NS::Prepare& op,int64_t count){at::parallel_for(0,count,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.rows(i);});}
static void prepare_cpu(at::TensorList p,at::Tensor work){auto op=NS::Prepare{plan(p,0),view<NS::Base,2>(work)};profiles_cpu(op,p[16].numel());tiles_cpu(op,p[17].numel());rows_cpu(op,work.numel());}
static void prepare(at::TensorList p,at::Tensor work){check_plan(p,work);if(work.is_cuda()){
#ifdef WITH_CUDA
 NAME_prepare(p,work);
#else
 TORCH_CHECK(false,"Native tet quadrature built for CPU only");
#endif
 }else{TORCH_CHECK(work.device().is_cpu(),"Expected CPU/CUDA");prepare_cpu(p,work);}}
static void check(at::TensorList t,bool field){TORCH_CHECK(t.size()==(field?35:29),"Invalid tetrahedral batch metadata");check_plan(t.slice(9,20),t[5]);auto device=t[0].device();for(int k=0;k<9;++k){bool integer=k==2||k==3||k==4||k==8;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid tetrahedral batch dtype/device/stride");}
 auto P=t[2].numel(),N=t[1].numel(),R=t[9].size(0),C=t[6].size(1);TORCH_CHECK(t[0].dim()==2&&t[0].size(0)==P&&t[0].size(1)==3&&t[3].numel()==P&&t[4].numel()==N+1&&t[5].size(0)==P&&t[6].dim()==2&&t[6].size(0)==P&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==C&&t[8].numel()==R,"Invalid tetrahedral batch shapes");
 if(field){for(int k=29;k<35;++k){bool integer=k==29||k==32;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid tetrahedral field dtype/device/stride");}TORCH_CHECK(t[29].dim()==2&&t[29].size(1)==5&&t[30].numel()==t[29].size(0)&&t[31].dim()==3&&t[31].size(1)==R&&t[31].size(2)==C&&t[32].numel()==R+1&&t[33].dim()==2&&t[33].size(0)==P&&t[33].size(1)==R&&t[34].sizes()==t[33].sizes(),"Invalid tetrahedral field shapes");}else{TORCH_CHECK(C==R,"Invalid tetrahedral output width");}
}
static void run(at::TensorList t,int mode,bool integrate){bool field=mode!=0;check(t,field);if(t[0].is_cuda()){
#ifdef WITH_CUDA
 NAME_cuda(t,mode,integrate);
#else
 TORCH_CHECK(false,"Native tet quadrature built for CPU only");
#endif
 }else{TORCH_CHECK(t[0].device().is_cpu(),"Expected CPU/CUDA");if(integrate)prepare_cpu(t.slice(9,20),t[5]);auto op=arguments(t);if(field){auto f=field_arguments(t);at::parallel_for(0,t[33].numel(),16,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)f.translate(i);});at::parallel_for(0,t[6].numel(),16,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)f.contract(i);});}else at::parallel_for(0,t[6].numel(),16,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.physical(i);});if(mode!=2)at::parallel_for(0,t[7].numel(),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});}
}
static void launch(at::TensorList t,at::IntArrayRef dims){TORCH_CHECK(dims.size()==3&&dims[0]==3&&dims[1]==0,"Invalid tet dimensions");run(t,0,true);}
static void field_launch(at::TensorList t,at::IntArrayRef dims,bool integrate){TORCH_CHECK(dims.size()==3&&dims[0]==3&&dims[1]==0,"Invalid tet field dimensions");run(t,1,integrate);}
static void field_contract(at::TensorList t,at::IntArrayRef dims){TORCH_CHECK(dims.size()==3&&dims[0]==3&&dims[1]==0,"Invalid tet field dimensions");run(t,2,false);}
TORCH_LIBRARY(NAME,m){m.def("prepare(Tensor[] plan, Tensor work) -> ()",prepare);m.def("launch(Tensor[] tensors, int[] dimensions) -> ()",launch);m.def("field_launch(Tensor[] tensors, int[] dimensions, bool integrate) -> ()",field_launch);m.def("field_contract(Tensor[] tensors, int[] dimensions) -> ()",field_contract);}
'''
    wrapper=wrapper.replace('TORCH_LIBRARY(NAME,m){','\n#ifdef WITH_CUDA\nvoid NAME_cuda_transpose(at::TensorList,at::IntArrayRef,at::TensorList);\n#endif\nstatic void transpose_launch(at::TensorList t,at::IntArrayRef dims,at::TensorList g){\n TORCH_CHECK(dims.size()==3&&dims[0]==3&&dims[1]==0,"Invalid tet transpose dimensions");check(t,true);\n TORCH_CHECK(g.size()==5,"Invalid field transpose metadata");auto device=t[0].device();for(int k=0;k<5;++k)TORCH_CHECK(g[k].device()==device&&g[k].is_contiguous()&&g[k].scalar_type()==(k<2?at::kInt:DTYPE),"Invalid field transpose dtype/device/stride");\n auto E=t[31].size(0),A=t[31].size(1),C=t[31].size(2),N=t[1].numel(),P=t[2].numel();\n TORCH_CHECK(g[0].dim()==1&&g[0].numel()==P&&g[1].dim()==1&&g[1].numel()==E+1&&g[2].dim()==2&&g[2].size(0)==N&&g[2].size(1)==C&&g[3].dim()==1&&g[3].numel()==N&&g[4].dim()==3&&g[4].size(0)==E&&g[4].size(1)==A&&g[4].size(2)==C,"Invalid field transpose shapes");\n if(device.is_cuda()){\n#ifdef WITH_CUDA\n NAME_cuda_transpose(t,dims,g);\n#else\n TORCH_CHECK(false,"Native transpose was built for CPU only");\n#endif\n }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=transpose_arguments(t,dims,g);at::parallel_for(0,g[4].numel(),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.run(i);});}\n}\n\nTORCH_LIBRARY(NAME,m){m.def("transpose_launch(Tensor[] tensors, int[] dimensions, Tensor[] transpose) -> ()",transpose_launch);',1)
    gpu='''#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "tet_generated.h"
'''+maker+'''
__global__ void profiles_kernel(NS::Prepare op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.profiles(i);}
__global__ void tiles_kernel(NS::Prepare op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.tiles(i);}
__global__ void rows_kernel(NS::Prepare op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.rows(i);}
__global__ void physical_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.physical(i);}
__global__ void reduce_kernel(NS::Args op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.reduce(i);}
__global__ void weights_kernel(NS::FieldArgs op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.translate(i);}
__global__ void contract_kernel(NS::FieldArgs op,int64_t n){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)op.contract(i);}
void NAME_prepare(at::TensorList p,at::Tensor work){const c10::cuda::CUDAGuard guard(work.device());auto stream=at::cuda::getCurrentCUDAStream(work.get_device());auto op=NS::Prepare{plan(p,0),view<NS::Base,2>(work)};auto profiles=p[16].numel(),tiles=p[17].numel(),rows=work.numel();if(profiles)profiles_kernel<<<(profiles+127)/128,128,0,stream>>>(op,profiles);if(tiles)tiles_kernel<<<(tiles+127)/128,128,0,stream>>>(op,tiles);if(rows)rows_kernel<<<(rows+127)/128,128,0,stream>>>(op,rows);C10_CUDA_KERNEL_LAUNCH_CHECK();}
void NAME_cuda(at::TensorList t,int mode,bool integrate){const c10::cuda::CUDAGuard guard(t[0].device());auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());if(integrate)NAME_prepare(t.slice(9,20),t[5]);auto op=arguments(t);auto pairs=t[6].numel(),outputs=t[7].numel();if(mode){auto f=field_arguments(t);auto weights=t[33].numel();if(weights)weights_kernel<<<(weights+127)/128,128,0,stream>>>(f,weights);if(pairs)contract_kernel<<<(pairs+127)/128,128,0,stream>>>(f,pairs);}else if(pairs)physical_kernel<<<(pairs+127)/128,128,0,stream>>>(op,pairs);if(mode!=2&&outputs)reduce_kernel<<<(outputs+127)/128,128,0,stream>>>(op,outputs);C10_CUDA_KERNEL_LAUNCH_CHECK();}
'''
    gpu+='\n__global__ void transpose_kernel(NS::TransposeArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.run(i);}\nvoid NAME_cuda_transpose(at::TensorList t,at::IntArrayRef dims,at::TensorList g){const c10::cuda::CUDAGuard guard(t[0].device());auto count=g[4].numel();if(count)transpose_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(transpose_arguments(t,dims,g),count);C10_CUDA_KERNEL_LAUNCH_CHECK();}\n'
    def finish(text):return text.replace('NS',ns).replace('NAME',name).replace('DTYPE','at::kFloat' if precision=='float32' else 'at::kDouble').replace('INTEGER_PLAN',plan_int)
    if pair_loads:wrapper=wrapper.replace('g[2].size(0)==N&&g[2].size(1)==C','g[2].size(0)==P&&g[2].size(1)==C')
    with _lock:
        for path,text in ((root/'tet_generated.h',common),(root/'tet.cpp',finish(wrapper)),(root/'tet.cu',finish(gpu))):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'tet.cpp')]+([str(root/'tet.cu')] if cuda else []),extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=gpu_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
