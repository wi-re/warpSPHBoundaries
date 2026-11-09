"""Standalone analytic DAG C++/CUDA compiler; no Warp runtime or headers."""
from functools import lru_cache
import hashlib,os
from pathlib import Path
from threading import Lock
import torch
from ..fluxbridge import _paired_code as code
from ._compiler import host_flags
from ._planar_code import CPP as PLANAR_CPP,WRAPPER as PLANAR_WRAPPER,GPU as PLANAR_GPU

_lock=Lock()
_PARALLEL_COLUMNS_MIN=64

_RAW=r"""
struct DS {
    Base h;
    B_GENERAL_HD B_GENERAL_INLINE DS(Base value=0):h(value){}
    B_GENERAL_HD B_GENERAL_INLINE DS(Pair value):h(value[0]+value[1]){}
    B_GENERAL_HD B_GENERAL_INLINE DS operator-()const{return DS(-h);}
    B_GENERAL_HD B_GENERAL_INLINE DS operator+(DS b)const{return DS(h+b.h);}
    B_GENERAL_HD B_GENERAL_INLINE DS operator-(DS b)const{return DS(h-b.h);}
    B_GENERAL_HD B_GENERAL_INLINE DS operator*(DS b)const{return DS(h*b.h);}
    B_GENERAL_HD B_GENERAL_INLINE DS operator/(DS b)const{return DS(h/b.h);}
    B_GENERAL_HD B_GENERAL_INLINE bool operator<(DS b)const{return h<b.h;}
    B_GENERAL_HD B_GENERAL_INLINE bool operator>(DS b)const{return h>b.h;}
    B_GENERAL_HD B_GENERAL_INLINE bool operator<=(DS b)const{return h<=b.h;}
    B_GENERAL_HD B_GENERAL_INLINE bool operator>=(DS b)const{return h>=b.h;}
    B_GENERAL_HD B_GENERAL_INLINE bool operator==(DS b)const{return h==b.h;}
    B_GENERAL_HD B_GENERAL_INLINE bool operator!=(DS b)const{return h!=b.h;}
    B_GENERAL_HD B_GENERAL_INLINE Pair pair()const{return Pair(h,0);}
    B_GENERAL_HD B_GENERAL_INLINE Base value()const{return h;}
    B_GENERAL_HD B_GENERAL_INLINE static DS abs(DS a){return DS(fabs(a.h));}
    B_GENERAL_HD B_GENERAL_INLINE static DS min(DS a,DS b){return a<b?a:b;}
    B_GENERAL_HD B_GENERAL_INLINE static DS max(DS a,DS b){return a>b?a:b;}
    B_GENERAL_HD B_GENERAL_INLINE static DS power(DS a,int n){DS result(1);int k=n<0?-n:n;for(int i=0;i<k;++i)result=result*a;return n<0?DS(1)/result:result;}
    B_GENERAL_HD B_GENERAL_INLINE static DS sqrt(DS a){return DS(::sqrt(a.h));}
    B_GENERAL_HD B_GENERAL_INLINE static DS log(DS a){return DS(::log(a.h));}
    B_GENERAL_HD B_GENERAL_INLINE static DS atan2(DS y,DS x){return DS(::atan2(y.h,x.h));}
    B_GENERAL_HD B_GENERAL_INLINE static DS asinh(DS a){return DS(::asinh(a.h));}
};
"""

@lru_cache(None)
def general_build(precision,dimension,*,pair_loads=False):
    if precision not in ('float64','float32_compensated'):raise ValueError('Native analytic precision must be float64 or float32_compensated')
    if dimension not in (2,3):raise ValueError('Native analytic dimension must be 2 or 3')
    mode=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
    if mode not in ('cpu','cuda','auto'):raise ValueError('Invalid native build mode')
    cuda=torch.cuda.is_available() if mode=='auto' else mode=='cuda'
    parallel=cuda and precision=='float32_compensated'
    base='double' if precision=='float64' else 'float'
    arithmetic=code.ARITHMETIC if precision=='float32_compensated' else _RAW+code.ARITHMETIC[code.ARITHMETIC.index('struct V {'):]
    def adapt(s):return s.replace('CUDA_CALLABLE','B_GENERAL_HD B_GENERAL_INLINE').replace('wp::vec2f','Pair').replace('wp::vec3f','Vec3').replace('wp::address','address').replace('wp::array_store','array_store')
    arithmetic=adapt(arithmetic)
    profile=code.PROFILE
    if precision=='float64':
        # The raw reference uses Neumaier profile accumulation; preserve it.
        profile=profile.replace('DS result;','DS result,compensation;').replace(
            'result=result+DS(*wp::address(plan.term_value,k))*DS(*wp::address(work,row,index));',
            'DS term=DS(*wp::address(plan.term_value,k))*DS(*wp::address(work,row,index)),value=result+term;\n'
            'if(DS::abs(result)>=DS::abs(term))compensation=compensation+((result-value)+term);\n'
            'else compensation=compensation+((term-value)+result);result=value;').replace('return result;','return result+compensation;')
    # Each prefix retains the exact left-to-right DS::power multiplication path.
    # Carry it across increasing recurrence degrees instead of restarting at one.
    primitives=code.PRIMITIVES
    if precision=='float64' or not cuda or dimension==2:
        primitives=primitives.replace('DS c2=c*c, r=DS::sqrt(s*s+c2), result;', 'DS c2=c*c, r=DS::sqrt(s*s+c2), result,rp(1);int rp_degree=0;')
        for first in (2,3):
            before=f'for(int k={first};k<=m;k+=2) result=(s*DS::power(r,k)+DS(k)*c2*result)/DS(k+1);'
            after=f'for(int k={first};k<=m;k+=2) {{while(rp_degree<k){{rp=rp*r;++rp_degree;}}result=(s*rp+DS(k)*c2*result)/DS(k+1);}}'
            if before not in primitives:raise RuntimeError('Primitive recurrence changed')
            primitives=primitives.replace(before,after)
    element=adapt(primitives+code.ELEMENT+profile+code.CACHE)
    if 'wp::' in arithmetic+element:raise RuntimeError('Unexpected Warp ABI in analytic source')
    common='#include "general_support.h"\nnamespace boundary_general {\n'
    common+=f'using Base={base};using Vec3=Vector3<Base>;using Pair=Vector2<Base>;\n'+arithmetic
    fields=[('f','int32_t',2),('dep','int32_t',2),('fr','Base',1),('b','int32_t',2),('br','Base',1),('v','int32_t',2),('vr','Base',1),('offsets','int32_t',1),('term_kind','int32_t',1),('term_index','int32_t',1),('term_value','Base' if precision=='float64' else 'Pair',1)]
    common+='struct Plan{'+''.join(f'Array<{t},{rank}> {name};' for name,t,rank in fields)+'int dimension,surface,compact;};\n'
    common+='B_GENERAL_HD inline void element(Vec3 query,Base h,Array<Vec3,2> facets,int first,int last,Plan plan,Array<Pair,2> work,int64_t row){\n'+element+'}\n'
    common+="""struct Args {
 const Base *queries,*supports;const int32_t *pq,*pe,*starts,*offsets,*scales;Array<Vec3,2> facets;Plan plan;Array<Pair,2> work;Base *pairs,*values;int64_t columns;
 B_GENERAL_HD void integrate(int64_t row)const {
  int qi=pq[row],ei=pe[row];Base h=supports[qi];Vec3 query={{queries[3*row],queries[3*row+1],queries[3*row+2]}};
  element(query,h,facets,starts[ei],starts[ei+1],plan,work,row);
  int start=plan.f.shape[0]+plan.b.shape[0]+plan.v.shape[0];
  for(int64_t c=0;c<columns;++c)pairs[row*columns+c]=(DS(*address(work,row,start+c))*DS::power(DS(h),scales[c])).value();
 }
 B_GENERAL_HD void reduce(int64_t i)const {
  int64_t q=i/columns,c=i-q*columns;Base total=0,residual=0;
  for(int k=offsets[q];k<offsets[q+1];++k){Base term=pairs[k*columns+c]-residual,value=total+term;residual=(value-total)-term;total=value;}values[i]=total;
 }
};
} // namespace boundary_general
"""
    contract=code.CONTRACT
    if precision=='float64':
        contract=contract.replace('DS total;','DS total,residual;').replace('total=total+coefficient*weight;',
            'DS value=coefficient*weight,term=value-residual,next=total+term;residual=(next-total)-term;total=next;')
    contract=adapt(contract)
    coefficient='Base' if precision=='float64' else 'Pair'
    field_source=f'using Coefficient={coefficient};\n'
    field_source+='B_GENERAL_HD inline void field_contract(Vec3 query,Base h,int ei,int64_t row,Plan plan,Array<Pair,2> work,Array<int32_t,2> terms,Array<Base,1> factors,Array<int32_t,1> scales,Array<Coefficient,3> coefficients,Array<Base,2> pairs){\n'+contract+'}\n'
    if parallel:
        single_contract=contract.replace('for(int c=0;c<pairs.shape[1];++c) {','{')
        if single_contract==contract:raise RuntimeError('Field contraction loop changed')
        field_source+=f'B_GENERAL_HD inline void field_component(Vec3 query,Base h,int ei,int64_t row,Plan plan,Array<Pair,2> work,Array<int32_t,2> terms,Array<Base,1> factors,Array<int32_t,1> scales,Array<Coefficient,3> coefficients,Array<Base,2> pairs,int64_t c){{\n'+single_contract+'}\n'
    field_source+="""struct FieldArgs {
 Args base;Array<int32_t,2> terms;Array<Base,1> factors;Array<int32_t,1> scales;Array<Coefficient,3> coefficients;Array<Base,2> pairs;
 B_GENERAL_HD void run(int64_t row,bool integrate)const {
  int qi=base.pq[row],ei=base.pe[row];Base h=base.supports[qi];Vec3 query={{base.queries[3*row],base.queries[3*row+1],base.queries[3*row+2]}};
  if(integrate)element(query,h,base.facets,base.starts[ei],base.starts[ei+1],base.plan,base.work,row);
  field_contract(query,h,ei,row,base.plan,base.work,terms,factors,scales,coefficients,pairs);
 }
};
"""
    if parallel:field_source=field_source.replace(' B_GENERAL_HD void run(int64_t row,bool integrate)const {',' B_GENERAL_HD void prepare(int64_t row)const {\n  int qi=base.pq[row],ei=base.pe[row];Base h=base.supports[qi];Vec3 query={{base.queries[3*row],base.queries[3*row+1],base.queries[3*row+2]}};\n  element(query,h,base.facets,base.starts[ei],base.starts[ei+1],base.plan,base.work,row);\n }\n B_GENERAL_HD void component(int64_t index)const {\n  int64_t row=index/pairs.shape[1],c=index%pairs.shape[1];int qi=base.pq[row],ei=base.pe[row];Base h=base.supports[qi];Vec3 query={{base.queries[3*row],base.queries[3*row+1],base.queries[3*row+2]}};\n  field_component(query,h,ei,row,base.plan,base.work,terms,factors,scales,coefficients,pairs,c);\n }\n'+' B_GENERAL_HD void run(int64_t row,bool integrate)const {',1)
    common=common.replace('} // namespace boundary_general\n',field_source+'} // namespace boundary_general\n')
    common=common.replace('} // namespace boundary_general\n',PLANAR_CPP.replace('PLANAR_SQRT','::sqrt' if precision=='float64' else '::sqrtf')+'} // namespace boundary_general\n')
    transpose=adapt(code.TRANSPOSE).replace('*address(pq,row)','field.base.pq[row]').replace('*address(supports,qi)','field.base.supports[qi]').replace('*address(queries,row)', 'Vec3{{field.base.queries[3*row],field.base.queries[3*row+1],field.base.queries[3*row+2]}}')
    transpose=transpose.replace('array_store(out,ei,a,c,total.value());','*address(out,ei,a,c)=total.value();')
    transpose_source='struct TransposeArgs {\n FieldArgs field;Array<int32_t,1> reverse,offsets;Array<Base,2> loads;Array<Base,1> volumes;Array<Base,3> out;\n B_GENERAL_HD void run(int64_t index)const {\n  int c=index%out.shape[2],a=(index/out.shape[2])%out.shape[1],ei=index/(out.shape[1]*out.shape[2]);\n  auto plan=field.base.plan;auto work=field.base.work;auto terms=field.terms;auto factors=field.factors;auto scales=field.scales;\nTRANSPOSE_BODY\n }\n};\n'.replace('TRANSPOSE_BODY',transpose)
    common=common.replace('} // namespace boundary_general\n',transpose_source+'} // namespace boundary_general\n')
    support=Path(__file__).parent/'csrc'/'general_support.h'
    flags=list(host_flags());cuda_flags=['-O2','--fmad=false','--diag-error=20011,20014']
    if precision=='float64':
        # Raw FP64 has no low word. Keep exactly its arithmetic while removing
        # redundant zero-word traffic from plan coefficients and every cache row.
        common=common.replace('Array<Pair,2>','Array<Base,2>').replace('.pair()', '.value()').replace('=Pair(0);','=Base(0);')
    common=common.replace('#include \"general_support.h\"',support.read_text())
    if cuda and precision=='float32_compensated' and dimension==3:
        # Share the two long protected transcendental routines across call sites.
        # Preserve every operation and series term; only CUDA call placement changes.
        common=common.replace('B_GENERAL_HD B_GENERAL_INLINE static DS log(', 'B_GENERAL_HD B_GENERAL_NOINLINE static DS log(').replace('B_GENERAL_HD B_GENERAL_INLINE static DS atan2(', 'B_GENERAL_HD B_GENERAL_NOINLINE static DS atan2(')
        common='#ifdef __CUDACC__\n#define B_GENERAL_NOINLINE __noinline__\n#else\n#define B_GENERAL_NOINLINE inline\n#endif\n'+common
    if pair_loads:
        # Separate extension identity: the qualified primal/query transpose
        # generated sources remain unchanged when this opt-in flag is absent.
        common=common.replace('*address(volumes,qi)','Base(1)').replace('*address(loads,qi,c)','*address(loads,row,c)')
    identity=hashlib.sha256((common+str(cuda)+repr((flags,cuda_flags))+('scalar64-abi-v2' if precision=='float64' else 'isolated-abi-v1')+('field-components-v1-min'+str(_PARALLEL_COLUMNS_MIN) if parallel else '')).encode()).hexdigest()[:16]
    name='warpsph_boundaries_general_'+identity
    from torch.utils.cpp_extension import load,get_default_build_root
    root=Path(os.environ.get('TORCH_EXTENSIONS_DIR',get_default_build_root()))/'general_sources'/identity;root.mkdir(parents=True,exist_ok=True)
    dtype='at::kDouble' if base=='double' else 'at::kFloat'
    maker="""template<class T,int Rank> boundary_general::Array<T,Rank> view(const at::Tensor& t){boundary_general::Array<T,Rank> a;a.data=reinterpret_cast<T*>(t.data_ptr());for(int j=0;j<Rank;++j){a.shape[j]=t.size(j);a.stride[j]=t.stride(j)*t.element_size();}return a;}
boundary_general::Args arguments(at::TensorList t,at::IntArrayRef dims){using namespace boundary_general;Plan p;
"""
    maker+=''.join(f'p.{field}=view<{typ},{rank}>(t[{11+i}]);\n' for i,(field,typ,rank) in enumerate(fields))
    maker+="""p.dimension=dims[0];p.surface=dims[1];p.compact=dims[2];
return {t[0].const_data_ptr<boundary_general::Base>(),t[1].const_data_ptr<boundary_general::Base>(),t[2].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[4].const_data_ptr<int32_t>(),t[10].const_data_ptr<int32_t>(),view<Vec3,2>(t[8]),p,view<Pair,2>(t[5]),t[6].data_ptr<Base>(),t[7].data_ptr<Base>(),t[6].size(1)};}
"""
    maker+="""static boundary_general::FieldArgs field_arguments(at::TensorList t,at::IntArrayRef dims){using namespace boundary_general;return {arguments(t,dims),view<int32_t,2>(t[22]),view<Base,1>(t[23]),view<int32_t,1>(t[10]),view<Coefficient,3>(t[24]),view<Base,2>(t[6])};}
"""
    maker+='static boundary_general::PlanarArgs planar_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace boundary_general;return {arguments(t,dims),g[0].const_data_ptr<Base>(),g[1].const_data_ptr<Base>(),g[2].const_data_ptr<Base>(),view<int32_t,2>(g[3]),int(t[5].size(1)),int(g[3].size(0))};}\n'
    wrapper="""#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include "general_generated.h"
"""+maker+"""
#ifdef WITH_CUDA
void general_cuda(at::TensorList,at::IntArrayRef);
#endif
void launch(at::TensorList t,at::IntArrayRef dims){
 TORCH_CHECK(t.size()==22&&dims.size()==3,"Invalid analytic batch metadata");
 auto device=t[0].device();
 for(int k=0;k<22;++k){bool integer=k==2||k==3||k==4||k==9||k==10||k==11||k==12||k==14||k==16||k==18||k==19||k==20;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid analytic dtype/device/stride");}
 auto P=t[2].numel(),N=t[1].numel(),C=t[10].numel();
 TORCH_CHECK(t[0].dim()==2&&t[0].size(0)==P&&t[0].size(1)==3&&t[3].numel()==P&&t[4].numel()==N+1&&t[5].dim()==3&&t[5].size(0)==P&&t[5].size(2)==2&&t[6].dim()==2&&t[6].size(0)==P&&t[6].size(1)==C&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==C&&t[8].dim()==3&&t[8].size(1)==3&&t[8].size(2)==3&&t[18].numel()==C+1&&t[21].dim()==2&&t[21].size(1)==2,"Invalid analytic batch shapes");
 if(device.is_cuda()){
#ifdef WITH_CUDA
 general_cuda(t,dims);
#else
 TORCH_CHECK(false,"Native analytic extension was built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=arguments(t,dims);if(C){at::parallel_for(0,P,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.integrate(i);});at::parallel_for(0,N*C,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.reduce(i);});}}
}
TORCH_LIBRARY(NAME,m){m.def("launch(Tensor[] tensors, int[] dimensions) -> ()",launch);}
"""
    field_wrapper="""
#ifdef WITH_CUDA
void general_cuda_field(at::TensorList,at::IntArrayRef,bool);
#endif
static void field_launch(at::TensorList t,at::IntArrayRef dims,bool integrate){
 TORCH_CHECK(t.size()==25&&dims.size()==3,"Invalid native field metadata");auto device=t[0].device();
 for(int k=0;k<25;++k){bool integer=k==2||k==3||k==4||k==9||k==10||k==11||k==12||k==14||k==16||k==18||k==19||k==20||k==22;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid field dtype/device/stride");}
 auto P=t[2].numel(),N=t[1].numel(),C=t[6].size(1),M=t[10].numel();
 TORCH_CHECK(t[0].dim()==2&&t[0].size(0)==P&&t[0].size(1)==3&&t[3].numel()==P&&t[4].numel()==N+1&&t[5].dim()==3&&t[5].size(0)==P&&t[5].size(2)==2&&t[6].dim()==2&&t[6].size(0)==P&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==C&&t[8].dim()==3&&t[8].size(1)==3&&t[8].size(2)==3&&t[18].numel()==M+1&&t[21].dim()==2&&t[21].size(1)==2&&t[22].dim()==2&&t[22].size(1)==5&&t[23].numel()==t[22].size(0)&&t[24].dim()==COEFFICIENT_RANK&&t[24].size(0)+1==t[9].numel()&&t[24].size(1)==M&&t[24].size(2)==C,"Invalid native field shapes");
 if(device.is_cuda()){
#ifdef WITH_CUDA
 general_cuda_field(t,dims,integrate);
#else
 TORCH_CHECK(false,"Native fields were built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=field_arguments(t,dims);at::parallel_for(0,P,1,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.run(i,integrate);});at::parallel_for(0,N*C,32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.base.reduce(i);});}
}
""".replace('COEFFICIENT_RANK','3' if precision=='float64' else '4')
    wrapper=wrapper.replace('TORCH_LIBRARY(NAME,m)',field_wrapper+'\nTORCH_LIBRARY(NAME,m)').replace(' -> ()",launch);',' -> ()",launch);m.def("field_launch(Tensor[] tensors, int[] dimensions, bool integrate) -> ()",field_launch);')
    wrapper=wrapper.replace('TORCH_LIBRARY(NAME,m)',PLANAR_WRAPPER+'\nTORCH_LIBRARY(NAME,m)')
    wrapper=wrapper.replace('m.def("field_launch(Tensor[] tensors, int[] dimensions, bool integrate) -> ()",field_launch);','m.def("field_launch(Tensor[] tensors, int[] dimensions, bool integrate) -> ()",field_launch);m.def("planar_launch(Tensor[] tensors, int[] dimensions, Tensor[] geometry) -> ()",planar_launch);')
    if precision=='float64':
        maker=maker.replace('view<Pair,2>(t[5])','view<Base,2>(t[5])')
        wrapper=wrapper.replace('view<Pair,2>(t[5])','view<Base,2>(t[5])').replace('t[5].dim()==3','t[5].dim()==2').replace('&&t[5].size(2)==2','').replace('t[21].dim()==2&&t[21].size(1)==2','t[21].dim()==1')
    wrapper=wrapper.replace('TORCH_LIBRARY(NAME,m)','static boundary_general::TransposeArgs transpose_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace boundary_general;return {field_arguments(t,dims),view<int32_t,1>(g[0]),view<int32_t,1>(g[1]),view<Base,2>(g[2]),view<Base,1>(g[3]),view<Base,3>(g[4])};}\n#ifdef WITH_CUDA\nvoid general_cuda_transpose(at::TensorList,at::IntArrayRef,at::TensorList);\n#endif\nstatic void transpose_launch(at::TensorList t,at::IntArrayRef dims,at::TensorList g){\n TORCH_CHECK(t.size()==25&&dims.size()==3&&g.size()==5,"Invalid field transpose metadata");auto device=t[0].device();\n for(int k=0;k<5;++k)TORCH_CHECK(g[k].device()==device&&g[k].is_contiguous()&&g[k].scalar_type()==(k<2?at::kInt:DTYPE),"Invalid transpose dtype/device/stride");\n auto E=t[24].size(0),A=t[24].size(1),C=t[24].size(2),N=t[1].numel(),P=t[2].numel();\n TORCH_CHECK(g[0].dim()==1&&g[0].numel()==P&&g[1].dim()==1&&g[1].numel()==E+1&&g[2].dim()==2&&g[2].size(0)==N&&g[2].size(1)==C&&g[3].dim()==1&&g[3].numel()==N&&g[4].dim()==3&&g[4].size(0)==E&&g[4].size(1)==A&&g[4].size(2)==C,"Invalid transpose shapes");\n if(device.is_cuda()){\n#ifdef WITH_CUDA\n general_cuda_transpose(t,dims,g);\n#else\n TORCH_CHECK(false,"Native field transpose was built for CPU only");\n#endif\n }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=transpose_arguments(t,dims,g);at::parallel_for(0,g[4].numel(),32,[&](int64_t lo,int64_t hi){for(auto i=lo;i<hi;++i)op.run(i);});}\n}\n'+'\nTORCH_LIBRARY(NAME,m)').replace('m.def("planar_launch(Tensor[] tensors, int[] dimensions, Tensor[] geometry) -> ()",planar_launch);','m.def("planar_launch(Tensor[] tensors, int[] dimensions, Tensor[] geometry) -> ()",planar_launch);m.def("transpose_launch(Tensor[] tensors, int[] dimensions, Tensor[] transpose) -> ()",transpose_launch);')
    wrapper=wrapper.replace('DTYPE',dtype).replace('TORCH_LIBRARY(NAME,','TORCH_LIBRARY('+name+',')
    gpu="""#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "general_generated.h"
"""+maker+"""
__global__ void integrate_kernel(boundary_general::Args op,int64_t P){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<P)op.integrate(i);}
__global__ void reduce_kernel(boundary_general::Args op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.reduce(i);}
void general_cuda(at::TensorList t,at::IntArrayRef dims){const c10::cuda::CUDAGuard guard(t[0].device());auto op=arguments(t,dims);auto P=t[2].numel(),count=t[7].numel();auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());if(P&&op.columns)integrate_kernel<<<(P+127)/128,128,0,stream>>>(op,P);if(count)reduce_kernel<<<(count+127)/128,128,0,stream>>>(op,count);C10_CUDA_KERNEL_LAUNCH_CHECK();}
"""
    gpu+="""
__global__ void field_kernel(boundary_general::FieldArgs op,int64_t count,bool integrate){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.run(i,integrate);}
void general_cuda_field(at::TensorList t,at::IntArrayRef dims,bool integrate){const c10::cuda::CUDAGuard guard(t[0].device());auto op=field_arguments(t,dims);auto P=t[2].numel(),count=t[7].numel();auto stream=at::cuda::getCurrentCUDAStream(t[0].get_device());if(P)field_kernel<<<(P+127)/128,128,0,stream>>>(op,P,integrate);if(count)reduce_kernel<<<(count+127)/128,128,0,stream>>>(op.base,count);C10_CUDA_KERNEL_LAUNCH_CHECK();}
"""
    gpu+=PLANAR_GPU
    gpu+='static boundary_general::TransposeArgs transpose_arguments(at::TensorList t,at::IntArrayRef dims,at::TensorList g){using namespace boundary_general;return {field_arguments(t,dims),view<int32_t,1>(g[0]),view<int32_t,1>(g[1]),view<Base,2>(g[2]),view<Base,1>(g[3]),view<Base,3>(g[4])};}\n__global__ void transpose_kernel(boundary_general::TransposeArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.run(i);}\nvoid general_cuda_transpose(at::TensorList t,at::IntArrayRef dims,at::TensorList g){const c10::cuda::CUDAGuard guard(t[0].device());auto count=g[4].numel();if(count)transpose_kernel<<<(count+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(transpose_arguments(t,dims,g),count);C10_CUDA_KERNEL_LAUNCH_CHECK();}\n'
    if parallel:
        gpu=gpu.replace('void general_cuda_field(at::TensorList t,at::IntArrayRef dims,bool integrate){','__global__ void field_prepare_kernel(boundary_general::FieldArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.prepare(i);}\n__global__ void field_component_kernel(boundary_general::FieldArgs op,int64_t count){int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<count)op.component(i);}\nvoid general_cuda_field(at::TensorList t,at::IntArrayRef dims,bool integrate){',1)
        gpu=gpu.replace('if(P)field_kernel<<<(P+127)/128,128,0,stream>>>(op,P,integrate);','if(t[6].size(1)>=FIELD_COMPONENT_MIN){if(P&&integrate)field_prepare_kernel<<<(P+127)/128,128,0,stream>>>(op,P);auto pairs=t[6].numel();if(pairs)field_component_kernel<<<(pairs+127)/128,128,0,stream>>>(op,pairs);}else if(P)field_kernel<<<(P+127)/128,128,0,stream>>>(op,P,integrate);'.replace('FIELD_COMPONENT_MIN',str(_PARALLEL_COLUMNS_MIN)),1)
    # Shared ABI helpers are translation-unit local to avoid symbol interposition.
    for old,new in (("boundary_general::Args arguments(","static boundary_general::Args arguments("),):
        wrapper=wrapper.replace(old,new);gpu=gpu.replace(old,new)
    # Distinct namespaces and entry symbols prevent cross-precision interposition.
    unique='boundary_general_'+identity
    common=common.replace('boundary_general',unique)
    wrapper=wrapper.replace('boundary_general',unique).replace('general_cuda',name+'_cuda').replace('void launch(', 'static void launch(').replace('template<class T,int Rank> ', 'template<class T,int Rank> static ')
    gpu=gpu.replace('boundary_general',unique).replace('general_cuda',name+'_cuda').replace('template<class T,int Rank> ', 'template<class T,int Rank> static ')
    if pair_loads:wrapper=wrapper.replace('g[2].size(0)==N&&g[2].size(1)==C','g[2].size(0)==P&&g[2].size(1)==C')
    with _lock:
        for path,text in ((root/'general_generated.h',common),(root/'general.cpp',wrapper),(root/'general.cu',gpu)):
            if not path.exists() or path.read_text()!=text:path.write_text(text)
        load(name=name,sources=[str(root/'general.cpp')]+([str(root/'general.cu')] if cuda else []),extra_include_paths=[str(support.parent)],extra_cflags=flags+(['-DWITH_CUDA'] if cuda else []),extra_cuda_cflags=cuda_flags,with_cuda=cuda,is_python_module=False)
    return getattr(torch.ops,name)
