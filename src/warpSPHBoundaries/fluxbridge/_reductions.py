"""Compensated adjacency reductions shared by element and body loads; no kernel data."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp

@lru_cache(None)
def group_sum_function(precision,lanes):
    # One lane, a 4- or 8-lane group, or a full 32-lane CUDA warp; any other
    # width would reduce across neighbouring groups.
    if type(lanes) is not int or lanes not in (1,4,8,32):
        raise ValueError('lanes must be 1, 4, 8 or 32')
    real=getattr(wp,precision)
    code=r'''
using T=@TYPE@;
auto add=[](T v,T& s,T& e){T n=s+v;e+=wp::abs(s)>=wp::abs(v)?(s-n)+v:(v-n)+s;s=n;};
#if defined(__CUDA_ARCH__)
for(int offset=16;offset>0;offset/=2){
    T s=__shfl_down_sync(0xffffffff,total,offset),e=__shfl_down_sync(0xffffffff,error,offset);
    if((threadIdx.x%32)+offset<32){add(s,total,error);add(e,total,error);}
}
#endif
return total+error;
'''.replace('@TYPE@','float' if precision=='float32' else 'double')
    # One CUDA thread may own an entire short row. Adjacent threads then own
    # different outputs, so a warp shuffle would incorrectly mix their loads.
    if lanes in (4,8):
        width=str(lanes)
        mask=f'({(1<<lanes)-1:#x}u << ((threadIdx.x%32)/{width}*{width}))'
        code=code.replace('offset=16',f'offset={lanes//2}').replace('%32',f'%{width}').replace('<32',f'<{width}')
        code=code.replace('0xffffffff',mask).replace('total,offset)',f'total,offset,{width})').replace('error,offset)',f'error,offset,{width})')
    if lanes==1:code=code.replace('#if defined(__CUDA_ARCH__)','#if 0')
    @wp.func_native(code)
    def group_sum(total:real,error:real)->real: ...

    return group_sum


@lru_cache(None)
def helpers(precision,lanes,body=False,reverse=False,short_rows=False):
    real=getattr(wp,precision)
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    vec3=wp.vec3 if precision=='float32' else wp.vec3d

    @wp.func
    def add(value:real,total:real,error:real):
        updated=total+value
        if wp.abs(total)>=wp.abs(value):error+=(total-updated)+value
        else:error+=(value-updated)+total
        return updated,error

    # Accumulate the moment of the supplied force. Expanding the lever keeps
    # subtraction rounding out of a cancelling body sum. FMA retains each
    # product's residual in the existing compensated reduction, in the selected
    # scalar type; there is no saved per-particle moment or widened arithmetic.
    moment_code=r'''
using T=@TYPE@;
auto add=[](T v,T& s,T& e){T n=s+v;e+=wp::abs(s)>=wp::abs(v)?(s-n)+v:(v-n)+s;s=n;};
T local=T(0),local_error=T(0);
auto product=[&](T a,T b){T p=a*b;add(p,local,local_error);add(@FMA@(a,b,-p),local,local_error);};
product(position[0],reaction[1]);product(-position[1],reaction[0]);
product(-shift[0],reaction[1]);product(shift[1],reaction[0]);
product(-center[0],reaction[1]);product(center[1],reaction[0]);
add(local,total,error);add(local_error,total,error);
return wp::vec_t<2,T>(total,error);
'''.replace('@TYPE@','float' if precision=='float32' else 'double').replace('@FMA@','::fmaf' if precision=='float32' else '::fma')
    @wp.func_native(moment_code)
    def moment(position:vec3,shift:vec3,center:vec,reaction:vec,total:real,error:real)->vec: ...

    group_sum=group_sum_function(precision,lanes)

    @wp.func
    def store(target:int,lane:int,x:real,ex:real,y:real,ey:real,t:real,et:real,out:wp.array2d(dtype=real)):
        sx=group_sum(x,ex);sy=group_sum(y,ey)
        st=real(0.)
        if wp.static(body):st=group_sum(t,et)
        if lane==0:
            if wp.static(lanes==1 or (short_rows and lanes==4)):
                out[target,0]=sx;out[target,1]=sy
                if wp.static(body):out[target,2]=st
            else:
                if sx!=real(0.):wp.atomic_add(out,target,0,sx)
                if sy!=real(0.):wp.atomic_add(out,target,1,sy)
                if wp.static(body):
                    if st!=real(0.):wp.atomic_add(out,target,2,st)

    @wp.func
    def span(target:int,positions:wp.array(dtype=vec3),live:wp.array(dtype=wp.int64),reverse_offsets:wp.array(dtype=int)):
        begin=int(0);end=int(live[0])
        if wp.static(body):end=positions.shape[0]
        elif wp.static(reverse):begin=reverse_offsets[target];end=reverse_offsets[target+1]
        return begin,end

    @wp.func
    def row_active(target:int,reverse_offsets:wp.array(dtype=int)):
        active=bool(True)
        if wp.static(short_rows and reverse and not body):
            degree=reverse_offsets[target+1]-reverse_offsets[target]
            if wp.static(lanes==1 or lanes==4):active=degree<=32
            else:active=degree>32
        return active

    return SimpleNamespace(**locals())
