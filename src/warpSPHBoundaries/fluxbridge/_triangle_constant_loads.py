"""Bounded local reductions and constant material actions; no solver closures."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._triangle_local import kernels as consumer_kernels
from ._triangle_constant_material import functions as material_functions

@lru_cache(None)
def group_sum_function(precision,lanes):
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
def helpers(precision,power,lanes,body=False,reverse=False,short_rows=False):
    k=consumer_kernels(precision,power);real,vec,vec3=k.real,k.vec,k.vec3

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


@lru_cache(None)
def kernels(precision,power,lanes,body=False,reverse=False,motion=False,operator='material',short_rows=False,normal_policy=None):
    if operator!='material' or body or motion:raise ValueError('constant material reduction only')
    h=helpers(precision,power,lanes,body,reverse,short_rows)
    k,real,vec,vec3=h.k,h.real,h.vec,h.vec3
    add,store,span,row_active=h.add,h.store,h.span,h.row_active
    material=material_functions(precision,0,0,power)
    matrix=material.resistance;radial=k.coefficients;normalization=k.normalization
    from ._device_fields import kernels as field_kernels
    psd=field_kernels(precision).psd2

    @wp.kernel(module='unique',enable_backward=False)
    def material_guard(D:wp.array4d(dtype=real),status:wp.array(dtype=int)):
        e=wp.tid()
        if not psd(D[e,0,0,0],D[e,0,0,1],D[e,0,1,0],D[e,0,1,1]):wp.atomic_max(status,0,5)

    @wp.func
    def material_pair(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                      shifts:wp.array(dtype=vec3),qi:int,e:int,p:int,D:wp.array4d(dtype=real),u:wp.array3d(dtype=real),
                      velocity:wp.array2d(dtype=real),mass:wp.array(dtype=real)):
        a,b,c,q=k.pair(vertices,positions,shifts,qi,e,p)
        tensor=matrix(D[e,0,0,0],D[e,0,0,1],D[e,0,1,0],D[e,0,1,1])
        return material.loads(a,b,c,q,supports[qi],tensor,vec(u[e,0,0],u[e,0,1]),
                              vec(velocity[qi,0],velocity[qi,1]),mass[qi],radial,normalization)

    point_lanes=8 if lanes==32 else 1
    point_sum=group_sum_function(precision,point_lanes)

    @wp.func
    def element_tile(e:int,offsets:wp.array(dtype=int),queries:wp.array(dtype=int),indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int)):
        if wp.static(not reverse or lanes==1):return int(-1)
        begin=reverse_offsets[e];end=reverse_offsets[e+1]
        if end<=begin or end-begin>32:return int(-1)
        tile=queries[indices[begin]]//4
        for slot in range(begin,end):
            qi=queries[indices[slot]]
            if qi//4!=tile or offsets[qi+1]-offsets[qi]>8 or offsets[qi+1]-offsets[qi]<=4:return int(-1)
        return tile

    tile_code=r'''
using T=@TYPE@;
#if defined(__CUDA_ARCH__)
unsigned group=__match_any_sync(mask,element),pending=group;
if(!enabled)return wp::vec_t<3,T>(T(0));
int leader=__ffs(group)-1;T sx=T(0),ex=T(0),sy=T(0),ey=T(0);
auto add=[](T v,T& s,T& e){T n=s+v;e+=wp::abs(s)>=wp::abs(v)?(s-n)+v:(v-n)+s;s=n;};
while(pending){int source=__ffs(pending)-1;
    add(__shfl_sync(group,x,source),sx,ex);add(__shfl_sync(group,y,source),sy,ey);pending&=pending-1;
}
return wp::vec_t<3,T>(sx+ex,sy+ey,T((threadIdx.x%32)==leader));
#else
return wp::vec_t<3,T>(T(0));
#endif
'''.replace('@TYPE@','float' if precision=='float32' else 'double')
    @wp.func_native(tile_code)
    def element_sum(mask:int,element:int,x:real,y:real,enabled:bool)->vec3: ...

    @wp.func_native("#if defined(__CUDA_ARCH__)\nreturn __activemask();\n#else\nreturn 0;\n#endif\n")
    def point_mask()->int: ...

    @wp.kernel(module='unique',enable_backward=False)
    def material_point(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                       offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                       indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),queries:wp.array(dtype=int),
                       D:wp.array4d(dtype=real),u:wp.array3d(dtype=real),velocity:wp.array2d(dtype=real),mass:wp.array(dtype=real),
                       force:wp.array2d(dtype=real),power_out:wp.array(dtype=real),reactions:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();qi=tid//wp.static(point_lanes);lane=tid%wp.static(point_lanes);x=real(0.);ex=real(0.);y=real(0.);ey=real(0.);power_sum=real(0.);power_error=real(0.)
        if wp.static(point_lanes==8):
            if offsets[qi+1]-offsets[qi]<=4:return
        elif wp.static(short_rows):
            if offsets[qi+1]-offsets[qi]>4:return
        if status[0]==0:
            for p in range(offsets[qi]+lane,offsets[qi+1],wp.static(point_lanes)):
                e=elements[p];mask=int(0)
                if wp.static(point_lanes==8 and reverse):mask=point_mask()
                reaction=material_pair(vertices,positions,supports,shifts,qi,e,p,D,u,velocity,mass)
                if wp.static(point_lanes==8 and reverse):
                    eligible=element_tile(e,offsets,queries,indices,reverse_offsets)>=0
                    summed=element_sum(mask,e,reaction[0],reaction[1],eligible)
                    if summed[2]>real(0.):reactions[e,0]=summed[0];reactions[e,1]=summed[1]
                x,ex=add(-reaction[0],x,ex);y,ey=add(-reaction[1],y,ey)
                slip=vec(velocity[qi,0]-u[e,0,0],velocity[qi,1]-u[e,0,1])
                power_sum,power_error=add(wp.dot(slip,reaction),power_sum,power_error)
        sx=point_sum(x,ex);sy=point_sum(y,ey);sp=point_sum(power_sum,power_error)
        if lane==0:force[qi,0]=sx;force[qi,1]=sy;power_out[qi]=sp

    @wp.kernel(module='unique',enable_backward=False)
    def material_element(vertices:wp.array3d(dtype=real),positions:wp.array(dtype=vec3),supports:wp.array(dtype=real),
                         offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),queries:wp.array(dtype=int),
                         live:wp.array(dtype=wp.int64),indices:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),
                         D:wp.array4d(dtype=real),u:wp.array3d(dtype=real),velocity:wp.array2d(dtype=real),mass:wp.array(dtype=real),
                         workers:int,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes);worker=(tid//wp.static(lanes))%workers
        if not row_active(target,reverse_offsets):return
        if element_tile(target,offsets,queries,indices,reverse_offsets)>=0:return
        x=real(0.);ex=real(0.);y=real(0.);ey=real(0.)
        if status[0]==0:
            begin,end=span(target,positions,live,reverse_offsets)
            for slot in range(begin+worker*wp.static(lanes)+lane,end,workers*wp.static(lanes)):
                p=slot
                if wp.static(reverse):p=indices[slot]
                if elements[p]!=target:continue
                qi=queries[p];reaction=material_pair(vertices,positions,supports,shifts,qi,target,p,D,u,velocity,mass)
                x,ex=add(reaction[0],x,ex);y,ey=add(reaction[1],y,ey)
        store(target,lane,x,ex,y,ey,real(0.),real(0.),out)

    return SimpleNamespace(**locals())


def schedule(batch,body=False,motion=False,body_count=0,operator='material',normal_policy=None):
    n=batch.neighbors;lanes=32 if batch.geometry.device.is_cuda else 1
    targets=0
    if body:targets=body_count
    else:targets=batch.e
    slots=batch.n if body else n.element.shape[0]
    workers=1
    if lanes==32:
        # More independent material-element workers fill the GPU on long rows.
        # The 1024-worker FP32 alternative exceeds the load-error budget.
        cap=1024 if batch.evaluator.precision=='float64' else (512 if operator=='material' and not body else 128)
        workers=min(cap,max(1,(slots+max(1,targets)*31)//(max(1,targets)*32)))
        if body and operator=='pressure' and not motion and body_count==1:workers=1
    api=kernels(batch.evaluator.precision,batch.evaluator.support_power,lanes,body,bool(n.build_reverse) and not body,motion,operator,normal_policy=normal_policy)
    common=batch._common()+[n.query,n.live_count,n.reverse,n.reverse_offsets]
    return api,targets*lanes*workers,workers,common


def schedules(batch,body=False,motion=False,body_count=0,operator='material',normal_policy=None):
    """Disjoint short/long output owners using existing reverse CSR only."""
    api,count,workers,common=schedule(batch,body,motion,body_count,operator,normal_policy)
    if batch.geometry.device.is_cuda and batch.neighbors.build_reverse and not body:
        precision,power=batch.evaluator.precision,batch.evaluator.support_power
        width=4 if operator=='material' else 1
        return ((kernels(precision,power,width,False,True,motion,operator,True,normal_policy),batch.e*width,1,common),
                (kernels(precision,power,32,False,True,motion,operator,True,normal_policy),count,workers,common))
    return ((api,count,workers,common),)
