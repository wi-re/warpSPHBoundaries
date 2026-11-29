"""Query-local triangle integrals with no retained pair values or moment plan.

The canonical Evaluator selects this specialization from static request metadata.
Only analytic term computation lives here; fluid closures remain in warpSPH.
The finite scalar/edge/jets/sector primitives come from the qualified isolated
constant-triangle worktree. No physical input is processed in Python.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp


def supported(requests,kernel,precision):
    if not requests:return True  # Geometry-only actions need no kernel plan.
    from ._triangle_power5_terms import local_kind
    if kernel=='cubic':
        return all((r.profile=='kernel' and not any(r.alpha) and len(r.derivative)==2)
                   or local_kind(r,kernel,precision) is not None for r in requests)
    if kernel not in ('w2','w4','w6'):
        return all(local_kind(r,kernel,precision) is not None for r in requests)
    return all((r.profile=='kernel' and (sum(r.alpha)==0 or
                (sum(r.alpha)==1 and len(r.derivative)<=1))) or
               (r.profile=='cone' and not any(r.alpha) and len(r.derivative)==1) or
               local_kind(r,kernel,precision) is not None or
               (r.profile=='support' and not any(r.alpha) and not r.derivative)
               for r in requests)


@lru_cache(None)
def metadata(precision):
    real=getattr(wp,precision)
    return SimpleNamespace(real=real,vec=wp.vec3 if precision=='float32' else wp.vec3d,work_dtype=real)


@lru_cache(None)
def groups(requests,combine=False):
    result={}
    for column,r in enumerate(requests):
        if r.profile=='support':kind,index='support',0
        elif r.profile=='cone':kind,index='cone',r.derivative[0]
        elif r.profile=='kernel_power5':
            kind,index=('power5_gradient',r.derivative[0]) if r.derivative else ('power5_first',0 if r.alpha[0] else 1)
        elif not any(r.alpha):
            kind=('integral','gradient','hessian')[len(r.derivative)]
            index=0 if not r.derivative else r.derivative[0] if len(r.derivative)==1 else (
                0 if r.derivative==(0,0) else 2 if r.derivative==(1,1) else 1)
        elif not r.derivative:kind,index='moment',0 if r.alpha[0] else 1
        else:kind,index='covariance',(0 if r.alpha[0] else 2)+r.derivative[0]
        result.setdefault(kind,[]).append((column,index))
    if combine and all(set(i for _,i in result.get(kind,()))==set(range(size))
                       for kind,size in (('integral',1),('gradient',2),('hessian',3))):
        jet=[]
        for kind,offset in (('integral',0),('gradient',1),('hessian',3)):
            seen=set();remaining=[]
            for column,index in result.pop(kind):
                if index in seen:remaining.append((column,index))
                else:jet.append((column,index+offset));seen.add(index)
            if remaining:result[kind]=remaining
        result['jet']=jet
    # Keep only live requested sums. Separate CUDA primitives avoid the
    # measured fused-jet cost; CPU can share its derivative work.
    return tuple((kind,tuple(part)) for kind,items in result.items()
                 for width in (6 if kind=='jet' else 4,)
                 for first in range(0,len(items),width) for part in (items[first:first+width],))


@lru_cache(None)
def primitives(precision,kernel):
    from ._triangle_direct_jets import functions
    from ._triangle_sector import functions as geometry_functions
    power={'w2':4,'w4':6,'w6':8}[kernel]
    api=functions(precision,power)
    radial,norm={
        'w2':((1.,4.,0.,0.),2.2281692032865346),
        'w4':((1.,6.,35./3.,0.),2.864788975654116),
        'w6':((1.,8.,25.,32.),3.5468815889050967),
    }[kernel]
    return api,geometry_functions(precision),api.polynomial(*radial),api.real(norm)


@lru_cache(None)
def cubic_hessian(precision):
    from ._polygon_boundary_hessian import trace_function
    types=metadata(precision)
    real,vec3=types.real,types.vec
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    trace=trace_function(precision,'cubic')

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    @wp.func
    def edge(a:vec,b:vec,q:vec,h:real):
        u=wp.normalize(b-a)
        p,r=(a-q)/h,(b-q)/h
        closest=p
        if wp.dot(r,r)<wp.dot(p,p):closest=r
        height=fma(u[1],closest[0],-u[0]*closest[1])
        values=trace(vec3(p[0],p[1],real(0)),vec3(r[0],r[1],real(0)),
                     vec3(u[0],u[1],real(0)),height)
        return vec3(values[0],values[3],values[6])

    @wp.func
    def hessian(a:vec,b:vec,c:vec,q:vec,h:real):
        ab,ac=b-a,c-a
        first,last=b,c
        if fma(ab[0],ac[1],-ab[1]*ac[0])<real(0):
            first,last=c,b
        return (edge(a,first,q,h)+edge(first,last,q,h)+edge(last,a,q,h))/h/h

    return hessian


def first_moment_optimization_level(evaluator,kind):
    if (kind=='power5_first' and evaluator.kernel=='w6' and evaluator.precision=='float64'
            and evaluator.device.is_cuda and wp.config.optimization_level is None
            and evaluator.device.get_cuda_output_format()=='ptx'
            and all(r.profile=='kernel_power5' and not r.derivative and sum(r.alpha)==1
                    for r in evaluator.requests)):
        return 2
    return None


@lru_cache(None)
def kernels(precision,kernel,kind,entries,optimization_level=None):
    metadata_types=metadata(precision)
    real,vec3=metadata_types.real,metadata_types.vec
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    if kind in ('power5_gradient','power5_first'):
        from ._triangle_power5_terms import local_weight
        from .wp_func import functions as common_functions
        unit_weight=local_weight(precision,kernel,kind)
        power=common_functions(precision).power
        exponent=-9 if kind=='power5_gradient' else -7
    elif kernel=='cubic' and kind=='hessian':
        cubic=cubic_hessian(precision)
    else:
        api,geometry,radial,norm=primitives(precision,kernel)
    count=len(entries);sums=wp.types.vector(length=count,dtype=real)
    module_options=None if optimization_level is None else {'optimization_level':optimization_level}

    @wp.func
    def weight(a:vec,b:vec,c:vec,q:vec,h:real):
        out=sums(real(0.))
        if wp.static(kind=='integral' or kind=='support'):
            value=real(0.)
            if wp.static(kind=='integral'):value=api.integral(a,b,c,q,h,radial,norm)
            else:value=geometry.sector_area(a,b,c,q,h,vec(real(1.),real(0.)),real(3.14159265358979323846))
            for j in range(wp.static(count)):out[j]=value
        elif wp.static(kind=='gradient' or kind=='cone' or kind=='moment'):
            value=vec(real(0.))
            if wp.static(kind=='gradient'):value=api.gradient(a,b,c,q,h,radial,norm)
            elif wp.static(kind=='cone'):value=api.cone_gradient(a,b,c,q,h)
            else:value=api.first_moment(a,b,c,q,h,radial,norm)
            for j in range(wp.static(count)):out[j]=value[wp.static(entries[j][1])]
        elif wp.static(kind=='power5_gradient' or kind=='power5_first'):
            value=unit_weight(a,b,c,q,h)*power(h,wp.static(exponent))
            for j in range(wp.static(count)):out[j]=value[wp.static(entries[j][1])]
        elif wp.static(kind=='jet'):
            value=api.jet(a,b,c,q,h,radial,norm)
            for j in range(wp.static(count)):out[j]=value[wp.static(entries[j][1])]
        elif wp.static(kind=='hessian'):
            if wp.static(kernel=='cubic'):value=cubic(a,b,c,q,h)
            else:value=api.hessian(a,b,c,q,h,radial,norm)
            for j in range(wp.static(count)):out[j]=value[wp.static(entries[j][1])]
        else:
            value=api.covariance(a,b,c,q,h,radial,norm)
            for j in range(wp.static(count)):out[j]=value[wp.static(entries[j][1]//2),wp.static(entries[j][1]%2)]
        return out

    @wp.func
    def pair(vertices:wp.array3d(dtype=real),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
             elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),i:int,p:int):
        e=elements[p]
        return weight(vec(vertices[e,0,0],vertices[e,0,1]),vec(vertices[e,1,0],vertices[e,1,1]),
                      vec(vertices[e,2,0],vertices[e,2,1]),vec(q[i][0]-shifts[p][0],q[i][1]-shifts[p][1]),h[i])

    @wp.kernel(module='unique',enable_backward=False,module_options=module_options)
    def query(vertices:wp.array3d(dtype=real),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
              offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
              status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
        i=wp.tid();total=sums(real(0.));correction=sums(real(0.))
        if status[0]==0:
            for p in range(offsets[i],offsets[i+1]):
                value=pair(vertices,q,h,elements,shifts,i,p)
                for j in range(wp.static(count)):
                    updated=total[j]+value[j]
                    if wp.abs(total[j])>=wp.abs(value[j]):correction[j]+=(total[j]-updated)+value[j]
                    else:correction[j]+=(value[j]-updated)+total[j]
                    total[j]=updated
        for j in range(wp.static(count)):out[i,wp.static(entries[j][0])]=total[j]+correction[j]

    @wp.kernel(module='unique',enable_backward=False,module_options=module_options)
    def pairs(vertices:wp.array3d(dtype=real),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
              queries:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
              live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
        p=wp.tid();value=sums(real(0.))
        if status[0]==0 and wp.int64(p)<live[0]:value=pair(vertices,q,h,elements,shifts,queries[p],p)
        for j in range(wp.static(count)):out[p,wp.static(entries[j][0])]=value[j]
    return SimpleNamespace(query=query,pairs=pairs,weight=weight)


def launch(batch):
    ev=batch.evaluator
    for kind,entries in groups(ev.requests,not ev.device.is_cuda):
        if batch.query_count:
            optimization_level=first_moment_optimization_level(ev,kind)
            wp.launch(kernels(ev.precision,ev.kernel,kind,entries,optimization_level).query,batch.query_count,
                inputs=[ev.geometry.elements,batch.q,batch.h,batch.offsets,batch.pe,batch.shifts,batch.status,batch.values],
                device=ev.device,block_dim=(128 if ev.precision=='float32' else 64) if ev.device.is_cuda else 256)


def integrate_pairs(batch,out):
    """Explicit pair-result consumer; never allocate or retain a pair cache."""
    from .device_buffers import require_array,reject_output_overlap
    ev=batch.evaluator
    require_array(out,(batch.count,batch.columns),ev.api.real,ev.device,'pair integrals')
    reject_output_overlap(out,(batch,ev,ev.geometry,batch.neighbors))
    for kind,entries in groups(ev.requests,not ev.device.is_cuda):
        if batch.count:
            optimization_level=first_moment_optimization_level(ev,kind)
            wp.launch(kernels(ev.precision,ev.kernel,kind,entries,optimization_level).pairs,batch.count,
                inputs=[ev.geometry.elements,batch.q,batch.h,batch.pq,batch.pe,batch.shifts,
                        batch.neighbors.live_count,batch.status,out],device=ev.device)
    # The caller consumes these outputs explicitly. Finite/gating is handled
    # by that complete consumer, as for the collected integrate_into path.


@lru_cache(None)
def sector_kernels(precision):
    from ._triangle_sector import functions
    api=functions(precision);real,vec=api.real,api.vec;vec3=metadata(precision).vec
    @wp.kernel(module='unique',enable_backward=False)
    def sector(vertices:wp.array3d(dtype=real),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
               offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
               axes:wp.array(dtype=vec3),half:wp.array(dtype=real),status:wp.array(dtype=int),out:wp.array(dtype=real)):
        i=wp.tid();total=real(0.);error=real(0.)
        axis=vec(axes[i][0],axes[i][1]);angle=half[i]
        valid=wp.isfinite(angle) and angle>=real(0.) and angle<=real(3.14159265358979323846)
        valid=valid and wp.isfinite(axes[i][0]) and wp.isfinite(axes[i][1]) and axes[i][2]==real(0.)
        if angle!=real(0.) and angle!=real(3.14159265358979323846):valid=valid and wp.dot(axis,axis)>real(0.)
        if not valid:wp.atomic_max(status,0,5)
        if status[0]==0:
            for p in range(offsets[i],offsets[i+1]):
                e=elements[p]
                value=api.sector_area(vec(vertices[e,0,0],vertices[e,0,1]),vec(vertices[e,1,0],vertices[e,1,1]),
                    vec(vertices[e,2,0],vertices[e,2,1]),vec(q[i][0]-shifts[p][0],q[i][1]-shifts[p][1]),h[i],axis,angle)
                updated=total+value
                if wp.abs(total)>=wp.abs(value):error+=(total-updated)+value
                else:error+=(value-updated)+total
                total=updated
        out[i]=total+error
        if not wp.isfinite(out[i]):wp.atomic_max(status,0,6)
    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:out[wp.tid()]=real(wp.nan)

    @wp.kernel(module='unique',enable_backward=False)
    def directional(vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec3), h: wp.array(dtype=real),
                    offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec3),
                    axes: wp.array(dtype=vec3), status: wp.array(dtype=int), out: wp.array(dtype=real)):
        i = wp.tid()
        if status[0] != 0:
            out[i] = real(wp.nan)
            return
        axis = vec(axes[i][0], axes[i][1])
        speed = wp.length(axis)
        if speed == real(0):
            return
        factor = real(0)
        for p in range(offsets[i], offsets[i+1]):
            e = elements[p]
            x = q[i]-shifts[p]
            factor = wp.max(factor, api.direction_extreme(
                vec(vertices[e,0,0], vertices[e,0,1]), vec(vertices[e,1,0], vertices[e,1,1]),
                vec(vertices[e,2,0], vertices[e,2,1]), vec(x[0], x[1]), h[i], axis))
            if factor == real(1):
                break
        out[i] = wp.max(out[i], speed*factor)

    return SimpleNamespace(sector=sector,gate=gate,directional=directional)
