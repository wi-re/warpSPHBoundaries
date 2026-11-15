"""Typed device preparation behind Geometry; no host physical arithmetic."""
from functools import lru_cache
from types import SimpleNamespace
from numbers import Integral
import warp as wp
from .device_buffers import require_array
from .wp_func import functions


@lru_cache(None)
def kernels(precision,dimension=2,measure='volume'):
    api=functions(precision); real,vec=api.real,api.vec
    condition_limit=1.e4 if precision=='float32' else 1.e8

    @wp.kernel(module='unique', enable_backward=False)
    def prepare(source: wp.array3d(dtype=real),vertices: wp.array3d(dtype=real),
                facets: wp.array2d(dtype=vec),starts: wp.array(dtype=int),
                origins: wp.array(dtype=vec),pivots: wp.array(dtype=int),
                lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),status: wp.array(dtype=int)):
        e=wp.tid()
        a=vec(source[e,0,0],source[e,0,1],real(0.0))
        b=vec(source[e,1,0],source[e,1,1],real(0.0))
        c=vec(source[e,2,0],source[e,2,1],real(0.0))
        valid=bool(True)
        for j in range(3):
            for k in range(2):
                value=source[e,j,k];vertices[e,j,k]=value
                valid=valid and wp.isfinite(value)
        u=b-a;v=c-a
        scale=wp.max(wp.max(wp.abs(u[0]),wp.abs(u[1])),wp.max(wp.abs(v[0]),wp.abs(v[1])))
        valid=valid and wp.isfinite(scale) and scale>real(0.0)
        determinant=real(0.0)
        if valid:
            uu=u/scale;vv=v/scale
            determinant=uu[0]*vv[1]-uu[1]*vv[0]
            valid=wp.isfinite(determinant) and determinant!=real(0.0)
        origins[e]=a
        pivots[e]=0
        if determinant<real(0.0):
            temp=a;a=c;c=temp
            pivots[e]=2
        for face in range(3):
            p=a;q=b
            if face==1:p=b;q=c
            if face==2:p=c;q=a
            facets[3*e+face,0]=p;facets[3*e+face,1]=q;facets[3*e+face,2]=q
        starts[e]=3*e
        if e==0:starts[source.shape[0]]=3*source.shape[0]
        lo=vec(real(0.0));hi=vec(real(0.0))
        for k in range(2):
            lo[k]=wp.min(a[k],wp.min(b[k],c[k]));hi[k]=wp.max(a[k],wp.max(b[k],c[k]))
        if not valid:
            wp.atomic_max(status,0,4)
            lo=vec(real(0.0));hi=lo
        lower[e]=lo;upper[e]=hi
    @wp.kernel(module='unique',enable_backward=False)
    def prepare3(source: wp.array3d(dtype=real),vertices: wp.array3d(dtype=real),
                 origins: wp.array(dtype=vec),lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),
                 spans: wp.array(dtype=real),minimum_span: wp.array(dtype=real),status: wp.array(dtype=int)):
        e=wp.tid();a=vec(source[e,0,0],source[e,0,1],source[e,0,2]);lo=a;hi=a
        valid=bool(True);scale=real(0.0)
        for i in range(source.shape[1]):
            for j in range(3):
                value=source[e,i,j];vertices[e,i,j]=value
                valid=valid and wp.isfinite(value)
                lo[j]=wp.min(lo[j],value);hi[j]=wp.max(hi[j],value)
                scale=wp.max(scale,wp.abs(value-a[j]))
        origins[e]=a;lower[e]=lo;upper[e]=hi
        span=wp.max(hi[0]-lo[0],wp.max(hi[1]-lo[1],hi[2]-lo[2]));spans[e]=span
        wp.atomic_min(minimum_span,0,span)
        valid=valid and wp.isfinite(scale) and scale>real(0.0) and wp.isfinite(span)
        if valid:
            u=(vec(source[e,1,0],source[e,1,1],source[e,1,2])-a)/scale
            v=(vec(source[e,2,0],source[e,2,1],source[e,2,2])-a)/scale
            # Frobenius norm condition bound, without subtracting eigenvalues.
            area=wp.cross(u,v)
            if wp.static(measure=='surface'):
                largest=wp.dot(u,u)+wp.dot(v,v)
                determinant=wp.length(area)
                valid=determinant>real(0.0) and largest<=real(condition_limit)*determinant
            else:
                w=(vec(source[e,3,0],source[e,3,1],source[e,3,2])-a)/scale
                determinant=wp.abs(wp.dot(area,w))
                norm=wp.sqrt(wp.dot(u,u)+wp.dot(v,v)+wp.dot(w,w))
                adj=wp.sqrt(wp.dot(area,area)+wp.dot(wp.cross(v,w),wp.cross(v,w))+wp.dot(wp.cross(w,u),wp.cross(w,u)))
                valid=determinant>real(0.0) and norm*adj<=real(condition_limit)*determinant
        if not valid:wp.atomic_max(status,0,4)
    return SimpleNamespace(prepare=prepare,prepare3=prepare3)


@lru_cache(None)
def coefficient_guard(precision):
    real=functions(precision).real
    @wp.kernel(module='unique',enable_backward=False)
    def guard(coefficients: wp.array3d(dtype=real),status: wp.array(dtype=int)):
        e,a,c=wp.tid()
        if not wp.isfinite(coefficients[e,a,c]):wp.atomic_max(status,0,4)
    return guard


def initialize(geometry, elements, dimension, measure):
    if not isinstance(dimension,Integral) or not isinstance(measure,str):raise ValueError('dimension and measure must be static integer/string metadata')
    if (dimension,measure) not in ((2,'volume'),(3,'volume'),(3,'surface')):
        raise NotImplementedError('typed preparation supports 2D triangles, 3D tetrahedra and 3D surface triangles')
    tail=(4,3) if (dimension,measure)==(3,'volume') else (3,dimension)
    if elements.dtype not in (wp.float32,wp.float64) or elements.ndim!=3 or elements.shape[1:]!=tail:
        raise ValueError(f'device elements must have shape (element_count,{tail[0]},{tail[1]}) and scalar float32/float64 dtype')
    precision='float32' if elements.dtype==wp.float32 else 'float64'
    require_array(elements,elements.shape,elements.dtype,elements.device,'elements')
    n=elements.shape[0]
    if n> (2**31-1)//3:raise OverflowError('triangle topology exceeds int32 indexing')
    api=functions(precision);kw=dict(device=elements.device)
    geometry.device_resident=True;geometry.device=elements.device;geometry.precision=precision
    geometry.dimension=dimension;geometry.measure=measure;geometry.element_count=n
    geometry.revision=object()  # Layout identity; numerical updates use device generations.
    geometry.elements=wp.empty(elements.shape,dtype=api.real,**kw)
    geometry.facets=wp.empty((3*n if dimension==2 else 0,3),dtype=api.vec,**kw)
    geometry.starts=wp.zeros(n+1 if dimension==2 else 0,dtype=int,**kw)
    geometry.origins=wp.empty(n,dtype=api.vec,**kw)
    geometry.guard_pivots=wp.empty(n if dimension==2 else 0,dtype=int,**kw)
    geometry.lower=wp.empty(n,dtype=api.vec,**kw);geometry.upper=wp.empty_like(geometry.lower)
    geometry.status=wp.zeros(1,dtype=int,**kw)
    geometry.generation=wp.zeros(1,dtype=wp.int64,**kw)
    geometry.spans=wp.empty(n,dtype=api.real,**kw)
    geometry.minimum_span=wp.full(1,float('inf'),dtype=api.real,**kw)
    update(geometry,elements)
    geometry.array_bytes=sum(getattr(geometry,name).capacity for name in (
        'elements','facets','starts','origins','guard_pivots','lower','upper','status','spans','minimum_span','generation'))


def update(geometry,elements):
    require_array(elements,geometry.elements.shape,geometry.elements.dtype,geometry.device,'elements')
    from ._device_lifetime import advance
    wp.launch(advance,1,inputs=[geometry.generation],device=geometry.device)
    geometry.status.zero_();geometry.minimum_span.fill_(float('inf'))
    n=geometry.element_count
    if not n:return
    kw=dict(device=geometry.device);api=kernels(geometry.precision,geometry.dimension,geometry.measure)
    if geometry.dimension==2:
        wp.launch(api.prepare,n,inputs=[elements,geometry.elements,geometry.facets,geometry.starts,
                  geometry.origins,geometry.guard_pivots,geometry.lower,geometry.upper,geometry.status],**kw)
        from .evaluate import geometry_guard_function
        wp.launch(geometry_guard_function(geometry.precision),n,inputs=[geometry.facets,geometry.starts,geometry.guard_pivots,
                  geometry.spans,geometry.minimum_span,geometry.status],**kw)
    else:
        wp.launch(api.prepare3,n,inputs=[elements,geometry.elements,geometry.origins,geometry.lower,geometry.upper,
                  geometry.spans,geometry.minimum_span,geometry.status],**kw)


@lru_cache(None)
def pose_kernel(precision,dimension):
    api=functions(precision);real,vec=api.real,api.vec
    tolerance=64*(2**-23 if precision=='float32' else 2**-52)
    @wp.kernel(module='unique',enable_backward=False)
    def transform(source: wp.array3d(dtype=real),rotation: wp.array3d(dtype=real),translation: wp.array2d(dtype=real),out: wp.array3d(dtype=real)):
        e=wp.tid();valid=bool(True)
        for i in range(dimension):
            valid=valid and wp.isfinite(translation[e,i])
            for j in range(dimension):
                value=real(0.0)
                for k in range(dimension):value=value+rotation[e,k,i]*rotation[e,k,j]
                target=real(0.0)
                if i==j:target=real(1.0)
                valid=valid and wp.isfinite(value) and wp.abs(value-target)<=real(tolerance)
        # Reject reflections; this API is a rigid pose, not an affine deformation.
        a=vec(rotation[e,0,0],rotation[e,1,0],real(0.0));b=vec(rotation[e,0,1],rotation[e,1,1],real(0.0))
        determinant=a[0]*b[1]-a[1]*b[0]
        if wp.static(dimension==3):
            a[2]=rotation[e,2,0];b[2]=rotation[e,2,1]
            determinant=wp.dot(wp.cross(a,b),vec(rotation[e,0,2],rotation[e,1,2],rotation[e,2,2]))
        valid=valid and determinant>real(0.0)
        for v in range(source.shape[1]):
            x=vec(real(0.0))
            for k in range(dimension):x[k]=source[e,v,k]
            for j in range(dimension):
                value=translation[e,j]
                for k in range(dimension):value=value+rotation[e,j,k]*x[k]
                if not valid:value=real(wp.nan)
                out[e,v,j]=value
    return transform


def update_pose(geometry,reference,rotation,translation):
    n=geometry.element_count;d=geometry.dimension;real=geometry.elements.dtype;device=geometry.device
    for a,shape,name in ((reference,geometry.elements.shape,'reference vertices'),(rotation,(n,d,d),'rotation'),(translation,(n,d),'translation')):
        require_array(a,shape,real,device,name)
    if n:wp.launch(pose_kernel(geometry.precision,d),n,inputs=[reference,rotation,translation,geometry.elements],device=device)
    update(geometry,geometry.elements)
