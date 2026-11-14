"""Typed device preparation behind Geometry; no host physical arithmetic."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .device_buffers import require_array
from .wp_func import functions


@lru_cache(None)
def kernels(precision):
    api=functions(precision); real,vec=api.real,api.vec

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
    return SimpleNamespace(prepare=prepare)


@lru_cache(None)
def coefficient_guard(precision):
    real=functions(precision).real
    @wp.kernel(module='unique',enable_backward=False)
    def guard(coefficients: wp.array3d(dtype=real),status: wp.array(dtype=int)):
        e,a,c=wp.tid()
        if not wp.isfinite(coefficients[e,a,c]):wp.atomic_max(status,0,4)
    return guard


def initialize(geometry, elements, dimension, measure):
    if dimension!=2 or measure!='volume':
        raise NotImplementedError('device Geometry currently prepares 2D triangle area meshes only')
    if elements.dtype not in (wp.float32,wp.float64) or elements.ndim!=3 or elements.shape[1:]!=(3,2):
        raise ValueError('device triangle elements must have shape (element_count,3,2) and scalar float32/float64 dtype')
    precision='float32' if elements.dtype==wp.float32 else 'float64'
    require_array(elements,elements.shape,elements.dtype,elements.device,'elements')
    n=elements.shape[0]
    if n> (2**31-1)//3:raise OverflowError('triangle topology exceeds int32 indexing')
    api=functions(precision);kw=dict(device=elements.device)
    geometry.device_resident=True;geometry.device=elements.device;geometry.precision=precision
    geometry.dimension=dimension;geometry.measure=measure;geometry.element_count=n
    geometry.revision=object()  # Immutable owned snapshot, never an address/hash cache.
    geometry.elements=wp.empty(elements.shape,dtype=api.real,**kw)
    geometry.facets=wp.empty((3*n,3),dtype=api.vec,**kw)
    geometry.starts=wp.zeros(n+1,dtype=int,**kw)
    geometry.origins=wp.empty(n,dtype=api.vec,**kw)
    geometry.guard_pivots=wp.empty(n,dtype=int,**kw)
    geometry.lower=wp.empty(n,dtype=api.vec,**kw);geometry.upper=wp.empty_like(geometry.lower)
    geometry.status=wp.zeros(1,dtype=int,**kw)
    if n:
        wp.launch(kernels(precision).prepare,n,inputs=[elements,geometry.elements,geometry.facets,geometry.starts,
                  geometry.origins,geometry.guard_pivots,geometry.lower,geometry.upper,geometry.status],**kw)
    from .evaluate import geometry_guard_function
    geometry.spans=wp.empty(n,dtype=api.real,**kw)
    geometry.minimum_span=wp.full(1,float('inf'),dtype=api.real,**kw)
    if n:
        wp.launch(geometry_guard_function(precision),n,inputs=[geometry.facets,geometry.starts,geometry.guard_pivots,
                  geometry.spans,geometry.minimum_span,geometry.status],**kw)
    geometry.array_bytes=sum(getattr(geometry,name).capacity for name in (
        'elements','facets','starts','origins','guard_pivots','lower','upper','status','spans','minimum_span'))
