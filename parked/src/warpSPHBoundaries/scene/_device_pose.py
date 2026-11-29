"""Device packing of the existing planar Pose; no evaluator or host trigonometry."""
from functools import lru_cache
import warp as wp


def _view(value):
    if isinstance(value,wp.array):return value
    if type(value).__module__.startswith('torch'):
        return wp.from_torch(value.reshape((1,)) if value.ndim==0 else value,requires_grad=False)
    raise ValueError('device Pose requires typed Warp arrays or exact zero-copy Torch views')


def _require(value,shape,dtype,device,name):
    if value.shape!=shape or value.dtype!=dtype or value.device!=device or not value.is_contiguous:
        raise ValueError(f'{name} requires contiguous {dtype} {shape} on {device}')


@lru_cache(None)
def pack_kernel(precision):
    real=getattr(wp,precision);tolerance=64*(2**-23 if precision=='float32' else 2**-52)
    @wp.kernel(module='unique',enable_backward=False)
    def pack(center:wp.array(dtype=real),cosine:wp.array(dtype=real),sine:wp.array(dtype=real),
             out_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        c=cosine[0];s=sine[0]
        valid=wp.isfinite(c) and wp.isfinite(s) and wp.abs(c*c+s*s-real(1.0))<=real(tolerance)
        valid=valid and wp.isfinite(center[0]) and wp.isfinite(center[1])
        status[0]=0
        if valid:
            out_center[0]=center[0];out_center[1]=center[1]
            rotation[0,0]=c;rotation[0,1]=-s;rotation[1,0]=s;rotation[1,1]=c
        else:
            status[0]=4
            for i in range(2):
                out_center[i]=real(wp.nan)
                for j in range(2):rotation[i,j]=real(wp.nan)
    return pack


def copy_frame(pose,center,rotation,status):
    if not isinstance(center,wp.array) or center.dtype not in (wp.float32,wp.float64):
        raise ValueError('frame centre output requires a typed FP32/FP64 Warp array')
    real=center.dtype;device=center.device
    if not isinstance(pose.cs,(tuple,list)) or len(pose.cs)!=2:
        raise ValueError('device Pose requires prepared same-type (cosine,sine) arrays; host angle evaluation is unsupported')
    source=_view(pose.center);c,s=(_view(v) for v in pose.cs)
    for a,shape,dtype,name in ((source,(2,),real,'pose centre'),(c,(1,),real,'pose cosine'),(s,(1,),real,'pose sine'),
                              (center,(2,),real,'frame centre'),(rotation,(2,2),real,'frame rotation'),(status,(1,),wp.int32,'frame status')):
        if not isinstance(a,wp.array):raise ValueError(name+' requires a Warp array')
        _require(a,shape,dtype,device,name)
    # All arrays are contiguous. Exact centre aliasing is a useful no-copy case;
    # rotation/status must not overwrite a pose source or each other.
    spans=[(a.ptr,a.ptr+a.size*wp.types.type_size_in_bytes(a.dtype)) for a in (source,c,s,center,rotation,status)]
    def overlap(a,b):return a[0]<b[1] and b[0]<a[1]
    if any(overlap(spans[i],spans[j]) for i in (4,5) for j in range(i)) or any(overlap(spans[3],spans[j]) for j in (1,2)):
        raise ValueError('frame outputs must not overlap pose inputs or each other')
    if overlap(spans[3],spans[0]) and spans[3]!=spans[0]:raise ValueError('partial centre alias is unsupported')
    wp.launch(pack_kernel('float32' if real==wp.float32 else 'float64'),1,inputs=[source,c,s,center,rotation,status],device=device)
    return center,rotation
