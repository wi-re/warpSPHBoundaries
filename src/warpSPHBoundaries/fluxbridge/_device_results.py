"""Finite-result guard and transactional gating for assembled device outputs."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp


@lru_cache(None)
def kernels(precision):
    real=getattr(wp,precision)
    @wp.struct
    class Outputs:
        a:wp.array(dtype=real)
        b:wp.array(dtype=real)
        c:wp.array(dtype=real)
        d:wp.array(dtype=real)
        e:wp.array(dtype=real)
        f:wp.array(dtype=real)

    @wp.func
    def valid(x:wp.array(dtype=real),i:int):
        return i>=x.shape[0] or wp.isfinite(x[i])

    @wp.func
    def poison(x:wp.array(dtype=real),i:int):
        if i<x.shape[0]:x[i]=real(wp.nan)

    @wp.kernel(module='unique',enable_backward=False)
    def finite(out:Outputs,status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            if not (valid(out.a,i) and valid(out.b,i) and valid(out.c,i) and valid(out.d,i) and valid(out.e,i) and valid(out.f,i)):
                wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:Outputs,status:wp.array(dtype=int)):
        if status[0]!=0:
            i=wp.tid();poison(out.a,i);poison(out.b,i);poison(out.c,i);poison(out.d,i);poison(out.e,i);poison(out.f,i)
    return SimpleNamespace(Outputs=Outputs,finite=finite,gate=gate)


class DeviceResults:
    """Borrow output views; no numerical scratch or per-action allocation."""
    def __init__(self,arrays,precision,device):
        self.api=kernels(precision);self.device=device;self.bundle=self.api.Outputs()
        real=getattr(wp,precision);empty=wp.empty(0,dtype=real,device=device)
        self.count=max((a.size*wp.types.type_size_in_bytes(a.dtype)//wp.types.type_size_in_bytes(real) for a in arrays),default=0)
        if len(arrays)>6:raise ValueError('at most six assembled output arrays')
        for i,name in enumerate(('a','b','c','d','e','f')):
            value=arrays[i].flatten().view(real).flatten() if i<len(arrays) else empty
            setattr(self.bundle,name,value)

    def run(self,status):
        if self.count:
            wp.launch(self.api.finite,self.count,inputs=[self.bundle,status],device=self.device)
            wp.launch(self.api.gate,self.count,inputs=[self.bundle,status],device=self.device)
