"""Native fixed disk slots and unchanged piecewise Chebyshev table channels."""
from functools import lru_cache
import numpy as np
import torch
from ..edge.disktables import load_disk_tables
from ._build import build
from .edge import _precision


def _no_derivatives(tensors):
    if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in tensors):
        raise NotImplementedError('Native disk derivatives are not implemented')

class _Ready:
    def record(self,arrays):
        self.arrays=tuple(arrays);self.ready=None
        if self.arrays[0].is_cuda:
            self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.arrays[0].device))
        build('disk')
    def wait(self):
        if self.ready is not None:
            stream=torch.cuda.current_stream(self.arrays[0].device);stream.wait_event(self.ready)
            for t in self.arrays:t.record_stream(stream)

class DiskIndex(_Ready):
    def __init__(self,centres,radii,start,items,lo0,lo1,cell,nx,ny,K):
        self.record((centres,radii,start,items));self.dimensions=[nx,ny,K];self.scalars=[lo0,lo1,cell]
    def evaluate(self,positions,supports,valid,slots):
        _no_derivatives((positions,supports,*self.arrays[:2]));self.wait()
        build('disk').disk_slots([positions,supports,valid,*self.arrays,slots],self.dimensions,self.scalars)

class DiskPlan(_Ready):
    def __init__(self,kernels,device,precision):
        self.dtype=_precision(precision);self.device=torch.device(device)
        if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm native disk plans before CUDA capture')
        blocks=[];cfg=None
        for kernel in kernels:
            S,L,c=load_disk_tables(kernel)
            if cfg is not None and cfg!=c:raise ValueError('disk tables of different resolution in one launch')
            cfg=c;blocks.append(np.concatenate([S.reshape(-1),L.reshape(-1)]))
        if not blocks:raise ValueError('Native disk plan requires at least one kernel')
        self.cfg=cfg;self.groups=len(blocks)
        self.record((torch.tensor(np.concatenate(blocks),device=device,dtype=self.dtype),torch.arange(self.groups,device=device,dtype=torch.int32)*len(blocks[0])))

@lru_cache(None)
def _plan(kernels,device,precision):return DiskPlan(kernels,device,precision)

def disk_channels(slot_q,slot_m,positions,supports,centres,radii,kernels,device='cpu',as_float64=False,*,precision=None,_fixed=False):
    dtype=_precision(precision);device=torch.device(device)
    if dtype==torch.float32:
        raise NotImplementedError('Native FP32 disk tables are not qualified against the existing independent accuracy budgets')
    _no_derivatives(tuple(t for t in (slot_q,slot_m,positions,supports,centres,radii) if isinstance(t,torch.Tensor)))
    def integer(t):
        a=torch.as_tensor(t,device=device)
        if a.dtype not in (torch.int32,torch.int64) and a.numel():raise ValueError('Disk slots must use integer indices')
        return a.to(torch.int32 if _fixed else torch.int64).contiguous()
    q,m=map(integer,(slot_q,slot_m));x,h,c,rad=[torch.as_tensor(t,device=device,dtype=dtype).contiguous() for t in (positions,supports,centres,radii)]
    if q.ndim!=1 or m.shape!=q.shape or x.ndim!=2 or x.shape[1]!=2 or h.shape!=(len(x),) or c.ndim!=2 or c.shape[1]!=2 or rad.shape!=(len(c),):raise ValueError('Invalid native disk geometry/slot shape')
    if not _fixed:
        if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise NotImplementedError('Native disk eager validation cannot run during capture')
        live=m>=0
        if bool(((q[live]<0)|(q[live]>=len(x))|(m[live]>=len(c))).any()):raise ValueError('Live disk slot is out of range')
        if any(not bool(torch.isfinite(t).all()) for t in (x,h,c,rad)) or bool((h<=0).any()) or bool((rad<=0).any()):raise ValueError('Finite disk geometry and positive supports/radii required')
    q,m=q.to(torch.int32),m.to(torch.int32)
    plan=_plan(tuple(kernels),str(device),str(dtype).removeprefix('torch.'));plan.wait();P=len(q)
    tmp=torch.zeros((P,plan.groups*5),device=device,dtype=dtype);out=torch.zeros((P,plan.groups*9),device=device,dtype=dtype)
    build('disk').disk_channels([q,m,x,h,c,rad,*plan.arrays,tmp,out],plan.cfg)
    return out.double() if as_float64 else out
