"""Retained device storage reachable from explicit execution owners/inputs.

Pointer/shape/stride/capacity metadata only. Counts aliased allocations once;
never reads device values or claims allocator-reserved/whole-driver peak memory.
"""
from types import SimpleNamespace
from dataclasses import is_dataclass, fields
import torch
import warp as wp
from warp._src.codegen import StructInstance
from warpSPHBoundaries.fluxbridge.device_buffers import array_span


def retained_bytes(*roots,device):
    device=wp.get_device(device);pending=list(roots);seen=set();spans=[]
    while pending:
        obj=pending.pop()
        if id(obj) in seen:continue
        seen.add(id(obj))
        if isinstance(obj,wp.array):
            if obj.device==device and obj.size:
                lo,hi=array_span(obj)
                spans.append((lo,max(hi,obj.ptr+obj.capacity)))
        elif isinstance(obj,torch.Tensor):
            if str(obj.device)==str(device) and obj.numel():
                storage=obj.untyped_storage()
                spans.append((storage.data_ptr(),storage.data_ptr()+storage.nbytes()))
        elif is_dataclass(obj) and not isinstance(obj,type):
            pending.extend(vars(obj).values() if hasattr(obj,'__dict__') else
                           (getattr(obj,f.name) for f in fields(obj)))
        elif isinstance(obj,dict):pending.extend(obj.values())
        elif isinstance(obj,(tuple,list)):pending.extend(obj)
        elif isinstance(obj,StructInstance):
            # Warp-generated instances live in warp._src.codegen, even when
            # their declaration belongs to this package (for example Plan).
            pending.extend(getattr(obj,name) for name in obj._cls.vars)
        elif isinstance(obj,SimpleNamespace) or type(obj).__module__.startswith(('warpSPHBoundaries.','warpSPHCore.')):
            if hasattr(obj,'__dict__'):pending.extend(vars(obj).values())
    total=0;end=0
    for lo,hi in sorted(spans):
        total+=max(0,hi-max(lo,end));end=max(end,hi)
    return total
