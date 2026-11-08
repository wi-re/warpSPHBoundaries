"""Native conditioned triangle rule with unchanged adaptive panels and diagnostics."""
from functools import lru_cache
import torch
from ..edge.triangle_plan import host_plan
from ._build import build

class TrianglePlan:
    def __init__(self,kernel,device):
        arrays,self.origin_hi=host_plan(kernel)
        self.arrays=tuple(torch.as_tensor(a,device=device).clone() for a in arrays)
        self.ready=None
        if self.arrays[0].is_cuda:
            self.ready=torch.cuda.Event(external=True)
            self.ready.record(torch.cuda.current_stream(device))
        build('triangle')

    def wait(self,device):
        if self.ready is not None:
            stream=torch.cuda.current_stream(device);stream.wait_event(self.ready)
            for t in self.arrays:t.record_stream(stream)

@lru_cache(None)
def _plan(kernel,device):return TrianglePlan(kernel,device)

def channels(vertices,positions,supports,metadata,kernel,background=0,valid=None,tolerance=2e-12,max_panels=4096):
    if tolerance<=0 or max_panels<1:raise ValueError('positive tolerance and max_panels required')
    if any(x.requires_grad or torch.autograd.forward_ad.unpack_dual(x).tangent is not None for x in (vertices,positions,supports)):
        raise NotImplementedError('Native conditioned triangle derivatives are not implemented')
    device=positions.device;N=len(positions)
    if positions.shape!=(N,2) or supports.shape!=(N,) or (metadata is not None and vertices.shape!=(3,2)):raise ValueError('Expected triangle[3,2], positions[N,2] and supports[N]')
    values=torch.zeros((N,12),dtype=torch.float64,device=device);estimate=torch.zeros_like(values);status=torch.zeros(N,dtype=torch.int32,device=device)
    if metadata is not None and N:
        order,area2,sign=metadata;plan=_plan(kernel,str(device));plan.wait(device)
        valid=torch.ones(N,dtype=torch.int32,device=device) if valid is None else valid.to(device=device,dtype=torch.int32).contiguous()
        inputs=[positions.to(torch.float64).contiguous(),supports.to(torch.float64).contiguous(),valid,vertices.to(device=device,dtype=torch.float64).contiguous(),*plan.arrays,values,estimate,status]
        build('triangle').triangle_channels(inputs,[*order,int(max_panels)],[area2,sign,float(background),plan.origin_hi,float(tolerance)])
    return values,estimate,status
