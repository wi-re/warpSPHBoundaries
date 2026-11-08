"""Native fixed-profile solid simplex primal batches, preserving reference units."""
import numpy as np
import torch
from ..fluxbridge.solid_plan import geometry_values, BUNDLES, LABELS, EDGES, validate
from ._solid_build import solid_build


def labels(dimension,bundle):
    if dimension not in (2,3) or bundle not in BUNDLES:raise ValueError('Invalid dimension or bundle')
    result=LABELS[dimension][:(1 if bundle=='density' else dimension+1)] if bundle in ('density','pressure') else LABELS[dimension]
    if bundle in ('wcsph','wcsph_extended'):result+=('lap',)
    if bundle=='wcsph_extended':result+=tuple('m1'+a for a in 'xyz'[:dimension])+tuple('cover'+a for a in 'xyz'[:dimension])
    return result


class SolidEvaluator:
    def __init__(self,vertices,*,device='cpu',kernel='w2',precision='float64',bundle='wcsph',conditioning=None):
        conditioning=('protected' if precision=='float32' else 'raw') if conditioning is None else conditioning
        validate(precision,conditioning)
        if kernel not in ('w2','w4'):raise ValueError('Solid kernels support w2/w4')
        self.dimension,values=geometry_values(vertices,precision,conditioning)
        self.device=torch.device(device);self.dtype=getattr(torch,precision)
        if self.device.type not in ('cpu','cuda'):raise ValueError('Expected CPU/CUDA')
        if self.device.type=='cuda' and self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.kernel,self.precision,self.bundle,self.conditioning=kernel,precision,bundle,conditioning
        self.labels=labels(self.dimension,bundle)
        hi=values.astype(np.float32) if precision=='float32' else values
        self.data=torch.as_tensor(hi,device=self.device,dtype=self.dtype)
        self.low=torch.as_tensor(values-hi.astype(float),device=self.device,dtype=self.dtype) if conditioning=='protected' else torch.zeros_like(self.data)
        self.edges=torch.tensor(EDGES if self.dimension==3 else [(0,1,0,0),(1,2,0,0),(2,0,0,0)],dtype=torch.int32,device=self.device)
        from ..fluxbridge.geometry import Geometry
        raw=np.asarray(vertices,dtype=float)
        if precision=='float32':raw=raw.astype(np.float32).astype(float)
        self.geometry=Geometry(raw,self.dimension)
        self.search=None
        self.ready=None
        if self.device.type=='cuda':
            self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))

    def pair_channels(self,positions,supports,indices):
        for value in (positions,supports,indices):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):
                raise NotImplementedError('Native solid derivatives are not implemented')
        if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():
            raise NotImplementedError('Native solid eager validation cannot run during capture')
        x=torch.as_tensor(positions,device=self.device,dtype=self.dtype)
        h=torch.as_tensor(supports,device=self.device,dtype=self.dtype).contiguous()
        ids=torch.as_tensor(indices,device=self.device)
        if ids.numel() and ids.dtype not in (torch.int32,torch.int64):raise ValueError('Expected integer element indices')
        ids=ids.to(torch.int64).contiguous()
        if x.ndim!=2 or x.shape[1]!=self.dimension or h.shape!=(len(x),) or ids.shape!=(len(x),):raise ValueError('Expected pair positions [P,D], supports/indices [P]')
        if not bool(torch.isfinite(x).all() & torch.isfinite(h).all() & (h>0).all()):raise ValueError('Expected finite positions and positive supports')
        if bool(((ids<0)|(ids>=len(self.data))).any()):raise ValueError('Element index out of range')
        x=torch.nn.functional.pad(x,(0,3-self.dimension)).contiguous()
        if self.ready is not None:
            stream=torch.cuda.current_stream(self.device);stream.wait_event(self.ready)
            for value in (self.data,self.low,self.edges):value.record_stream(stream)
        op=solid_build(self.dimension,self.kernel,self.precision,self.bundle,self.conditioning)
        return op.evaluate(x,h,ids,self.data,self.low,self.edges,len(self.labels))

    def simulation(self,query_count,pair_capacity,*,periods=None):
        from .solid_step import SolidStep
        return SolidStep(self,query_count,pair_capacity,periods=periods)
