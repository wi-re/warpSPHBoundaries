"""Ordinary selected-precision conditioned polygon boundary primals."""
import numpy as np
import torch
from ..fluxbridge.conditioned_plan import ConditionedData,arrays
from .general import Evaluator
from .device_search import DeviceSearch
from ._conditioned_build import conditioned_build

class ConditionedEvaluator(Evaluator):
    def __init__(self,geometry,requests,*,kernel='w2',precision='float64',device='cpu',compact=False,method='conditioned_boundary',nodes=16,preparation='host',search='host'):
        if precision not in ('float32','float64'):raise ValueError('conditioned quadrature supports ordinary fp32/fp64 only')
        if not isinstance(nodes,int) or not 8<=nodes<=64:raise ValueError('quadrature nodes must be an integer in [8,64]')
        if method!='conditioned_boundary' or preparation!='host':raise ValueError('conditioned boundary uses explicit host preparation')
        if search not in ('host','device'):raise ValueError('search must be host or device')
        self.geometry,self.device,self.precision,self.method=geometry,torch.device(device),precision,method
        self.nodes,self.preparation,self.search=nodes,preparation,search
        self.host_plan=ConditionedData(geometry.dimension,tuple(requests),kernel,geometry.measure,compact=compact)
        self.dtype=torch.float32 if precision=='float32' else torch.float64
        self.device_search=DeviceSearch(geometry,device=self.device) if search=='device' else None
        self.coordinate_origin=geometry.facets[0,0].copy() if len(geometry.facets) else np.zeros(3)
        self.element_origins=np.array([np.pad(v[0],(0,3-geometry.dimension)) for v in geometry.elements]).reshape(-1,3)
        owners=np.repeat(np.arange(len(geometry.elements)),np.diff(geometry.starts));local_facets=geometry.facets-self.element_origins[owners,None,:]
        if precision=='float32' and not np.isfinite(local_facets.astype(np.float32)).all():raise ValueError('geometry exceeds finite fp32 storage range')
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=self.device,dtype=self.dtype if dtype is None else dtype)
        self.facets=tensor(local_facets);self.starts=tensor(geometry.starts,torch.int32);self.scales=tensor([r.scale for r in self.host_plan.requests],torch.int32)
        self.plan=tuple(tensor(a,torch.int32 if a.dtype==np.int32 else self.dtype) for a in arrays(self.host_plan,nodes))
        self.width=2*len(self.host_plan.requests);self.dimensions=[2,0,int(compact)];self.api=conditioned_build(precision)
        self.static=(self.facets,self.starts,self.scales,*self.plan);self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
        self.accuracy_status='explicit conditioned boundary quadrature; finite accuracy/convergence checks required'
    def _batch(self,q,h,neighbors):return ConditionedBatch(self,q,h,neighbors)

class ConditionedBatch:
    def __init__(self,evaluator,queries,supports,neighbors,columns=None):
        ev=evaluator;self.evaluator=ev;self.queries=queries.copy();self.supports=supports.copy();self.neighbors=neighbors;self.count=len(neighbors.query)
        self.columns=len(ev.host_plan.requests) if columns is None else columns;self.is_field_batch=columns is not None;self.quadrature_bytes=0
        pad=lambda a:np.pad(a,((0,0),(0,3-a.shape[1])))
        relative=pad(queries[neighbors.query])-pad(neighbors.shift)-ev.element_origins[neighbors.element]
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=ev.dtype if dtype is None else dtype)
        self.evaluation_queries=tensor(relative);self.h=tensor(supports);self.pq=tensor(neighbors.query,torch.int32);self.pe=tensor(neighbors.element,torch.int32);self.offsets=tensor(neighbors.offsets,torch.int32)
        self.work=torch.empty((self.count,ev.width),device=ev.device,dtype=ev.dtype);self.pairs=torch.empty((self.count,self.columns),device=ev.device,dtype=ev.dtype);self.values=torch.zeros((len(queries),self.columns),device=ev.device,dtype=ev.dtype)
        self.tensors=(self.evaluation_queries,self.h,self.pq,self.pe,self.offsets,self.work,self.pairs,self.values,*ev.static);self.ready=None
        if ev.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))
    @property
    def bytes(self):return sum(t.numel()*t.element_size() for t in self.tensors[:8])
    def launch(self):
        ev=self.evaluator
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device);stream.wait_event(ev.ready);stream.wait_event(self.ready)
            for t in self.tensors:t.record_stream(stream)
        ev.api.launch(self.tensors,ev.dimensions);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
