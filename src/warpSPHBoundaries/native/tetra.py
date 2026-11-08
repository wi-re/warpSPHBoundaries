"""Native controlled tetrahedral quadrature with frozen host-prepared rules."""
import numpy as np
import torch
from ..fluxbridge.tet_plan import QuadratureData,arrays
from .general import Evaluator
from .device_search import DeviceSearch
from ._tet_build import tet_build

class TetraEvaluator(Evaluator):
    def __init__(self,geometry,requests,*,kernel='w2',precision='float64',device='cpu',compact=False,method='tet_quadrature',nodes=16,preparation='host',search='host'):
        if precision not in ('float32','float64'):raise ValueError('tet quadrature supports ordinary fp32/fp64 only')
        if not isinstance(nodes,int) or not 8<=nodes<=64:raise ValueError('quadrature nodes must be in [8,64]')
        if method!='tet_quadrature':raise ValueError('explicit tet quadrature required')
        if preparation!='host':raise NotImplementedError('Native device angular-panel preparation follows host-rule qualification')
        if geometry.dimension!=3 or geometry.measure!='volume' or any(v.shape!=(4,3) for v in geometry.elements):raise ValueError('tet quadrature requires 3D volume tetrahedra')
        if search not in ('host','device'):raise ValueError('search must be host or device')
        self.geometry,self.device,self.precision,self.method=geometry,torch.device(device),precision,method
        self.nodes,self.preparation,self.search=nodes,preparation,search;self.dtype=torch.float32 if precision=='float32' else torch.float64
        self.host_plan=QuadratureData(3,tuple(requests),kernel,geometry.measure,compact=compact)
        self.device_search=DeviceSearch(geometry,device=self.device) if search=='device' else None
        self.coordinate_origin=geometry.facets[0,0].copy() if len(geometry.facets) else np.zeros(3)
        self.element_origins=np.array([v[0] for v in geometry.elements]).reshape(-1,3)
        owners=np.repeat(np.arange(len(geometry.elements)),np.diff(geometry.starts));local=geometry.facets-self.element_origins[owners,None,:]
        if precision=='float32' and not np.isfinite(local.astype(np.float32)).all():raise ValueError('geometry exceeds finite fp32 storage range')
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=self.device,dtype=self.dtype if dtype is None else dtype)
        self.facets=tensor(local);self.starts=tensor(geometry.starts,torch.int32);self.scales=tensor([r.scale for r in self.host_plan.requests],torch.int32)
        self.plan=tuple(tensor(a,torch.int32 if a.dtype==np.int32 else self.dtype) for a in arrays(self.host_plan));self.width=len(self.host_plan.requests);self.dimensions=[3,0,int(compact)]
        self.api=tet_build(precision);self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
        self.accuracy_status='convergence-checked tetrahedral quadrature; no certified global error bound'
    def _batch(self,q,h,neighbors):return TetraBatch(self,q,h,neighbors)

class TetraBatch:
    def __init__(self,evaluator,queries,supports,neighbors,columns=None):
        ev=evaluator;self.evaluator=ev;self.queries=queries.copy();self.supports=supports.copy();self.neighbors=neighbors;self.count=len(neighbors.query)
        self.columns=len(ev.host_plan.requests) if columns is None else columns;self.is_field_batch=columns is not None;self.quadrature_bytes=0
        pad=lambda a:np.pad(a,((0,0),(0,3-a.shape[1])))
        relative=pad(queries[neighbors.query])-pad(neighbors.shift)-ev.element_origins[neighbors.element]
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=ev.dtype if dtype is None else dtype)
        self.evaluation_queries=tensor(relative);self.h=tensor(supports);self.pq=tensor(neighbors.query,torch.int32);self.pe=tensor(neighbors.element,torch.int32);self.offsets=tensor(neighbors.offsets,torch.int32)
        self.work=torch.empty((self.count,ev.width),device=ev.device,dtype=ev.dtype);self.pairs=torch.empty((self.count,self.columns),device=ev.device,dtype=ev.dtype);self.values=torch.zeros((len(queries),self.columns),device=ev.device,dtype=ev.dtype)
        self.ready=None
        if ev.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))
        from .tet_preparation import bind
        bind(self)
    @property
    def tensors(self):return runtime(self,self.integration_plan,self.work,self.pairs)
    @property
    def bytes(self):return sum(a.numel()*a.element_size() for a in self.tensors[:8])+self.quadrature_bytes
    def launch(self):
        ev=self.evaluator;data=self.tensors;wait(self,self.integration_plan,data)
        ev.api.launch(data,ev.dimensions);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()

def runtime(batch,plan,work,pairs):
    return (batch.evaluation_queries,batch.h,batch.pq,batch.pe,batch.offsets,work,pairs,batch.values,batch.evaluator.scales,*plan.tensors)

def field_runtime(batch,plan,work,pairs):
    owner=batch.owner
    return (*runtime(batch,plan,work,pairs),owner.terms,owner.factors,owner.coefficients,owner.term_offsets,batch.field_weights,batch.field_weight_errors)

def wait(batch,plan,tensors):
    ev=batch.evaluator
    if ev.device.type=='cuda':
        stream=torch.cuda.current_stream(ev.device)
        for ready in (ev.ready,batch.ready,plan.ready,getattr(getattr(batch,'owner',None),'ready',None),getattr(getattr(batch,'owner',None),'tet_ready',None),getattr(batch,'field_ready',None)):
            if ready is not None:stream.wait_event(ready)
        for tensor in tensors:tensor.record_stream(stream)

def launch_field(batch):
    data=field_runtime(batch,batch.integration_plan,batch.work,batch.pairs);wait(batch,batch.integration_plan,data)
    batch.evaluator.api.field_launch(data,batch.evaluator.dimensions,True);return batch.values
