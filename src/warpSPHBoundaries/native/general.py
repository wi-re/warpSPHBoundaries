"""Native analytic, conditioned and prepared-quadrature forward providers."""
import numpy as np
import torch
from ..fluxbridge.geometry import adjacency,queries_and_supports
from ..fluxbridge.plan import AnalyticPlan
from ..fluxbridge.domain import DomainPolicy
from ._general_build import general_build

class Evaluator(DomainPolicy):
    def __new__(cls,geometry,requests,*,method='analytic',**options):
        if cls is Evaluator and method=='conditioned_boundary':
            from .conditioned import ConditionedEvaluator
            return object.__new__(ConditionedEvaluator)
        if cls is Evaluator and method=='tet_quadrature':
            from .tetra import TetraEvaluator
            return object.__new__(TetraEvaluator)
        return super().__new__(cls)
    def __init__(self,geometry,requests,*,kernel='w2',precision='float64',device='cpu',compact=False,method='analytic',nodes=16,preparation='host',search='host'):
        if precision not in ('float64','float32_compensated'):raise NotImplementedError('Native analytic batches require float64 or qualified paired float32 arithmetic')
        if method!='analytic' or preparation!='host':raise NotImplementedError('Native analytic batches currently support host-prepared analytic geometry')
        if search not in ('host','device'):raise ValueError('search must be host or device')
        self.geometry=geometry;self.device=torch.device(device);self.precision=precision;self.method=method;self.search=search;self.nodes=nodes;self.preparation=preparation
        self.device_search=None
        if search=='device':
            from .device_search import DeviceSearch
            self.device_search=DeviceSearch(geometry,device=self.device)
        self.dtype=torch.float64 if precision=='float64' else torch.float32
        self.coordinate_origin=geometry.facets[0,0].copy() if len(geometry.facets) else np.zeros(3)
        self.element_origins=np.array([np.pad(v[0],(0,3-geometry.dimension)) for v in geometry.elements]).reshape(-1,3)
        self.host_plan=AnalyticPlan(geometry.dimension,tuple(requests),kernel,geometry.measure,compact=compact)
        arrays=self.host_plan.arrays();owners=np.repeat(np.arange(len(geometry.elements)),np.diff(geometry.starts))
        local_facets=geometry.facets-self.element_origins[owners,None,:]
        if precision.startswith('float32') and not np.isfinite(local_facets.astype(np.float32)).all():raise ValueError('geometry exceeds finite fp32 storage range')
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=self.device,dtype=self.dtype if dtype is None else dtype)
        self.facets=tensor(local_facets);self.starts=tensor(geometry.starts,torch.int32)
        shift=-1 if geometry.measure=='surface' else 0
        self.scales=tensor([r.scale+shift for r in self.host_plan.requests],torch.int32)
        plan=[tensor(arrays[k],torch.int32 if arrays[k].dtype==np.int32 else self.dtype) for k in ('f','dep','fr','b','br','v','vr','offsets')]
        terms=arrays['terms'];coefficients=terms[:,2]
        if self.dtype==torch.float32:
            high=coefficients.astype(np.float32);coefficients=np.stack((high,(coefficients-high.astype(np.float64)).astype(np.float32)),axis=-1)
        else:coefficients=np.stack((coefficients,np.zeros_like(coefficients)),axis=-1)
        self.plan=tuple(plan+[tensor(terms[:,0],torch.int32),tensor(terms[:,1],torch.int32),tensor(coefficients)])
        self.width=sum(len(arrays[k]) for k in ('f','b','v'))+len(self.host_plan.requests)
        self.dimensions=[geometry.dimension,int(geometry.measure=='surface'),int(compact)]
        self.api=general_build(precision);self.static=(self.facets,self.starts,self.scales,*self.plan)
        self.ready=None
        if self.device.type=='cuda':
            self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
        self.accuracy_status='Native analytic primal; finite independent fixtures, no universal error bound'

    def _neighbors(self,q,h,*,exhaustive=False,periods=None):
        return self.device_search.prepare(q,h,periods=periods) if self.device_search is not None and not exhaustive else adjacency(self.geometry,q,h,exhaustive=exhaustive,periods=periods)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        for value in (queries,supports):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):
                raise NotImplementedError('Native analytic geometry derivatives are not implemented')
        q,h=queries_and_supports(self.geometry,queries,supports);self._check_storage(q,h)
        if neighbors is None:
            neighbors=self._neighbors(q,h,exhaustive=exhaustive,periods=periods)
        neighbors.validate(self.geometry,q,h)
        if periods is not None and tuple(periods)!=neighbors.periodic:raise ValueError('adjacency periodicity does not match the request')
        self._check_domain(q,h,neighbors)
        return self._batch(q,h,neighbors)

    def _batch(self,q,h,neighbors):
        return Batch(self,q,h,neighbors)

    def evaluate(self,queries,supports,**options):
        batch=self.prepare(queries,supports,**options);batch.launch();return batch.numpy()

    def iter_evaluate(self,queries,supports,**options):
        from ..fluxbridge.streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from ..fluxbridge.streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)

class Batch:
    def __init__(self,evaluator,queries,supports,neighbors,columns=None):
        self.evaluator=evaluator;self.queries=queries.copy();self.supports=supports.copy();self.neighbors=neighbors
        ev=evaluator;self.count=len(neighbors.query);self.columns=len(ev.host_plan.requests) if columns is None else columns;self.is_field_batch=columns is not None;self.quadrature_bytes=0
        pad=lambda a:np.pad(a,((0,0),(0,3-a.shape[1])))
        relative=pad(queries[neighbors.query])-pad(neighbors.shift)-ev.element_origins[neighbors.element]
        tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=ev.dtype if dtype is None else dtype)
        self.evaluation_queries=tensor(relative);self.h=tensor(supports);self.pq=tensor(neighbors.query,torch.int32);self.pe=tensor(neighbors.element,torch.int32);self.offsets=tensor(neighbors.offsets,torch.int32)
        self.work=torch.empty((self.count,ev.width,2),device=ev.device,dtype=ev.dtype);self.pairs=torch.empty((self.count,self.columns),device=ev.device,dtype=ev.dtype);self.values=torch.zeros((len(queries),self.columns),device=ev.device,dtype=ev.dtype)
        self.tensors=(self.evaluation_queries,self.h,self.pq,self.pe,self.offsets,self.work,self.pairs,self.values,*ev.static)
        self.ready=None
        if ev.device.type=='cuda':
            self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))

    @property
    def bytes(self):return sum(t.numel()*t.element_size() for t in self.tensors[:8])

    def launch(self):
        ev=self.evaluator
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device);stream.wait_event(ev.ready);stream.wait_event(self.ready)
            for tensor in self.tensors:tensor.record_stream(stream)
        ev.api.launch(self.tensors,ev.dimensions)
        return self.values

    def numpy(self):return self.values.cpu().numpy().copy()
