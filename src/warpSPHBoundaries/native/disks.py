"""Additive native disk arrays with explicit frozen periodic CSR preparation."""
import numpy as np
import torch
from ..fluxbridge.disk_geometry import DiskGeometry
from ..fluxbridge.geometry import adjacency,queries_and_supports
from .reduced import DiskQuadratureEvaluator
from .weighted import WeightedDiskEvaluator
from .device_search import DeviceSearch
from ._build import build

class DiskArrayEvaluator:
    def __init__(self,centres,radii,requests=None,*,kernel='w2',precision='float64',nodes=24,device='cpu',search='host',method='circle_quadrature'):
        if search not in ('host','device'):raise ValueError('search must be host or device')
        if method not in ('circle_quadrature','volume_quadrature'):raise ValueError('unknown disk integration method')
        self.geometry=DiskGeometry(centres,radii)
        factory=DiskQuadratureEvaluator if method=='circle_quadrature' else WeightedDiskEvaluator
        self.primitive=factory(requests,kernel=kernel,precision=precision,nodes=nodes,device=device)
        self.device,self.precision=self.primitive.device,precision
        self.kernel,self.nodes,self.method=kernel,nodes,self.primitive.method
        self.device_search=DeviceSearch(self.geometry,device=self.device) if search=='device' else None
        self.search,self.requests,self.accuracy_status=search,self.primitive.requests,self.primitive.accuracy_status
        self.api=build('reduce')
    def prepare(self,queries,supports,*,neighbors=None,periods=None,exhaustive=False):
        for value in (queries,supports):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native disk-array backwards are not implemented')
        q,h=queries_and_supports(self.geometry,queries,supports)
        if neighbors is None:
            neighbors=self.device_search.prepare(q,h,periods=periods) if self.device_search is not None and not exhaustive else adjacency(self.geometry,q,h,periods=periods,exhaustive=exhaustive)
        neighbors.validate(self.geometry,q,h)
        if periods is not None and tuple(periods)!=neighbors.periodic:raise ValueError('adjacency periodicity does not match request')
        e,qi=neighbors.element,neighbors.query;delta=q[qi]-neighbors.shift-self.geometry.centres[e]
        lengths=np.hypot(delta[:,0],delta[:,1]);normals=np.zeros_like(delta);normals[:,0]=1.
        np.divide(delta,lengths[:,None],out=normals,where=lengths[:,None]>0)
        radii=self.geometry.radii[e];primitive=self.primitive.prepare(lengths-radii,normals,h[qi],radii=radii)
        batch=DiskArrayBatch(self,q,h,neighbors,primitive)
        if hasattr(primitive,'quadrature'):
            batch._reduce()
            if not np.isfinite(batch.numpy()).all():raise ValueError('disk-array physical sum exceeds finite precision storage')
        return batch
    def evaluate(self,queries,supports,**options):
        b=self.prepare(queries,supports,**options)
        if not hasattr(b,'quadrature'):b.launch()
        return b.numpy()
    def iter_evaluate(self,queries,supports,**options):
        from ..fluxbridge.streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)
    def evaluate_streamed(self,queries,supports,**options):
        from ..fluxbridge.streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)

class DiskArrayBatch:
    def __init__(self,evaluator,queries,supports,neighbors,primitive):
        e=evaluator;self.evaluator=e;self.neighbors=neighbors;self.primitive=primitive
        self.queries=queries.copy();self.supports=supports.copy();self.count=len(neighbors.query)
        self.offsets=torch.tensor(neighbors.offsets.copy(),device=e.device,dtype=torch.int32)
        self.values=torch.empty((len(queries),len(e.requests)),device=e.device,dtype=e.primitive.dtype);self.ready=None
        if hasattr(primitive,'quadrature'):self.quadrature=dict(primitive.quadrature)
        if e.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(e.device))
    @property
    def bytes(self):return self.primitive.bytes+(self.offsets.numel()*self.offsets.element_size())+(self.values.numel()*self.values.element_size())
    def launch(self):
        self.primitive.launch();return self._reduce()
    def _reduce(self):
        e=self.evaluator
        if e.device.type=='cuda':
            stream=torch.cuda.current_stream(e.device);stream.wait_event(self.ready)
            for tensor in (self.offsets,self.values,self.primitive.values):tensor.record_stream(stream)
        e.api.csr_reduce(self.offsets,self.primitive.values,self.values);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
