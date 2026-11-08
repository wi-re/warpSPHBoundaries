"""Native reusable primal search/moments and cached pressure contractions."""
import torch
from .search import Adjacency,Search,MAX_BYTES,array
from ._build import build
from ._solid_build import solid_build

class SolidStep:
    def __init__(self,evaluator,query_count,pair_capacity,*,periods=None):
        self.evaluator=evaluator;self.device=evaluator.device;self.labels=evaluator.labels
        if evaluator.search is None:evaluator.search=Search(evaluator.geometry,self.device)
        self.adjacency=Adjacency(evaluator.search,query_count,pair_capacity,periods=periods,precision=evaluator.precision)
        self.query_count=self.adjacency.query_count;self.pair_capacity=self.adjacency.pair_capacity
        n,k=self.query_count,self.pair_capacity;api=evaluator
        if self.adjacency.array_bytes+(len(self.labels)*(n+k)+2*n*api.dimension)*torch.tensor([],dtype=api.dtype).element_size()>MAX_BYTES:raise ValueError('Native solid workspace exceeds 1 GiB budget')
        self.pairs=torch.empty((len(self.labels),k),device=self.device,dtype=api.dtype)
        self.aggregate=torch.zeros((len(self.labels),n),device=self.device,dtype=api.dtype)
        self.contraction=torch.zeros((n,api.dimension),device=self.device,dtype=api.dtype)
        self._zero_gradient=torch.zeros_like(self.contraction)
        self.status=self.adjacency.status;self._ready=False

    @property
    def array_bytes(self):return self.adjacency.array_bytes+sum(v.numel()*v.element_size() for v in (self.pairs,self.aggregate,self.contraction,self._zero_gradient))

    def update(self,positions,supports):
        a=self.adjacency;e=self.evaluator;a.update(positions,supports)
        if e.ready is not None:
            s=torch.cuda.current_stream(self.device);s.wait_event(e.ready)
            for v in (e.data,e.low,e.edges):v.record_stream(s)
        op=solid_build(e.dimension,e.kernel,e.precision,e.bundle,e.conditioning)
        op.evaluate_workspace([a.positions,a.supports,a.query,a.element,a.shift,a.offsets,a.status,e.data,e.low,e.edges],self.pairs)
        build('stage').solid_assemble(self.pairs,a.offsets,a.status,self.aggregate)
        self._ready=True;return self

    def check(self):return self.adjacency.check()

    def contract(self,coefficients,gradients=None):
        if not self._ready:raise RuntimeError('Call update before contracting moments')
        e=self.evaluator;n=self.query_count
        if e.bundle=='density':raise ValueError('Pressure contraction needs G')
        if gradients is not None and e.bundle=='pressure':raise ValueError('Gradient contraction needs Cov')
        array(coefficients,e.dtype,(n,),self.device,'coefficients')
        if gradients is None:gradients=self._zero_gradient
        array(gradients,e.dtype,(n,e.dimension),self.device,'gradients')
        build('stage').solid_contract(self.aggregate,coefficients,gradients,self.status,self.contraction,e.bundle!='pressure')
        return self.contraction
