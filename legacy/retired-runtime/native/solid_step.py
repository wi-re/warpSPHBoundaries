"""Native reusable primal search/moments and cached pressure contractions."""
from typing import NamedTuple
import torch
from .search import Adjacency,Search,MAX_BYTES,array
from ._build import build
from ._solid_build import solid_build

class DensityVJP(NamedTuple):
    positions:torch.Tensor
    supports:torch.Tensor

class ContractionVJP(NamedTuple):
    coefficients:torch.Tensor
    gradients:torch.Tensor | None
    moments:torch.Tensor

def _reject_aliases(inputs,outputs):
    for source in inputs:
        lo=source.data_ptr();hi=lo+source.numel()*source.element_size()
        for target in outputs:
            begin=target.data_ptr();end=begin+target.numel()*target.element_size()
            if lo<end and begin<hi:raise ValueError('Adjoint inputs must not alias reusable output buffers')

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
    def array_bytes(self):
        buffers=(self.pairs,self.aggregate,self.contraction,self._zero_gradient)+getattr(self,'_density_vjp_buffers',())+getattr(self,'_contract_vjp_buffers',())
        return self.adjacency.array_bytes+sum(v.numel()*v.element_size() for v in buffers)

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
        array(coefficients,self.aggregate.dtype,(n,),self.device,'coefficients')
        if gradients is None:gradients=self._zero_gradient
        array(gradients,self.aggregate.dtype,(n,e.dimension),self.device,'gradients')
        build('stage').solid_contract(self.aggregate,coefficients,gradients,self.status,self.contraction,e.bundle!='pressure')
        return self.contraction

    def density_autograd(self,positions,supports):
        """Owned density output with first-order query/support reverse AD.

        Uses a small owned moment snapshot for backward. Geometry and periods
        are fixed; workspace and explicit VJP APIs keep their current contracts.
        """
        from ._density_autograd import density_autograd
        return density_autograd(self,positions,supports)

    def density_vjp(self,cotangent):
        """Current density cache VJP in query positions and support lengths.

        Requires G/Cov channels (lean/wcsph/extended), fixed geometry and topology.
        Returned buffers are reused. Warm once before CUDA capture. No geometry,
        higher-order or automatic Torch derivative registration is implied.
        """
        if not self._ready:raise RuntimeError('Call update before differentiating moments')
        e=self.evaluator;n=self.query_count
        if e.bundle in ('density','pressure'):raise ValueError('Density VJP needs G and Cov channels')
        array(cotangent,self.aggregate.dtype,(n,),self.device,'density cotangent')
        buffers=getattr(self,'_density_vjp_buffers',None)
        if buffers is None:
            if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm density VJP buffers before capture')
            if self.array_bytes+(n*e.dimension+n)*self.aggregate.element_size()>MAX_BYTES:raise ValueError('Native density VJP storage exceeds 1 GiB budget')
            buffers=(torch.empty((n,e.dimension),device=self.device,dtype=self.aggregate.dtype),torch.empty(n,device=self.device,dtype=self.aggregate.dtype));self._density_vjp_buffers=buffers
        _reject_aliases((cotangent,),buffers)
        tensors=[self.aggregate,cotangent,self.adjacency.supports,self.status,*buffers]
        if self.device.type=='cuda':
            stream=torch.cuda.current_stream(self.device)
            for t in tensors:t.record_stream(stream)
        build('stage').solid_density_vjp(tensors)
        return DensityVJP(*buffers)

    def contract_vjp(self,cotangent,coefficients,gradients=None):
        """Current cached pressure contraction transpose in inputs and moments.

        Returned buffers are overwritten by the next call. The moment cotangent
        is a cache derivative; it is not yet pulled back to geometry/query state.
        """
        if not self._ready:raise RuntimeError('Call update before differentiating contractions')
        e=self.evaluator;n=self.query_count
        if e.bundle=='density':raise ValueError('Pressure contraction needs G')
        if gradients is not None and e.bundle=='pressure':raise ValueError('Gradient contraction needs Cov')
        array(cotangent,self.aggregate.dtype,(n,e.dimension),self.device,'force cotangent');array(coefficients,self.aggregate.dtype,(n,),self.device,'coefficients')
        supplied=gradients is not None
        if gradients is None:gradients=self._zero_gradient
        array(gradients,self.aggregate.dtype,(n,e.dimension),self.device,'gradients')
        buffers=getattr(self,'_contract_vjp_buffers',None)
        if buffers is None:
            if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm contraction VJP buffers before capture')
            if self.array_bytes+(n+n*e.dimension+self.aggregate.numel())*self.aggregate.element_size()>MAX_BYTES:raise ValueError('Native contraction VJP storage exceeds 1 GiB budget')
            buffers=(torch.empty(n,device=self.device,dtype=self.aggregate.dtype),torch.empty_like(self.contraction),torch.empty_like(self.aggregate));self._contract_vjp_buffers=buffers
        _reject_aliases((cotangent,coefficients,gradients),buffers)
        tensors=[self.aggregate,coefficients,gradients,cotangent,self.status,*buffers]
        if self.device.type=='cuda':
            stream=torch.cuda.current_stream(self.device)
            for t in tensors:t.record_stream(stream)
        build('stage').solid_contract_vjp(tensors,e.bundle!='pressure')
        return ContractionVJP(buffers[0],buffers[1] if supplied else None,buffers[2])
