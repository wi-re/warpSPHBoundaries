"""Native whole-element search for frozen host CSR preparation.

Count/filter/fill are native device operations. Explicit host readback returns the
established immutable Adjacency contract; moving persistent stages use search.py.
"""
import numpy as np
import torch
from ..fluxbridge.geometry import Adjacency as HostAdjacency,fingerprint,queries_and_supports
from .search import Search,Adjacency,MAX_BYTES,size
from ._build import build

MAX_SEARCH_BYTES=MAX_BYTES

class DeviceSearch:
    def __init__(self,geometry,*,device='cpu'):
        self.geometry=geometry;self.revision=geometry.revision;self.device=torch.device(device)
        if self.device.type not in ('cpu','cuda'):raise ValueError('Expected CPU/CUDA')
        if self.device.type=='cuda' and self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.dimension=geometry.dimension;self.count=len(geometry.elements)
        if self.count>2**31-1 or self.count*72>MAX_SEARCH_BYTES:raise ValueError('device search static arrays exceed 1 GiB budget or int32 element range')
        self.origin=geometry.bounds[0,0].copy() if self.count else np.zeros(self.dimension)
        relative=geometry.bounds-self.origin
        if not np.isfinite(relative).all() or np.any(abs(relative)>1e37):raise ValueError('BVH local geometry exceeds finite fp32 box range')
        self.index=Search(geometry,self.device);self.last_metrics=None

    def workspace(self,query_count,pair_capacity,*,periods=None,precision='float64'):
        return DeviceAdjacency(self,query_count,pair_capacity,periods=periods,precision=precision)

    @property
    def array_bytes(self):return self.index.array_bytes

    def prepare(self,queries,supports,*,periods=None):
        if self.geometry.revision!=self.revision:raise ValueError('stale device search geometry; rebuild evaluator')
        q,h=queries_and_supports(self.geometry,queries,supports);N=len(q);s=self.index
        if N*56+28>MAX_SEARCH_BYTES:raise ValueError('device search storage exceeds 1 GiB budget')
        state=Adjacency(s,N,0,periods=periods,precision='float64')
        state.positions[:,:self.dimension].copy_(torch.tensor(q.copy(),device=self.device,dtype=torch.float64))
        state.supports.copy_(torch.tensor(h.copy(),device=self.device,dtype=torch.float64));s.wait();op=build('search')
        op.search_count(state.positions,state.supports,s.bounds,s.meta,s.leaves,s.elements,s.proxies,state.periods,state.counts,state.status,state.tiled)
        torch.cumsum(state.counts,0,out=state.offsets[1:]);state._built=True
        count=state.check();size(count,'pair count')
        if N*56+count*48+28>MAX_SEARCH_BYTES:raise ValueError('device search storage exceeds 1 GiB budget')
        state.pair_capacity=count
        state.keys=torch.empty(count,device=self.device,dtype=torch.int64);state.query=torch.empty_like(state.keys);state.element=torch.empty_like(state.keys);state.shift=torch.empty((count,3),device=self.device,dtype=torch.float64)
        op.search_fill(state.positions,state.supports,s.bounds,s.meta,s.leaves,s.elements,s.proxies,state.periods,state.offsets,state.keys,state.query,state.element,state.shift,state.status,state.tiled)
        state.check()
        arrays=[state.query.cpu().numpy().astype(np.int32),state.element.cpu().numpy().astype(np.int32),state.shift[:,:self.dimension].cpu().numpy().copy(),state.offsets.cpu().numpy().astype(np.int32)]
        for a in arrays:a.flags.writeable=False
        self.last_metrics=dict(interactions=count,query_array_bytes=state.array_bytes,readback_bytes=sum(a.nbytes for a in arrays))
        return HostAdjacency(*arrays,fingerprint(q,h),self.revision,state.periodic)


class DeviceAdjacency(Adjacency):
    """Public persistent CSR bound to a native DeviceSearch.

    Selected-precision Tensor inputs, bounded storage, stable element/image order,
    status-gated writes and explicit synchronizing check match native solid stages.
    """
    def __init__(self,search,query_count,pair_capacity,*,periods=None,precision='float64'):
        if not isinstance(search,DeviceSearch):raise ValueError('Expected native DeviceSearch')
        self.source_search=search
        super().__init__(search.index,query_count,pair_capacity,periods=periods,precision=precision)
    def update(self,positions,supports):
        if self.source_search.geometry.revision!=self.source_search.revision:raise ValueError('stale device search geometry; rebuild evaluator')
        return super().update(positions,supports)
