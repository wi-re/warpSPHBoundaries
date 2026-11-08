"""Persistent deterministic whole-simplex BVH/CSR, CPU/CUDA primal search."""
import operator
import numpy as np
import torch
from ._build import build

MAX_BYTES=2**30

def size(value,name):
    value=operator.index(value)
    if not 0<=value<=2**31-1:raise ValueError(name+' must be in [0,2**31-1]')
    return value


def array(value,dtype,shape,device,name):
    if not isinstance(value,torch.Tensor) or value.dtype!=dtype or value.shape!=shape or value.device!=device or not value.is_contiguous():
        raise ValueError(name+' has invalid dtype/shape/device/stride')
    if value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
        raise NotImplementedError('Native search derivatives are not implemented')


class Search:
    def __init__(self,geometry,device):
        self.geometry=geometry;self.revision=geometry.revision;self.device=torch.device(device)
        self.dimension=geometry.dimension;self.count=len(geometry.elements)
        bounds=[];meta=[];leaves=[]
        def visit(node):
            lo,hi,left,right,ids=node;i=len(meta);meta.append([0,0,0,0]);bounds.append(np.pad(np.array([lo,hi]),((0,0),(0,3-self.dimension))))
            if ids is not None:
                meta[i]=[-1,-1,len(leaves),len(ids)];leaves.extend(ids)
            else:meta[i]=[visit(left),visit(right),0,0]
            return i
        if geometry.tree is not None:visit(geometry.tree)
        eb=np.pad(geometry.bounds,((0,0),(0,0),(0,3-self.dimension)))
        if np.size(bounds)*8+np.size(meta)*8+np.size(leaves)*8+eb.nbytes+eb.size*4>MAX_BYTES:raise ValueError('Native search exceeds 1 GiB budget')
        self.bounds=torch.tensor(np.array(bounds).reshape(-1,2,3),device=self.device,dtype=torch.float64)
        self.meta=torch.tensor(meta,device=self.device,dtype=torch.int64).reshape(-1,4)
        self.leaves=torch.tensor(leaves,device=self.device,dtype=torch.int64)
        self.elements=torch.tensor(eb,device=self.device,dtype=torch.float64)
        proxies=eb.clip(-1e38,1e38).astype(np.float32)
        proxies[:,0]=np.nextafter(proxies[:,0],np.float32(-np.inf))
        proxies[:,1]=np.nextafter(proxies[:,1],np.float32(np.inf))
        self.proxies=torch.tensor(proxies,device=self.device,dtype=torch.float32)
        self.tiled=self.device.type=='cuda' and 0<self.count<=4096
        self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))

    @property
    def array_bytes(self):return sum(v.numel()*v.element_size() for v in (self.bounds,self.meta,self.leaves,self.elements,self.proxies))

    def wait(self):
        if self.ready is not None:
            s=torch.cuda.current_stream(self.device);s.wait_event(self.ready)
            for value in (self.bounds,self.meta,self.leaves,self.elements,self.proxies):value.record_stream(s)


class Adjacency:
    def __init__(self,search,query_count,pair_capacity,*,periods=None,precision='float64'):
        if precision not in ('float32','float64'):raise ValueError('precision must be float32 or float64')
        self.search=search;self.device=search.device;self.dtype=getattr(torch,precision);self.precision=precision
        self.query_count=size(query_count,'query_count');self.pair_capacity=size(pair_capacity,'pair_capacity')
        n,k=self.query_count,self.pair_capacity;d=search.dimension
        self.periodic=tuple(periods) if periods is not None else (0.,)*d
        if len(self.periodic)!=d or any(not np.isfinite(v) or v<0 for v in self.periodic):raise ValueError('periods must be finite nonnegative lengths')
        if n*search.count*4096>2**63-1:raise ValueError('Search key range exceeded')
        if n*56+k*48+28>MAX_BYTES:raise ValueError('Native adjacency exceeds 1 GiB budget')
        def real(shape):return torch.zeros(shape,device=self.device,dtype=torch.float64)
        def integer(shape):return torch.zeros(shape,device=self.device,dtype=torch.int64)
        self.positions=real((n,3));self.supports=real(n);self.periods=torch.tensor(self.periodic+(0.,)*(3-d),device=self.device,dtype=torch.float64)
        self.counts=integer(n);self.offsets=integer(n+1);self.keys=integer(k);self.query=integer(k);self.element=integer(k);self.shift=real((k,3))
        self.tiled=search.tiled and not any(self.periodic)
        self.status=torch.zeros(1,device=self.device,dtype=torch.int32);self._built=False

    @property
    def array_bytes(self):return sum(v.numel()*v.element_size() for v in (self.positions,self.supports,self.periods,self.counts,self.offsets,self.keys,self.query,self.element,self.shift,self.status))

    def update(self,positions,supports):
        n=self.query_count;s=self.search
        array(positions,self.dtype,(n,s.dimension),self.device,'positions');array(supports,self.dtype,(n,),self.device,'supports')
        if s.geometry.revision!=s.revision:raise ValueError('Stale search geometry; rebuild evaluator')
        self.positions.zero_();self.positions[:,:s.dimension].copy_(positions);self.supports.copy_(supports)
        self.status.zero_();s.wait()
        op=build('search')
        op.search_count(self.positions,self.supports,s.bounds,s.meta,s.leaves,s.elements,s.proxies,self.periods,self.counts,self.status,self.tiled)
        self.offsets[:1].zero_();torch.cumsum(self.counts,0,out=self.offsets[1:])
        op.search_fill(self.positions,self.supports,s.bounds,s.meta,s.leaves,s.elements,s.proxies,self.periods,self.offsets,self.keys,self.query,self.element,self.shift,self.status,self.tiled)
        self._built=True
        return self

    def check(self):
        if not self._built:raise RuntimeError('Adjacency has not been updated')
        code=int(self.status.item())
        if code==3:raise OverflowError(f'adjacency needs {int(self.offsets[-1])} pairs; capacity is {self.pair_capacity}; recreate workspace')
        if code:raise ValueError({1:'periodic image integer range exceeded',2:'exceeds 4096 periodic images per query',4:'finite positions and positive supports required'}[code])
        return int(self.offsets[-1])
