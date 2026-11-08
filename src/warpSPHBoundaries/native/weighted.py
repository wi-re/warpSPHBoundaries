"""Native weighted solid-disk quadrature, preserving two-order acceptance."""
from types import SimpleNamespace
import numpy as np
import torch
from ..fluxbridge.contract import Request,baseline,KERNELS
from ..fluxbridge.radial_plan import factored_profiles
from ..fluxbridge.quadrature_plan import gauss_rule
from ..fluxbridge.weighted_plan import radial_rule,prepare as prepare_rule
from ._weighted_build import weighted_build
MAX_BATCH_BYTES=2**30

class WeightedDiskEvaluator:
    method='disk-volume-quadrature'
    dimension=2
    def __init__(self,requests=None,*,kernel='w2',precision='float64',nodes=24,device='cpu'):
        if kernel not in KERNELS or not isinstance(nodes,int) or not 8<=nodes<=64:
            raise ValueError('supported kernel and integer nodes in 8..64 required')
        if precision not in ('float32','float64'):raise ValueError('weighted disk supports ordinary fp32/fp64 only')
        self.kernel,self.precision,self.nodes=kernel,precision,nodes
        self.device=torch.device(device);self.dtype=torch.float32 if precision=='float32' else torch.float64
        self.requests=baseline(2) if requests is None else tuple(requests)
        if any(not isinstance(r,Request) or len(r.alpha)!=2 for r in self.requests):raise ValueError('weighted disk requests must be 2D')
        self.angular_nodes=max(nodes,16,4*(1+max((sum(r.alpha)+len(r.derivative) for r in self.requests),default=0)))
        metadata=np.asarray([[*r.alpha,len(r.derivative),*(list(r.derivative)+[0,0])[:2]] for r in self.requests],np.int32).reshape(-1,5)
        terms=factored_profiles(kernel)
        integer=lambda x:torch.tensor(np.asarray(x).copy(),device=self.device,dtype=torch.int32)
        real=lambda x:torch.tensor(np.asarray(x).copy(),device=self.device,dtype=self.dtype)
        self.plan=(integer(metadata),integer([[p,r,s] for p,r,s,lo,hi,c in terms]),
            real([[float(lo),float(hi),float(c)/np.pi] for p,r,s,lo,hi,c in terms]),real(gauss_rule(self.angular_nodes)))
        self.scales=integer([r.scale for r in self.requests]);self.host_plan=SimpleNamespace(requests=self.requests,kernel=kernel)
        self.api=weighted_build(precision);self.accuracy_status='explicit interior volume rule; finite convergence/independent fixtures required';self._orders={};self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
    def _at_order(self,order):
        if order==self.nodes:return self
        if order not in self._orders:self._orders[order]=WeightedDiskEvaluator(self.requests,kernel=self.kernel,precision=self.precision,nodes=order,device=self.device)
        return self._orders[order]
    def prepare(self,distances,normals,supports,*,radii):
        for value in (distances,normals,supports,radii):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native weighted-disk backwards are not implemented')
        return prepare_rule(self,distances,normals,supports,radii=radii,batch_type=WeightedDiskBatch,readback=lambda a:a.cpu().numpy())
    def evaluate(self,distances,normals,supports,*,radii):
        return self.prepare(distances,normals,supports,radii=radii).numpy()

class WeightedDiskBatch:
    def __init__(self,evaluator,distances,radii,normals,supports):
        self.evaluator=evaluator;self.count=len(supports);e=evaluator
        floor=1e-4 if e.precision=='float32' else 1e-8
        rows=[radial_rule(d,r,e.kernel,e.nodes,floor) for d,r in zip(distances,radii)] if e.requests else [np.empty((0,3)) for _ in distances]
        offsets=np.r_[0,np.cumsum([len(row) for row in rows],dtype=np.int64)]
        size=4 if e.precision=='float32' else 8;radial_count=int(offsets[-1]);self.sample_count=radial_count*e.angular_nodes
        estimate=size*(6*self.sample_count+4*radial_count+4*self.count+2*self.count*len(e.requests))+4*(radial_count+self.count+1)
        if estimate>MAX_BATCH_BYTES or self.sample_count>2**31-1:raise ValueError('weighted disk rule storage exceeds 1 GiB batch budget; split queries')
        radial=np.concatenate(rows) if rows else np.empty((0,3))
        integer=lambda x:torch.tensor(np.asarray(x).copy(),device=e.device,dtype=torch.int32)
        real=lambda x:torch.tensor(np.asarray(x).copy(),device=e.device,dtype=e.dtype)
        self.rules=SimpleNamespace(radial=real(radial),offsets=integer(offsets),query=integer(np.repeat(np.arange(self.count),np.diff(offsets))),normals=real(np.pad(normals,((0,0),(0,1)))))
        self.supports=real(supports);self.scratch=torch.empty((self.sample_count,2,3),dtype=e.dtype,device=e.device)
        self.work=torch.empty((self.count,len(e.requests)),dtype=e.dtype,device=e.device);self.values=torch.empty_like(self.work)
        self.tensors=(*e.plan,self.rules.radial,self.rules.offsets,self.rules.query,self.rules.normals,self.supports,e.scales,self.scratch,self.work,self.values);self.ready=None
        if e.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(e.device))
    @property
    def bytes(self):return sum(a.numel()*a.element_size() for a in (*self.tensors[4:9],*self.tensors[10:]))
    def launch(self):
        e=self.evaluator
        if e.device.type=='cuda':
            stream=torch.cuda.current_stream(e.device);stream.wait_event(e.ready);stream.wait_event(self.ready)
            for tensor in self.tensors:tensor.record_stream(stream)
        e.api.launch(self.tensors);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
