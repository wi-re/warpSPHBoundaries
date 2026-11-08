"""Native weighted sphere and 3D planar shell quadrature primals."""
from types import SimpleNamespace
import numpy as np
import torch
from ..fluxbridge.contract import KERNELS,Request,baseline
from ..fluxbridge.shell_plan import shell_arrays,sphere_prepare,planar_inputs
from ._shell_build import shell_build
MAX_BATCH_BYTES=2**30

class _ShellEvaluator:
    dimension=3
    def _setup(self,requests,kernel,precision,nodes,device,geometry):
        if kernel not in KERNELS:raise ValueError('unsupported shell kernel')
        if precision not in ('float32','float64'):raise ValueError('shell quadrature supports ordinary fp32/fp64 only')
        if not isinstance(nodes,int) or not 8<=nodes<=64:raise ValueError('quadrature nodes must be an integer in [8,64]')
        self.requests=baseline(3) if requests is None else tuple(requests)
        if any(not isinstance(r,Request) or len(r.alpha)!=3 for r in self.requests):raise ValueError('shell request dimension must be three')
        self.kernel,self.precision,self.nodes,self.device=kernel,precision,nodes,torch.device(device)
        self.dtype=torch.float32 if precision=='float32' else torch.float64
        arrays,self.capacity=shell_arrays(self.requests,kernel,nodes)
        self.plan=tuple(torch.tensor(a.copy(),device=self.device,dtype=torch.int32 if a.dtype==np.int32 else self.dtype) for a in arrays)
        self.scales=torch.tensor([r.scale for r in self.requests],device=self.device,dtype=torch.int32)
        self.host_plan=SimpleNamespace(requests=self.requests,kernel=kernel);self.width=len(self.requests)
        self.api=SimpleNamespace(launch=shell_build(precision,geometry).launch,face_count=self.capacity)
        self.accuracy_status='explicit quadrature; finite roundoff/convergence gates, not a universal bound';self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
    def _reject_ad(self,values):
        for value in values:
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native shell backwards are not implemented')
    def evaluate(self,distances,normals,supports,**options):
        b=self.prepare(distances,normals,supports,**options);b.launch();return b.numpy()

class SphereShellEvaluator(_ShellEvaluator):
    method='sphere-shell-quadrature'
    def __init__(self,requests=None,*,kernel='w2',precision='float64',device='cpu',nodes=24):
        self._setup(requests,kernel,precision,nodes,device,'sphere');self._orders={}
    def _at_order(self,order):
        if order==self.nodes:return self
        if order not in self._orders:self._orders[order]=SphereShellEvaluator(self.requests,kernel=self.kernel,precision=self.precision,device=self.device,nodes=order)
        return self._orders[order]
    def prepare(self,distances,normals,supports,*,radii):
        self._reject_ad((distances,normals,supports,radii))
        return sphere_prepare(self,distances,normals,supports,radii=radii,batch_type=ShellBatch,readback=lambda a:a.cpu().numpy(),batch_budget=MAX_BATCH_BYTES)

class PlanarShellEvaluator(_ShellEvaluator):
    """Explicit shell-quadrature route for a 3D plane or finite-width band."""
    method='spherical-shell-quadrature'
    def __init__(self,kind,requests=None,*,kernel='w2',precision='float64',device='cpu',nodes=16):
        if kind not in ('plane','strip'):raise ValueError('kind must be plane or strip')
        self.kind=kind;self._setup(requests,kernel,precision,nodes,device,'plane')
    def prepare(self,distances,normals,supports,*,half_widths=None):
        self._reject_ad((distances,normals,supports,half_widths))
        lower,upper,n,h=planar_inputs(self,distances,normals,supports,half_widths=half_widths)
        return ShellBatch(self,lower,upper,n,h)

class ShellBatch:
    def __init__(self,evaluator,lower,upper,normals,supports):
        e=evaluator;self.evaluator=e;self.count=len(supports)
        real=lambda a:torch.tensor(np.asarray(a).copy(),device=e.device,dtype=e.dtype)
        self.lower=real(lower);self.upper=real(upper);self.normals=real(normals);self.supports=real(supports)
        self.facets=torch.empty((self.count*e.capacity,3,3),dtype=e.dtype,device=e.device)
        self.work=torch.empty((self.count,e.width),dtype=e.dtype,device=e.device);self.values=torch.empty_like(self.work)
        self.tensors=(*e.plan,self.lower,self.upper,self.normals,self.supports,e.scales,self.facets,self.work,self.values);self.ready=None
        if e.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(e.device))
    @property
    def bytes(self):return sum(a.numel()*a.element_size() for a in (*self.tensors[6:10],*self.tensors[11:]))
    def launch(self):
        e=self.evaluator
        if e.device.type=='cuda':
            stream=torch.cuda.current_stream(e.device);stream.wait_event(e.ready);stream.wait_event(self.ready)
            for tensor in self.tensors:tensor.record_stream(stream)
        e.api.launch(self.tensors,int(e.kernel=='cubic'),e.capacity);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
