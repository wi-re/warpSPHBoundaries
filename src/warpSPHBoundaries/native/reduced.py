"""Native reduced-geometry radial and fixed-circle-flux primals."""
import numpy as np
import torch
from ..fluxbridge.contract import KERNELS,Request,baseline
from ..fluxbridge.radial_plan import radial_arrays
from ..fluxbridge.round_plan import round_arrays
from ..fluxbridge.reduced_geometry import radial_inputs,round_inputs,disk_inputs
from ._reduced_build import reduced_build

class _Evaluator:
    def _setup(self,requests,kernel,precision,device,nodes,solid):
        if kernel not in KERNELS or precision not in ('float64','float32','float32_compensated'):raise ValueError('supported kernel and precision required')
        if solid not in ('inside','outside') or (solid=='outside' and self.mode in ('radial','disk')):raise ValueError('unsupported reduced solid')
        self.requests=baseline(self.dimension) if requests is None else tuple(requests);metadata=[]
        for req in self.requests:
            if not isinstance(req,Request) or len(req.alpha)!=self.dimension or sum(req.alpha)+len(req.derivative)>2:raise ValueError('reduced geometry supports baseline requests and subsets only')
            ids=[i for i,count in enumerate(req.alpha) for _ in range(count)]+list(req.derivative);metadata.append([sum(req.alpha),*(ids+[0,0])[:2],len(req.derivative)])
        self.kernel,self.precision,self.device,self.nodes,self.solid=kernel,precision,torch.device(device),nodes,solid
        self.dtype=torch.float64 if precision=='float64' else torch.float32
        arrays=radial_arrays(kernel,precision) if self.mode=='radial' else round_arrays(self.mode,kernel,precision,nodes)
        self.api,keys=reduced_build(self.mode,precision,solid)
        self.plan=tuple(torch.tensor(arrays[key].copy(),device=self.device,dtype=torch.int32 if arrays[key].dtype==np.int32 else self.dtype) for key in keys)
        self.metadata=torch.tensor(metadata,device=self.device,dtype=torch.int32).reshape(-1,4);self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
        self.accuracy_status='native finite reduced-geometry fixtures; no universal error bound'

    def evaluate(self,distances,normals,supports,**options):
        batch=self.prepare(distances,normals,supports,**options);batch.launch();return batch.numpy()

    def _reject_ad(self,values):
        for value in values:
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native reduced-geometry backwards are not implemented')

class RadialEvaluator(_Evaluator):
    mode,dimension,method='radial',3,'analytic-radial'
    def __init__(self,kind,requests=None,*,kernel='w2',precision='float64',device='cpu'):
        if kind not in ('plane','sphere'):raise ValueError('kind must be plane or sphere')
        self.kind=kind;self._setup(requests,kernel,precision,device,None,'inside')
    def prepare(self,distances,normals,supports,*,radii=None):
        self._reject_ad((distances,normals,supports,radii));d,n,h,r=radial_inputs(self,distances,normals,supports,radii=radii)
        return ReducedBatch(self,d,n,np.zeros((len(d),3)),h,r)

class _RoundEvaluator(_Evaluator):
    def __init__(self,requests=None,*,kernel='w2',precision='float32',nodes=None,solid='inside',device='cpu'):
        if nodes is None:nodes=32 if self.mode=='cylinder' and kernel=='cubic' and precision=='float64' else 24
        if not isinstance(nodes,int) or isinstance(nodes,bool) or not 8<=nodes<=64:raise ValueError('integer quadrature order in 8..64 required')
        self.kind=self.mode;self._setup(requests,kernel,precision,device,nodes,solid)
    def prepare(self,distances,normals,supports,*,radii,axes=None):
        self._reject_ad((distances,normals,supports,radii,axes));d,n,a,h,r=round_inputs(self,distances,normals,supports,radii=radii,axes=axes)
        return ReducedBatch(self,d,n,a,h,r)

class CircleEvaluator(_RoundEvaluator):mode,dimension,method='circle',2,'fixed-circle-flux'
class CylinderEvaluator(_RoundEvaluator):mode,dimension,method='cylinder',3,'projected-cylinder-flux'

class DiskQuadratureEvaluator(_Evaluator):
    mode,dimension,method='disk',2,'circle-quadrature'
    def __init__(self,requests=None,*,kernel='w2',precision='float64',nodes=24,device='cpu'):
        if not isinstance(nodes,int) or not 8<=nodes<=64:raise ValueError('integer quadrature order in 8..64 required')
        self._setup(requests,kernel,precision,device,nodes,'inside')
    def prepare(self,distances,normals,supports,*,radii):
        self._reject_ad((distances,normals,supports,radii));d,n,a,h,r=disk_inputs(self,distances,normals,supports,radii=radii)
        return ReducedBatch(self,d,n,a,h,r)

class ReducedBatch:
    def __init__(self,ev,d,n,a,h,r):
        self.evaluator=ev;self.count=len(d)
        tensor=lambda a:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=ev.dtype)
        self.distances=tensor(d);self.normals=tensor(n);self.axes=tensor(a);self.supports=tensor(h);self.radii=tensor(r)
        self.work=torch.empty((self.count,9 if ev.mode in ('radial','disk') else 10),device=ev.device,dtype=ev.dtype);self.values=torch.empty((self.count,len(ev.requests)),device=ev.device,dtype=ev.dtype)
        self.tensors=(self.distances,self.radii,self.supports,self.normals,self.axes,self.work,self.values,ev.metadata,*ev.plan);self.ready=None
        if ev.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))
    @property
    def bytes(self):return sum(t.numel()*t.element_size() for t in self.tensors[:7])
    def launch(self):
        ev=self.evaluator
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device);stream.wait_event(ev.ready);stream.wait_event(self.ready)
            for tensor in self.tensors:tensor.record_stream(stream)
        ev.api.launch(self.tensors,int(ev.mode=='radial' and ev.kind=='sphere'))
        return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
