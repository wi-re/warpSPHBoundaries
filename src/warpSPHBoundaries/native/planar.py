"""Native analytic support clipping for infinite planes and finite bands."""
import numpy as np
import torch
from ..fluxbridge.geometry import Geometry
from ..fluxbridge.contract import baseline
from ..fluxbridge.planar_plan import FACES
from ..fluxbridge.shell_plan import planar_inputs
from .general import Evaluator
from .shell import PlanarShellEvaluator

class PlanarEvaluator:
    def __new__(cls,kind,dimension,requests=None,*,kernel='w2',precision='float64',device='cpu',method='analytic',nodes=16):
        if method=='shell_quadrature':
            if dimension!=3:raise ValueError('shell quadrature supports 3D planes/bands only')
            return PlanarShellEvaluator(kind,requests,kernel=kernel,precision=precision,device=device,nodes=nodes)
        if method=='conditioned_boundary' and dimension!=2:raise ValueError('conditioned boundary quadrature supports 2D planes/bands only')
        if method not in ('analytic','conditioned_boundary'):raise NotImplementedError('Unsupported native planar method')
        return super().__new__(cls)
    def __init__(self,kind,dimension,requests=None,*,kernel='w2',precision='float64',device='cpu',method='analytic',nodes=16):
        if kind not in ('plane','strip') or dimension not in (2,3):raise ValueError('kind must be plane/strip and dimension must be 2/3')
        self.kind,self.dimension,self.precision=kind,dimension,precision;self.kernel=kernel;self.nodes=nodes
        self.requests=baseline(dimension) if requests is None else tuple(requests)
        if dimension==2:
            template=Geometry([[[-2,-2],[2,-2],[2,2],[-2,2]]],2);indices=((0,1,1),(1,2,2),(2,3,3),(3,0,0))
        else:
            vertices=[[x,y,z] for z in (-2,2) for x,y in ((-2,-2),(2,-2),(2,2),(-2,2))];vertices.extend([[.25,.5,-2],[.25,.5,2]])
            template=Geometry.closed_surface(vertices,FACES);indices=FACES
        self.primitive=Evaluator(template,self.requests,kernel=kernel,precision=precision,device=device,compact=True,method=method,nodes=nodes)
        self.device,self.dtype,self.api=self.primitive.device,self.primitive.dtype,self.primitive.api
        self.host_plan,self.plan,self.width,self.scales=self.primitive.host_plan,self.primitive.plan,self.primitive.width,self.primitive.scales
        self.indices=torch.tensor(indices,device=self.device,dtype=torch.int32);self.face_count=len(indices)
        self.method='analytic-support-clipping' if method=='analytic' else 'conditioned-boundary-support-clipping';self.accuracy_status=self.primitive.accuracy_status;self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
    def prepare(self,distances,normals,supports,*,half_widths=None):
        for value in (distances,normals,supports,half_widths):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native planar backwards are not implemented')
        lower,upper,n,h=planar_inputs(self,distances,normals,supports,half_widths=half_widths)
        return PlanarBatch(self,lower,upper,n,h)
    def evaluate(self,distances,normals,supports,**options):
        b=self.prepare(distances,normals,supports,**options);b.launch();return b.numpy()

class PlanarBatch:
    def __init__(self,evaluator,lower,upper,normals,supports):
        e=evaluator;self.evaluator=e;self.count=len(supports);N=self.count;C=len(e.requests)
        real=lambda a:torch.tensor(np.asarray(a).copy(),device=e.device,dtype=e.dtype)
        self.lower=real(lower);self.upper=real(upper);self.normals=real(np.pad(normals,((0,0),(0,3-e.dimension))));self.supports=real(supports)
        self.facets=torch.empty((N*e.face_count,3,3),device=e.device,dtype=e.dtype)
        self.work=torch.empty((N,e.width) if e.primitive.method=='conditioned_boundary' or e.precision=='float64' else (N,e.width,2),device=e.device,dtype=e.dtype);self.values=torch.empty((N,C),device=e.device,dtype=e.dtype)
        query=torch.zeros((N,3),device=e.device,dtype=e.dtype);ids=torch.arange(N,device=e.device,dtype=torch.int32);offsets=torch.arange(N+1,device=e.device,dtype=torch.int32);starts=offsets*e.face_count
        self.tensors=(query,self.supports,ids,ids,offsets,self.work,self.values,self.values,self.facets,starts,e.scales,*e.plan)
        self.geometry=(self.lower,self.upper,self.normals,e.indices);self.ready=None
        if e.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(e.device))
    @property
    def bytes(self):
        tensors={a.data_ptr():a for a in (*self.tensors[:10],*self.geometry[:3])}
        return sum(a.numel()*a.element_size() for a in tensors.values())
    def launch(self):
        e=self.evaluator
        if e.device.type=='cuda':
            stream=torch.cuda.current_stream(e.device);stream.wait_event(e.ready);stream.wait_event(self.ready)
            for tensor in (*self.tensors,*self.geometry):tensor.record_stream(stream)
        e.api.planar_launch(self.tensors,[e.dimension,0,1],self.geometry);return self.values
    def numpy(self):return self.values.cpu().numpy().copy()
