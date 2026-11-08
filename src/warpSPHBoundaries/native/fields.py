"""Native forward element-local polynomial field contractions."""
import numpy as np
import torch
from ..fluxbridge.field_plan import PolynomialField,FieldPlan
from ..fluxbridge.geometry import queries_and_supports
from .general import Evaluator,Batch

class FieldEvaluator:
    def __init__(self,field,*,derivative=(),kernel='w2',precision='float64',device='cpu',compact=True,method='analytic',nodes=16,preparation='host',search='host'):
        self.field=field;self.host_plan=FieldPlan(field,derivative);self.alphas=self.host_plan.alphas;self.components=self.host_plan.components
        self.evaluator=Evaluator(field.geometry,self.host_plan.requests,kernel=kernel,precision=precision,device=device,compact=compact,method=method,nodes=nodes,preparation=preparation,search=search)
        ev=self.evaluator;tensor=lambda a,dtype=None:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=ev.dtype if dtype is None else dtype)
        self.terms=tensor(self.host_plan.terms,torch.int32);self.factors=tensor(self.host_plan.factors)
        coefficients=self.host_plan.coefficients
        if ev.dtype==torch.float32:
            with np.errstate(over='ignore',under='ignore'):high=coefficients.astype(np.float32)
            if not np.isfinite(high).all():raise ValueError('field coefficients exceed finite fp32 storage range')
            coefficients=np.stack([high,(coefficients-high.astype(np.float64)).astype(np.float32)],axis=-1) if precision=='float32_compensated' else high
        self.coefficients=tensor(coefficients);self.ready=None
        if ev.device.type=='cuda':
            self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        ev=self.evaluator
        for value in (queries,supports):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Native field geometry derivatives are not implemented')
        q,h=queries_and_supports(ev.geometry,queries,supports);ev._check_storage(q,h)
        if neighbors is None:neighbors=ev._neighbors(q,h,exhaustive=exhaustive,periods=periods)
        neighbors.validate(ev.geometry,q,h)
        if periods is not None and tuple(periods)!=neighbors.periodic:raise ValueError('adjacency periodicity does not match the request')
        ev._check_domain(q,h,neighbors)
        return FieldBatch(self,q,h,neighbors)

    def evaluate(self,queries,supports,**options):
        b=self.prepare(queries,supports,**options);b.launch();return b.numpy().reshape((len(b.queries),)+self.field.shape)

    def iter_evaluate(self,queries,supports,**options):
        from ..fluxbridge.streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from ..fluxbridge.streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)

class FieldBatch(Batch):
    @property
    def tensors(self):
        if self.evaluator.method=='tet_quadrature':
            from .tetra import runtime
            return runtime(self,self.integration_plan,self.work,self.pairs)
        return self._tensors

    @tensors.setter
    def tensors(self,value):self._tensors=value

    def __init__(self,owner,queries,supports,neighbors):
        if owner.evaluator.method=='tet_quadrature':
            from .tetra import TetraBatch
            TetraBatch.__init__(self,owner.evaluator,queries,supports,neighbors,columns=owner.components)
        elif owner.evaluator.method=='conditioned_boundary':
            from .conditioned import ConditionedBatch
            ConditionedBatch.__init__(self,owner.evaluator,queries,supports,neighbors,columns=owner.components)
        else:super().__init__(owner.evaluator,queries,supports,neighbors,columns=owner.components)
        self.owner=owner;self.launched=False
        if owner.evaluator.method=='tet_quadrature':
            from .tet_preparation import setup_field
            setup_field(self)

    @property
    def bytes(self):
        extra=getattr(self,'field_weights',None)
        return super().bytes+self.quadrature_bytes+(0 if extra is None else 2*extra.numel()*extra.element_size())

    def launch(self):
        owner=self.owner;ev=self.evaluator
        for t in (owner.coefficients,):
            if t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None:raise NotImplementedError('Native field backwards are not implemented')
        if ev.method=='tet_quadrature':
            from .tetra import launch_field
            self.launched=True
            return launch_field(self)
        tensors=(*self.tensors,owner.terms,owner.factors,owner.coefficients)
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device)
            for ready in (ev.ready,self.ready,owner.ready):stream.wait_event(ready)
            for t in tensors:t.record_stream(stream)
        ev.api.field_launch(tensors,ev.dimensions,True);self.launched=True
        return self.values

    def transpose(self,*args,**kwargs):
        raise NotImplementedError('Native field transpose follows primal performance qualification')

def differential(field,queries,supports,*,hessian=False,**options):
    """Batched interpolation and kernel-derivative contractions.

    Gradient index order is [query, field components..., derivative axis].
    Vector divergence/curl differentiate W in the query coordinate. Each
    derivative batch reuses one adjacency; this wrapper is not a fused jet.
    """
    geometry=field.geometry
    neighbors=options.pop("neighbors",None)
    compile_options={k:options.pop(k) for k in list(options) if k in ("kernel","precision","device","compact","method","nodes","preparation","search")}
    first=FieldEvaluator(field,**compile_options)
    if neighbors is None:
        q,h=queries_and_supports(geometry,queries,supports)
        neighbors=first.evaluator._neighbors(q,h,periods=options.get("periods"),exhaustive=options.get("exhaustive",False))
    def run(ds):
        owner=first if not ds else FieldEvaluator(field,derivative=ds,**{**compile_options,"search":"host"})
        return owner.evaluate(queries,supports,neighbors=neighbors,**options)
    result={"interpolation":run(())}
    d=geometry.dimension
    gradient=np.stack([run((j,)) for j in range(d)],axis=-1)
    result["gradient"]=gradient
    if field.shape==(d,):
        result["divergence"]=np.trace(gradient,axis1=-2,axis2=-1)
        result["curl"]=(gradient[:,1,0]-gradient[:,0,1] if d==2 else
                        np.stack([gradient[:,2,1]-gradient[:,1,2],gradient[:,0,2]-gradient[:,2,0],gradient[:,1,0]-gradient[:,0,1]],axis=-1))
    if hessian:
        H=np.stack([np.stack([run((i,j)) for j in range(d)],axis=-1) for i in range(d)],axis=-2)
        result["hessian"]=H
        result["laplacian"]=np.trace(H,axis1=-2,axis2=-1)
    return result
