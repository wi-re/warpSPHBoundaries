"""Native forward element-local polynomial field contractions."""
import numpy as np
import torch
from ..fluxbridge.field_plan import PolynomialField,FieldPlan
from ..fluxbridge.geometry import queries_and_supports
from .general import Evaluator,Batch
from copy import copy

class FieldEvaluator:
    def __init__(self,field,*,derivative=(),kernel='w2',precision='float64',device='cpu',compact=True,method='analytic',nodes=16,preparation='host',search='host',polynomial_degree=None):
        plan_field=field
        if polynomial_degree is not None:
            if isinstance(polynomial_degree,bool) or not isinstance(polynomial_degree,(int,np.integer)) or not field.degree<=polynomial_degree<=9:raise ValueError('polynomial_degree must be an integer between the field degree and nine')
            plan_field=copy(field);plan_field.degree=int(polynomial_degree)
        self.field=field;self.host_plan=FieldPlan(plan_field,derivative);self.alphas=self.host_plan.alphas;self.components=self.host_plan.components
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
        return super().bytes+self.quadrature_bytes+(0 if extra is None else 2*extra.numel()*extra.element_size())+sum(t.numel()*t.element_size() for t in getattr(self,'_transpose_storage',()))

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

    def transpose_device(self,loads,volumes):
        """Coefficient transpose from the cached analytic integrals.

        Tensor inputs are [queries,components] and [queries]. Callers guarantee
        finite loads and nonnegative finite volumes. Warm before CUDA capture;
        returned [elements,alphas,components] storage is reused and overwritten.
        Use transpose() for the synchronizing host interface with value checks.
        """
        if self.evaluator.method not in ('analytic','conditioned_boundary','tet_quadrature'):raise NotImplementedError('Unsupported native field transpose method')
        from .search import array,MAX_BYTES
        from .solid_step import _reject_aliases
        ev=self.evaluator;device=self.values.device;o=self.owner;n=len(self.queries)
        array(loads,ev.dtype,(n,o.components),device,'transpose loads');array(volumes,ev.dtype,(n,),device,'transpose volumes')
        if not self.launched:self.launch()
        storage=getattr(self,'_transpose_storage',None)
        if storage is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm field transpose buffers before capture')
            shape=tuple(o.coefficients.shape[:3]);extra=4*(self.count+shape[0]+1)+int(np.prod(shape))*self.work.element_size()
            if self.bytes+extra>MAX_BYTES:raise ValueError('Native field transpose storage exceeds 1 GiB budget')
            order=np.argsort(self.neighbors.element,kind='stable').astype(np.int32);counts=np.bincount(self.neighbors.element,minlength=shape[0]);offsets=np.r_[0,np.cumsum(counts)].astype(np.int32)
            storage=(torch.tensor(order,device=device,dtype=torch.int32),torch.tensor(offsets,device=device,dtype=torch.int32),torch.empty(shape,device=device,dtype=ev.dtype))
            self._transpose_storage=storage;self._transpose_ready=None
            if device.type=='cuda':
                self._transpose_ready=torch.cuda.Event(external=True);self._transpose_ready.record(torch.cuda.current_stream(device))
        reverse,offsets,result=storage
        _reject_aliases((loads,volumes),(result,))
        extra=(reverse,offsets,loads,volumes,result)
        if ev.method=='tet_quadrature':
            from .tetra import field_runtime
            tensors=field_runtime(self,self.integration_plan,self.work,self.pairs)
        else:tensors=(*self.tensors,o.terms,o.factors,o.coefficients)
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device)
            if ev.method=='tet_quadrature':
                from .tetra import wait
                wait(self,self.integration_plan,tensors);stream.wait_event(self._transpose_ready)
            else:
                for ready in (ev.ready,self.ready,o.ready,self._transpose_ready):stream.wait_event(ready)
            for value in (*tensors,*extra):value.record_stream(stream)
        ev.api.transpose_launch(tensors,ev.dimensions,extra)
        return result

    def pair_transpose_device(self,loads):
        """Coefficient transpose of cached, unreduced query-element values.

        Loads have shape [pairs,components], in neighbors row order; callers
        guarantee finite values. Geometry, supports and adjacency remain fixed.
        Warm before capture. Output storage is shared with transpose_device and
        is overwritten by either call. This is a first-order device interface.
        """
        if self.evaluator.method not in ('analytic','conditioned_boundary','tet_quadrature'):raise NotImplementedError('Unsupported native field transpose method')
        from .search import array,MAX_BYTES
        from .solid_step import _reject_aliases
        ev=self.evaluator;device=self.values.device;o=self.owner;n=len(self.queries)
        array(loads,ev.dtype,(self.count,o.components),device,'pair transpose loads')
        if not self.launched:self.launch()
        storage=getattr(self,'_transpose_storage',None)
        if storage is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm field transpose buffers before capture')
            shape=tuple(o.coefficients.shape[:3]);extra=4*(self.count+shape[0]+1)+int(np.prod(shape))*self.work.element_size()
            if self.bytes+extra>MAX_BYTES:raise ValueError('Native field transpose storage exceeds 1 GiB budget')
            order=np.argsort(self.neighbors.element,kind='stable').astype(np.int32);counts=np.bincount(self.neighbors.element,minlength=shape[0]);offsets=np.r_[0,np.cumsum(counts)].astype(np.int32)
            storage=(torch.tensor(order,device=device,dtype=torch.int32),torch.tensor(offsets,device=device,dtype=torch.int32),torch.empty(shape,device=device,dtype=ev.dtype))
            self._transpose_storage=storage;self._transpose_ready=None
            if device.type=='cuda':
                self._transpose_ready=torch.cuda.Event(external=True);self._transpose_ready.record(torch.cuda.current_stream(device))
        api=getattr(self,'_pair_transpose_api',None)
        if api is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm pair transpose extension before capture')
            if ev.method=='analytic':
                from ._general_build import general_build
                api=general_build(ev.precision,ev.geometry.dimension,pair_loads=True)
            elif ev.method=='conditioned_boundary':
                from ._conditioned_build import conditioned_build
                api=conditioned_build(ev.precision,pair_loads=True)
            else:
                from ._tet_build import tet_build
                api=tet_build(ev.precision,pair_loads=True)
            self._pair_transpose_api=api
        reverse,offsets,result=storage
        _reject_aliases((loads,),(result,))
        extra=(reverse,offsets,loads,self.h,result)
        if ev.method=='tet_quadrature':
            from .tetra import field_runtime
            tensors=field_runtime(self,self.integration_plan,self.work,self.pairs)
        else:tensors=(*self.tensors,o.terms,o.factors,o.coefficients)
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device)
            if ev.method=='tet_quadrature':
                from .tetra import wait
                wait(self,self.integration_plan,tensors);stream.wait_event(self._transpose_ready)
            else:
                for ready in (ev.ready,self.ready,o.ready,self._transpose_ready):stream.wait_event(ready)
            for value in (*tensors,*extra):value.record_stream(stream)
        api.transpose_launch(tensors,ev.dimensions,extra)
        return result

    def pair_transpose(self,loads):
        """Synchronizing host pair-load transpose, with finite-value checks."""
        if isinstance(loads,torch.Tensor) and (loads.requires_grad or torch.autograd.forward_ad.unpack_dual(loads).tangent is not None):raise NotImplementedError('Higher-order field backwards are not implemented')
        loads=np.asarray(loads,dtype=np.float64).reshape(self.count,self.owner.components)
        if not np.isfinite(loads).all():raise ValueError('finite pair loads required')
        loads=torch.tensor(loads.copy(),device=self.values.device,dtype=self.evaluator.dtype)
        out=self.pair_transpose_device(loads).cpu().numpy().copy()
        return out.reshape(out.shape[:2]+self.owner.field.shape)

    def transpose(self,loads,volumes):
        """Weighted coefficient transpose, with the original host contract."""
        if self.evaluator.method not in ('analytic','conditioned_boundary','tet_quadrature'):raise NotImplementedError('Unsupported native field transpose method')
        for value in (loads,volumes):
            if isinstance(value,torch.Tensor) and (value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None):raise NotImplementedError('Higher-order field backwards are not implemented')
        loads=np.asarray(loads,dtype=np.float64).reshape(len(self.queries),self.owner.components);volumes=np.broadcast_to(np.asarray(volumes,dtype=np.float64),(len(self.queries),))
        if not np.isfinite(loads).all() or not np.isfinite(volumes).all() or np.any(volumes<0):raise ValueError('finite loads and nonnegative particle volumes required')
        ev=self.evaluator;device=self.values.device;l=torch.tensor(loads.copy(),device=device,dtype=ev.dtype);v=torch.tensor(volumes.copy(),device=device,dtype=ev.dtype)
        out=self.transpose_device(l,v).cpu().numpy().copy()
        return out.reshape(out.shape[:2]+self.owner.field.shape)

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
