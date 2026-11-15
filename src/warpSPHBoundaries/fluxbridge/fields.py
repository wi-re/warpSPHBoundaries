"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Element-local polynomial fields and fused device contractions.

Straight simplices support exact rational P0–P3 basis construction. Products
are algebraic through total degree nine. Coefficients are physical monomials
in position - geometry.origins (the 2D triangle centroid); device consumers
translate weights once relative to that origin for each query.
"""
from functools import lru_cache
from itertools import product
from math import comb, factorial, prod
import numpy as np
import warp as wp
from .contract import Request,monomials
from .evaluate import Evaluator,Batch
from .geometry import queries_and_supports,adjacency
from .wp_func import functions
from .field_plan import PolynomialField
from .device_buffers import require_array
from ._device_actions import kernels as action_kernels

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@lru_cache(None)
def field_functions(precision):
    """Ordinary scalar weights shared by every output and physical transpose."""
    api=functions(precision)
    real,vec=api.real,api.vec
    power=api.power

    @wp.func
    def weight_row(queries: wp.array(dtype=vec),supports: wp.array(dtype=real),
                pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),
                origins: wp.array(dtype=vec),moments: wp.array2d(dtype=real),
                terms: wp.array2d(dtype=int),factors: wp.array(dtype=real),
                offsets: wp.array(dtype=int),relative: wp.array(dtype=vec),out: wp.array2d(dtype=real),row: int,a: int):
        qi=pq[row]
        delta=queries[qi]-shifts[row]-origins[pe[row]]
        if a==0:relative[row]=delta
        total=real(0.0)
        residual=real(0.0)
        for t in range(offsets[a],offsets[a+1]):
            value=factors[t]*moments[row,terms[t,1]]
            for j in range(3):
                value=value*power(delta[j],terms[t,2+j])
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[row,a]=total+residual

    @wp.func
    def contract_row(weights: wp.array2d(dtype=real),pe: wp.array(dtype=int),
                 coefficients: wp.array3d(dtype=real),out: wp.array2d(dtype=real),row: int,col: int):
        total=real(0.0)
        residual=real(0.0)
        for a in range(weights.shape[1]):
            value=coefficients[pe[row],a,col]*weights[row,a]
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[row,col]=total+residual

    @wp.func
    def transpose_row(weights: wp.array2d(dtype=real),pq: wp.array(dtype=int),
                  reverse: wp.array(dtype=int),offsets: wp.array(dtype=int),
                  loads: wp.array2d(dtype=real),volumes: wp.array(dtype=real),out: wp.array3d(dtype=real),ei: int,a: int,c: int):
        total=real(0.0)
        residual=real(0.0)
        for k in range(offsets[ei],offsets[ei+1]):
            row=reverse[k]
            qi=pq[row]
            value=volumes[qi]*loads[qi,c]*weights[row,a]
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[ei,a,c]=total+residual
    @wp.kernel
    def weights_resident(queries: wp.array(dtype=vec),supports: wp.array(dtype=real),
                pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),
                origins: wp.array(dtype=vec),moments: wp.array2d(dtype=real),
                terms: wp.array2d(dtype=int),factors: wp.array(dtype=real),
                offsets: wp.array(dtype=int),relative: wp.array(dtype=vec),out: wp.array2d(dtype=real),status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
        row,a=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:weight_row(queries,supports,pq,pe,shifts,origins,moments,terms,factors,offsets,relative,out,row,a)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[row,a]=value
            if a==0:relative[row]=vec(real(0.0))

    @wp.kernel
    def contract_resident(weights: wp.array2d(dtype=real),pe: wp.array(dtype=int),
                 coefficients: wp.array3d(dtype=real),out: wp.array2d(dtype=real),status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
        row,col=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:contract_row(weights,pe,coefficients,out,row,col)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[row,col]=value

    @wp.kernel
    def transpose_resident(weights: wp.array2d(dtype=real),pq: wp.array(dtype=int),
                  reverse: wp.array(dtype=int),offsets: wp.array(dtype=int),
                  loads: wp.array2d(dtype=real),volumes: wp.array(dtype=real),out: wp.array3d(dtype=real),status: wp.array(dtype=int)):
        ei,a,c=wp.tid()
        if status[0]==0:transpose_row(weights,pq,reverse,offsets,loads,volumes,out,ei,a,c)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[ei,a,c]=value

    return weights_resident,contract_resident,transpose_resident


class FieldEvaluator:
    def __init__(self,field,*,derivative=(),kernel="w2",precision="float64",device="cpu",compact=True,search=None,differential=False,hessian=False):
        if not isinstance(derivative,(tuple,list)):raise ValueError('derivative axes must be static Python tuples or lists')
        if type(differential) is not bool or type(hessian) is not bool:raise ValueError('differential/hessian flags must be boolean metadata')
        if hessian and not differential:raise ValueError('hessian requires differential=True')
        if differential and (derivative or not getattr(field.geometry,'device_resident',False)):
            raise NotImplementedError('differential batches require typed device triangles and no separate derivative')
        self.differential=bool(differential);self.hessian=bool(hessian)
        self.derivatives=((),(0,),(1,))+(((0,0),(0,1),(1,1)) if hessian else ()) if differential else (tuple(derivative),)
        if not isinstance(field,PolynomialField):raise ValueError('requires a typed PolynomialField')
        self.field=field
        if getattr(field,'device_resident',False) and (field.geometry.precision!=precision or field.geometry.device!=wp.get_device(device)):
            raise ValueError('field evaluator dtype/device must match device geometry/coefficients')
        self.alphas=monomials(field.geometry.dimension,field.degree)
        require_array(field.coefficients,(field.geometry.element_count,len(self.alphas),prod(field.shape)),
                      field.geometry.elements.dtype,field.geometry.device,'field snapshot coefficients')
        require_array(field.status,(1,),wp.int32,field.geometry.device,'field snapshot status')
        self.evaluator=Evaluator(field.geometry,[Request(a,ds) for ds in self.derivatives for a in self.alphas],kernel=kernel,precision=precision,device=device,compact=compact,search=search)
        ev=self.evaluator
        self.coefficient_generation=wp.zeros(1,dtype=wp.int64,device=ev.device)
        self.coefficient_geometry_generation=wp.clone(field.geometry_generation,requires_grad=False)
        if self.differential:
            from ._device_differential import compact_plan
            compact_plan(ev)
        terms=[]; factors=[]
        ids={a:i for i,a in enumerate(self.alphas)}
        for i,a in enumerate(self.alphas):
            for beta in product(*(range(t+1) for t in a)):
                terms.append([i,ids[beta]]+[x-y for x,y in zip(a,beta)]+[0]*(3-len(a)))
                factors.append(prod(comb(x,y) for x,y in zip(a,beta)))
        self.terms=wp.array(terms,dtype=int,device=ev.device).reshape((len(terms),5))
        self.factors=wp.array(factors,dtype=ev.api.real,device=ev.device)
        self.components=prod(field.shape)
        self.origins=field.origins
        self.coefficients=wp.clone(field.coefficients,requires_grad=False)
        self.coefficient_status=wp.clone(field.status,requires_grad=False)
        ev.status_source=self.coefficient_status
        offsets=[0]
        for alpha in self.alphas:offsets.append(offsets[-1]+prod(a+1 for a in alpha))
        self.term_offsets=wp.array(offsets,dtype=int,device=ev.device)
        (self.resident_weight_kernel,self.resident_contract_kernel,self.resident_transpose_kernel)=field_functions(precision)
        self.static_bytes=ev.static_bytes+sum(a.capacity for a in (self.terms,self.factors,self.origins,self.coefficients,self.term_offsets,self.coefficient_generation,self.coefficient_geometry_generation))

    def update_coefficients_device(self,coefficients):
        """Copy a same-layout selected-dtype coefficient snapshot without allocation.

        Degree, geometry and field shape are immutable; recompile to change them.
        Completed weights remain independent of coefficients. The caller validates
        physical coefficients; material models require their own recompilation.
        """
        ev=self.evaluator
        require_array(coefficients,self.coefficients.shape,ev.api.real,ev.device,"coefficients")
        from ._device_lifetime import advance
        wp.launch(advance,1,inputs=[self.coefficient_generation],device=ev.device)
        wp.copy(self.coefficient_geometry_generation,ev.geometry.generation)
        wp.copy(self.coefficients,coefficients)
        if hasattr(self,'coefficient_status'):
            from ._device_geometry import coefficient_guard
            wp.copy(self.coefficient_status,ev.geometry_status)
            if coefficients.size:wp.launch(coefficient_guard(ev.precision),coefficients.shape,inputs=[coefficients,self.coefficient_status],device=ev.device)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        raise ValueError('host query preparation is removed; use prepare_device with typed queries/supports and pair_capacity')

    def evaluate(self,queries,supports,**kwargs):
        batch=self.prepare(queries,supports,**kwargs)
        batch.launch()
        return batch.numpy().reshape((len(batch.queries),)+self.field.shape)

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        q,h,neighbors=self.evaluator._device_inputs(local_queries,supports,pair_capacity,build_reverse=not self.differential)
        return FieldBatch(self,neighbors).update_device(local_queries,supports)

    def iter_evaluate(self,queries,supports,**options):
        from .streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from .streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)


class FieldBatch(Batch):
    def __init__(self,owner,neighbors):
        if not owner.differential and not getattr(neighbors,'build_reverse',True):
            raise ValueError('ordinary field batches require reverse CSR for physical transpose')
        workspace_count=None
        if owner.differential:
            from ._device_differential import workspace_budget
            ev=owner.evaluator
            per_worker=(ev.width+len(ev.host_plan.requests))*wp.types.type_size_in_bytes(ev.api.real)
            workspace_count=min(neighbors.pair_capacity,max(1,workspace_budget(ev.device)//per_worker))
            if ev.device.is_cuda:workspace_count=min(workspace_count,ev.device.sm_count*512)
        super().__init__(owner.evaluator,neighbors,columns=owner.components*len(owner.derivatives),
                         workspace_count=workspace_count,value_columns=owner.components,
                         transpose_workspace=owner.differential and owner.evaluator.device.is_cuda)
        self.owner=owner
        self.launched=False
        moment_shape=(self.count if workspace_count is None else workspace_count,len(owner.alphas)*len(owner.derivatives))
        transposed=owner.differential and self.evaluator.device.is_cuda
        self.moments_storage=wp.empty(moment_shape[::-1] if transposed else moment_shape,dtype=self.evaluator.api.real,device=self.evaluator.device)
        self.moments=self.moments_storage.transpose() if transposed else self.moments_storage
        self.field_weights=wp.empty((0,0),dtype=self.evaluator.api.real,device=self.evaluator.device) if owner.differential else wp.empty_like(self.moments)
        self.field_relative=wp.empty(0 if owner.differential else self.count,dtype=self.evaluator.api.vec,device=self.evaluator.device)
        self.transpose_status=wp.zeros(1,dtype=int,device=self.evaluator.device)
        self.transpose_launched=False
        self.moments_generation=wp.full(0 if owner.differential else 1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.weights_generation=wp.full(0 if owner.differential else 1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.result_query_generation=wp.full(1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.result_coefficient_generation=wp.full(1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.moments_status=wp.zeros(0 if owner.differential else 1,dtype=int,device=self.evaluator.device)
        self.weights_status=wp.zeros(0 if owner.differential else 1,dtype=int,device=self.evaluator.device)
        self.result_status=wp.zeros(1,dtype=int,device=self.evaluator.device)
        self.contracted=False
        self.transpose_guard=action_kernels(self.evaluator.precision).transpose
        self.reverse=neighbors.reverse;self.reverse_offsets=neighbors.reverse_offsets
        if owner.differential:
            from ._device_differential import initialize
            initialize(self)

    @property
    def bytes(self):
        extra=sum(getattr(self,name).capacity for name in ('gradient','hessian','laplacian','divergence','curl')) if self.owner.differential else 0
        return super().bytes+(0 if self.sparse else self.reverse.capacity+self.reverse_offsets.capacity)+self.moments_storage.capacity+self.field_weights.capacity+self.field_relative.capacity+self.transpose_status.capacity+self.moments_generation.capacity+self.weights_generation.capacity+self.result_query_generation.capacity+self.result_coefficient_generation.capacity+self.moments_status.capacity+self.weights_status.capacity+self.result_status.capacity+extra

    def integrate_into(self,out):
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        return super().integrate_into(out)

    def integrate(self):
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        self.transpose_launched=False
        self.integrate_into(self.moments)
        wp.copy(self.moments_generation,self.query_generation)
        wp.copy(self.moments_status,self.status)

    def translate(self):
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        ev=self.evaluator; o=self.owner
        from ._device_lifetime import stage_status
        wp.launch(stage_status,1,inputs=[self.moments_status,self.query_generation,self.moments_generation,self.status],device=ev.device)
        self.refresh_geometry_status(self.status)
        if self.count:
            args=[self.q,self.h,self.pq,self.pe,self.shifts,o.origins,self.moments,o.terms,o.factors,o.term_offsets,self.field_relative,self.field_weights]
            wp.launch(o.resident_weight_kernel,self.field_weights.shape,inputs=args+[self.status,self.neighbors.live_count],device=ev.device)
        wp.copy(self.weights_generation,self.moments_generation)
        wp.copy(self.weights_status,self.status)

    def contract(self):
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        ev=self.evaluator; o=self.owner
        from ._device_lifetime import stage_status
        wp.launch(stage_status,1,inputs=[self.weights_status,self.query_generation,self.weights_generation,self.status],device=ev.device)
        self.refresh_geometry_status(self.status)
        if ev.status_source is not None:
            from .evaluate import _join_status
            wp.launch(_join_status,1,inputs=[ev.status_source,self.status],device=ev.device)
        if self.count:
            args=[self.field_weights,self.pe,o.coefficients,self.pairs]
            wp.launch(o.resident_contract_kernel,self.pairs.shape,inputs=args+[self.status,self.neighbors.live_count],device=ev.device)
        self.reduce_into()
        self.record_result(self.weights_generation)

    def record_result(self,query_generation):
        wp.copy(self.result_query_generation,query_generation)
        wp.copy(self.result_coefficient_generation,self.owner.coefficient_generation)
        wp.copy(self.result_status,self.status)
        self.contracted=True

    def launch(self):
        if self.owner.differential:
            from ._device_differential import launch
            result=launch(self)
            self.record_result(self.query_generation)
            return result
        self.integrate()
        self.translate()
        self.contract()
        self.launched=True
        return self.values

    def transpose_device(self,loads,volumes,out):
        """Allocation-free physical coefficient transpose into caller-owned storage.

        Uses weights from the last launch. Call launch after changing inputs.
        This is physical assembly, not a VJP of geometry or integration.
        """
        if self.owner.differential:raise NotImplementedError('physical transpose of differential bundles is not implemented')
        ev=self.evaluator
        for name,array,shape in (("loads",loads,(self.query_count,self.owner.components)),
                                 ("volumes",volumes,(self.query_count,)),("coefficient loads",out,self.owner.coefficients.shape)):
            require_array(array,shape,ev.api.real,ev.device,name)
        # Device generations diagnose unavailable/stale weights even when
        # Python flags have not observed an independently replayed update graph.
        if not self.launched and not self.device_prepared:raise RuntimeError("launch the field batch before its physical transpose")
        self.refresh_status()
        wp.copy(self.transpose_status,self.status)
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[self.query_generation,self.weights_generation,self.weights_status,self.transpose_status],device=ev.device)
        if self.query_count:
            wp.launch(self.transpose_guard,self.query_count,inputs=[loads,volumes,self.transpose_status],device=ev.device)
        if all(out.shape):
            args=[self.field_weights,self.pq,self.reverse,self.reverse_offsets,loads,volumes,out]
            kernel=self.owner.resident_transpose_kernel
            wp.launch(kernel,out.shape,inputs=args+[self.transpose_status],device=ev.device)
        self.transpose_launched=True
        return out

    def check(self):
        super().check()
        if self.contracted:
            from ._device_lifetime import result_status
            wp.launch(result_status,1,inputs=[self.result_status,self.query_generation,self.result_query_generation,
                self.owner.coefficient_generation,self.result_coefficient_generation,self.status],device=self.evaluator.device)
            code=int(self.status.numpy()[0])
            if code==7:raise ValueError('stale field result: relaunch after query or coefficient updates')
            if code:raise ValueError('invalid retained field result: rerun the producing stages after valid updates')
        if self.transpose_launched and int(self.transpose_status.numpy()[0]):
            raise ValueError('stale field weights or invalid physical transpose inputs: relaunch after query updates; finite loads and nonnegative finite volumes required')
        return self

    def transpose(self,loads,volumes):
        if not self.launched:
            self.launch()
        o=self.owner; ev=self.evaluator
        loads=np.asarray(loads,dtype=np.float64).reshape(len(self.queries),o.components)
        volumes=np.broadcast_to(np.asarray(volumes,dtype=np.float64),(len(self.queries),))
        if not np.isfinite(loads).all() or not np.isfinite(volumes).all() or np.any(volumes<0):
            raise ValueError("finite loads and nonnegative particle volumes required")
        l=wp.array(loads,dtype=ev.api.real,device=ev.device)
        v=wp.array(volumes,dtype=ev.api.real,device=ev.device)
        shape=self.owner.coefficients.shape
        out=wp.zeros(shape,dtype=ev.api.real,device=ev.device)
        self.transpose_device(l,v,out)
        return out.numpy().reshape(shape[:2]+o.field.shape)


def differential(field,queries,supports,*,hessian=False,**options):
    """Batched interpolation and kernel-derivative contractions.

    Gradient index order is [query, field components..., derivative axis].
    Vector divergence/curl differentiate W in the query coordinate. Typed device
    triangles use a shared union jet. The older host branch uses separate batches.
    """
    if getattr(field.geometry,'device_resident',False):
        pair_capacity=options.pop('pair_capacity',None)
        if pair_capacity is None:raise ValueError('device differential requires explicit pair_capacity')
        owner=FieldEvaluator(field,differential=True,hessian=hessian,**options)
        batch=owner.prepare_device(queries,supports,pair_capacity=pair_capacity)
        result=batch.launch()
        # Returned tensors own the asynchronous preparation/workspace lifetime.
        for array in result.values():array._fluxbridge_batch=batch
        return result
    geometry=field.geometry
    neighbors=options.pop("neighbors",None)
    compile_options={k:options.pop(k) for k in list(options) if k in ("kernel","precision","device","compact","search")}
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
