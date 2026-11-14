"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Element-local polynomial fields and fused device contractions.

Straight simplices support exact rational P0–P3 basis construction. Products
are algebraic through total degree nine. Coefficients are physical monomials
in source-origin; device consumers translate them relative to each query.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, factorial
import numpy as np
import warp as wp
from ..mesh3d.fem import expansion, _lattice
from ..mesh3d.reference import _poly_mul
from .contract import Request,monomials
from .evaluate import Evaluator,Batch
from .geometry import queries_and_supports,adjacency
from .wp_func import functions
from .field_plan import PolynomialField

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@lru_cache(None)
def field_functions(precision):
    """Ordinary scalar weights shared by every output and physical transpose."""
    api=functions(precision)
    real,vec=api.real,api.vec
    power=api.power

    @wp.kernel
    def weights(queries: wp.array(dtype=vec),supports: wp.array(dtype=real),
                pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),
                origins: wp.array(dtype=vec),moments: wp.array2d(dtype=real),
                terms: wp.array2d(dtype=int),factors: wp.array(dtype=real),
                offsets: wp.array(dtype=int),relative: wp.array(dtype=vec),out: wp.array2d(dtype=real)):
        row,a=wp.tid()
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

    @wp.kernel
    def contract(weights: wp.array2d(dtype=real),pe: wp.array(dtype=int),
                 coefficients: wp.array3d(dtype=real),out: wp.array2d(dtype=real)):
        row,col=wp.tid()
        total=real(0.0)
        residual=real(0.0)
        for a in range(weights.shape[1]):
            value=coefficients[pe[row],a,col]*weights[row,a]
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[row,col]=total+residual

    @wp.kernel
    def transpose(weights: wp.array2d(dtype=real),pq: wp.array(dtype=int),
                  reverse: wp.array(dtype=int),offsets: wp.array(dtype=int),
                  loads: wp.array2d(dtype=real),volumes: wp.array(dtype=real),out: wp.array3d(dtype=real)):
        ei,a,c=wp.tid()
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
    return weights,contract,transpose


class FieldEvaluator:
    def __init__(self,field,*,derivative=(),kernel="w2",precision="float64",device="cpu",compact=True,search="host"):
        self.field=field
        self.alphas=monomials(field.geometry.dimension,field.degree)
        self.evaluator=Evaluator(field.geometry,[Request(a,derivative) for a in self.alphas],kernel=kernel,precision=precision,device=device,compact=compact,search=search)
        ev=self.evaluator
        terms=[]; factors=[]
        ids={a:i for i,a in enumerate(self.alphas)}
        for i,a in enumerate(self.alphas):
            for beta in product(*(range(t+1) for t in a)):
                terms.append([i,ids[beta]]+[x-y for x,y in zip(a,beta)]+[0]*(3-len(a)))
                factors.append(np.prod([comb(x,y) for x,y in zip(a,beta)]))
        self.terms=wp.array(np.array(terms,dtype=np.int32),dtype=int,device=ev.device)
        self.factors=wp.array(factors,dtype=ev.api.real,device=ev.device)
        origins=np.pad(field.origins,((0,0),(0,3-field.geometry.dimension)))-ev.coordinate_origin
        if ev.api.local_geometry:
            origins=np.zeros_like(origins)
        self.origins=wp.array(origins,dtype=ev.api.vec,device=ev.device)
        self.components=int(np.prod(field.shape))
        coeff=np.zeros((len(field.coefficients),len(self.alphas),self.components))
        for e,p in enumerate(field.coefficients):
            for a,c in p.items():
                coeff[e,ids[a]]=np.ravel(c)
        if ev.api.field_dtype==wp.float32:
            with np.errstate(over="ignore",under="ignore"):
                coeff=coeff.astype(np.float32)
            if not np.isfinite(coeff).all():
                raise ValueError("field coefficients exceed finite fp32 storage range")
        self.coefficients=wp.array(coeff,dtype=ev.api.field_dtype,device=ev.device)
        counts=np.bincount(np.array(terms)[:,0],minlength=len(self.alphas))
        self.term_offsets=wp.array(np.r_[0,np.cumsum(counts)].astype(np.int32),dtype=int,device=ev.device)
        self.weight_kernel,self.contract_kernel,self.transpose_kernel=field_functions(precision)
        self.static_bytes=ev.static_bytes+sum(a.capacity for a in (self.terms,self.factors,self.origins,self.coefficients,self.term_offsets))

    def update_coefficients_device(self,coefficients):
        """Copy a same-layout selected-dtype coefficient snapshot without allocation.

        Degree, geometry and field shape are immutable; recompile to change them.
        Completed weights remain independent of coefficients. The caller validates
        physical coefficients; material models require their own recompilation.
        """
        ev=self.evaluator
        if not isinstance(coefficients,wp.array) or coefficients.shape!=self.coefficients.shape or coefficients.dtype!=ev.api.real or coefficients.device!=ev.device:
            raise ValueError("coefficient array must match compiled shape, precision and device")
        wp.copy(self.coefficients,coefficients)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        ev=self.evaluator
        q,h=queries_and_supports(ev.geometry,queries,supports)
        ev._check_storage(q,h)
        if neighbors is None:
            neighbors=ev._neighbors(q,h,exhaustive=exhaustive,periods=periods)
        neighbors.validate(ev.geometry,q,h)
        if periods is not None and tuple(periods)!=neighbors.periodic:
            raise ValueError("adjacency periodicity does not match the request")
        ev._check_domain(q,h,neighbors)
        return FieldBatch(self,q,h,neighbors)

    def evaluate(self,queries,supports,**kwargs):
        batch=self.prepare(queries,supports,**kwargs)
        batch.launch()
        return batch.numpy().reshape((len(batch.queries),)+self.field.shape)

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        q,h,neighbors=self.evaluator._device_inputs(local_queries,supports,pair_capacity)
        return FieldBatch(self,q,h,neighbors).update_device(local_queries,supports)

    def iter_evaluate(self,queries,supports,**options):
        from .streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from .streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)


class FieldBatch(Batch):
    def __init__(self,owner,queries,supports,neighbors):
        super().__init__(owner.evaluator,queries,supports,neighbors,columns=owner.components)
        self.owner=owner
        self.launched=False
        self.moments=wp.empty((self.count,len(owner.alphas)),dtype=self.evaluator.api.real,device=self.evaluator.device)
        self.field_weights=wp.empty_like(self.moments)
        self.field_relative=wp.empty(self.count,dtype=self.evaluator.api.vec,device=self.evaluator.device)
        order=np.argsort(neighbors.element,kind="stable").astype(np.int32)
        counts=np.bincount(neighbors.element,minlength=len(owner.field.geometry.elements))
        self.reverse=wp.array(order,dtype=int,device=self.evaluator.device)
        self.reverse_offsets=wp.array(np.r_[0,np.cumsum(counts)].astype(np.int32),dtype=int,device=self.evaluator.device)

    @property
    def bytes(self):
        return super().bytes+self.reverse.capacity+self.reverse_offsets.capacity+self.moments.capacity+self.field_weights.capacity+self.field_relative.capacity

    def integrate(self):
        ev=self.evaluator
        if self.count:
            wp.launch(ev.api.batch,self.count,inputs=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,
                self.integration_plan,ev.scales,self.work,self.moments],device=ev.device)

    def translate(self):
        ev=self.evaluator; o=self.owner
        if self.count:
            wp.launch(o.weight_kernel,self.field_weights.shape,inputs=[self.q,self.h,self.pq,self.pe,self.shifts,
                o.origins,self.moments,o.terms,o.factors,o.term_offsets,self.field_relative,self.field_weights],device=ev.device)

    def contract(self):
        ev=self.evaluator; o=self.owner
        if self.count:
            wp.launch(o.contract_kernel,self.pairs.shape,inputs=[self.field_weights,self.pe,o.coefficients,self.pairs],device=ev.device)
        if len(self.queries):
            wp.launch(self.reduce,self.values.shape,inputs=[self.offsets,self.pairs,self.values],device=ev.device)

    def launch(self):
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
        ev=self.evaluator
        for array,shape in ((loads,(len(self.queries),self.owner.components)),
                            (volumes,(len(self.queries),)),(out,self.owner.coefficients.shape)):
            if not isinstance(array,wp.array) or array.shape!=shape or array.dtype!=ev.api.real or array.device!=ev.device:
                raise ValueError("transpose arrays must match batch shape, precision and device")
        if not self.launched:raise RuntimeError("launch the field batch before its physical transpose")
        if np.prod(out.shape):
            wp.launch(self.owner.transpose_kernel,out.shape,inputs=[self.field_weights,self.pq,self.reverse,self.reverse_offsets,loads,volumes,out],device=ev.device)
        return out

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
    Vector divergence/curl differentiate W in the query coordinate. Each
    derivative batch reuses one adjacency; this wrapper is not a fused jet.
    """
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
