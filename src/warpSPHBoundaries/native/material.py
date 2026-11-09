"""Native material primals and local first-order pullbacks; no fluid solver."""
from copy import copy
from typing import NamedTuple
import numpy as np
import torch
from ..fluxbridge.material_plan import MaterialData,AffineMaterialData,DragResult,check_psd
from ..fluxbridge.field_plan import PolynomialField
from .fields import FieldEvaluator
from ._build import build

_OPTIONS=('kernel','precision','device','compact','method','nodes','preparation','search')

class MaterialVJP(NamedTuple):
    velocity:torch.Tensor
    masses:torch.Tensor
    velocity_gradient:torch.Tensor | None

class ResistanceMaterial(MaterialData):
    def prepare_control_vjp(self,queries,supports,**options):
        """Opt-in structural polynomial cache for original material-control VJPs."""
        from ._material_controls import prepare_control_vjp
        return prepare_control_vjp(self,queries,supports,**options)
    def prepare(self,queries,supports,**options):
        compile_options={k:options.pop(k) for k in list(options) if k in _OPTIONS}
        ev=FieldEvaluator(self.field,**compile_options)
        return MaterialBatch(self,ev.prepare(queries,supports,**options))
    def compile(self,**options):return MaterialEvaluator(self,MaterialBatch,**options)

class AffineResistanceMaterial(AffineMaterialData,ResistanceMaterial):
    def prepare(self,queries,supports,**options):
        compile_options={k:options.pop(k) for k in list(options) if k in _OPTIONS}
        ev=FieldEvaluator(self.field,**compile_options)
        return AffineMaterialBatch(self,ev.prepare(queries,supports,**options))
    def compile(self,**options):return MaterialEvaluator(self,AffineMaterialBatch,**options)

class MaterialEvaluator:
    def __init__(self,material,batch_type,**options):
        self.material=copy(material)
        for name in ('field','test','resistance','skeleton'):
            field=getattr(material,name);setattr(self.material,name,PolynomialField(field.geometry,field.coefficients))
        for name in ('offsets','controls','affine_offsets'):
            if hasattr(material,name):
                array=np.array(getattr(material,name),copy=True);array.flags.writeable=False;setattr(self.material,name,array)
        self.material.provenance=dict(material.provenance);self.evaluator=FieldEvaluator(self.material.field,**options);self.batch_type=batch_type
    def prepare(self,queries,supports,**options):return self.batch_type(self.material,self.evaluator.prepare(queries,supports,**options))
    def apply_streamed(self,queries,supports,fluid_velocity,masses,velocity_gradient=None,**options):
        from ..fluxbridge.streaming import apply_material_streamed
        return apply_material_streamed(self,queries,supports,fluid_velocity,masses,velocity_gradient,**options)

class MaterialBatch:
    affine=False
    def __init__(self,material,batch):
        self.material=material;self.batch=batch;ev=batch.evaluator;d=material.geometry.dimension;N=len(batch.queries);E=len(material.geometry.elements);A=material.test.shape[0]
        self.force=torch.empty((N,d),device=ev.device,dtype=ev.dtype);self.reaction=torch.empty((E,A,d),device=ev.device,dtype=ev.dtype);self.power=torch.empty(N,device=ev.device,dtype=ev.dtype)
        self.gradient_load=torch.empty((N,d,d) if self.affine else (1,),device=ev.device,dtype=ev.dtype);self.rhs=torch.empty((N,d) if self.affine else (1,),device=ev.device,dtype=ev.dtype)
        order=np.argsort(batch.neighbors.element,kind='stable').astype(np.int32);counts=np.bincount(batch.neighbors.element,minlength=E)
        self.reverse=torch.tensor(order.copy(),device=ev.device,dtype=torch.int32);self.reverse_offsets=torch.tensor(np.r_[0,np.cumsum(counts)].astype(np.int32),device=ev.device,dtype=torch.int32)
        self.empty=torch.zeros(1,device=ev.device,dtype=ev.dtype)
        self.dimensions=[d,batch.columns,A,*map(int,material.offsets[1:5]),*(map(int,material.affine_offsets[1:5]) if self.affine else (0,0,0,0))]
        self.family='affine' if self.affine else 'material';self.op=getattr(build(self.family),self.family+'_apply');self.ready=None
        if ev.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(ev.device))

    @property
    def bytes(self):return self.batch.bytes+sum(t.numel()*t.element_size() for t in (self.force,self.reaction,self.power,self.gradient_load,self.rhs,self.reverse,self.reverse_offsets,self.empty)+getattr(self,'_vjp_buffers',())+getattr(self,'_coefficient_buffers',()))

    def apply_device(self,velocity,masses,velocity_gradient=None):
        ev=self.batch.evaluator;b=self.batch
        if not self.affine and velocity_gradient is not None:raise ValueError('Base resistance material does not consume a velocity gradient')
        if velocity.shape!=self.force.shape or masses.shape!=(len(b.queries),) or (self.affine and (velocity_gradient is None or velocity_gradient.shape!=self.gradient_load.shape)):raise ValueError('particle array shape mismatch')
        inputs=(velocity,masses)+( (velocity_gradient,) if self.affine else ())
        if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in inputs):raise NotImplementedError('Automatic native material AD is not registered; use apply_vjp_device for supplied-input VJPs')
        b.launch()
        tensors=(b.values,b.pairs,b.pq,self.reverse,self.reverse_offsets,b.offsets,b.evaluation_queries,velocity,masses,velocity_gradient if self.affine else self.empty,self.force,self.reaction,self.power,self.gradient_load,self.rhs)
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device);stream.wait_event(self.ready)
            for t in tensors:t.record_stream(stream)
        self.op(tensors,self.dimensions)
        return (self.force,self.gradient_load,self.reaction,self.power) if self.affine else (self.force,self.reaction,self.power)

    def apply_autograd(self,velocity,masses,velocity_gradient=None):
        """Opt-in first-order Torch reverse AD in supplied inputs; owned outputs.

        Output ordering matches apply_device. Geometry, supports and material
        coefficients are fixed. See the module adapter for derivative limits.
        """
        from ._material_autograd import apply_autograd
        return apply_autograd(self,velocity,masses,velocity_gradient)

    def apply_vjp_device(self,velocity,masses,force_bar,reaction_bar,power_bar,velocity_gradient=None,*,gradient_bar=None,forcing_bar=None):
        """First-order supplied-input VJP of the material action.

        Differentiates force/reaction/per-query dissipation, plus affine gradient
        load and forcing when provided. Geometry, supports, field coefficients
        and adjacency are fixed. Refreshes field moments as apply_device does.
        Inputs are contiguous device tensors; their finite/nonnegative-mass
        preconditions match apply_device. Returned storage is reused; warm once
        before CUDA capture. No automatic or higher-order AD is registered.
        """
        from .search import array,MAX_BYTES
        from .solid_step import _reject_aliases
        b=self.batch;ev=b.evaluator;device=b.values.device;n=len(b.queries);d=ev.geometry.dimension
        inputs=(velocity,masses,force_bar,reaction_bar,power_bar)
        shapes=((n,d),(n,),(n,d),tuple(self.reaction.shape),(n,))
        for value,shape,name in zip(inputs,shapes,('velocity','masses','force cotangent','reaction cotangent','dissipation cotangent')):array(value,ev.dtype,shape,device,name)
        if not self.affine and any(x is not None for x in (velocity_gradient,gradient_bar,forcing_bar)):raise ValueError('Base resistance VJP does not consume affine inputs/cotangents')
        if self.affine:
            array(velocity_gradient,ev.dtype,(n,d,d),device,'velocity gradient')
            if gradient_bar is not None:array(gradient_bar,ev.dtype,(n,d,d),device,'gradient cotangent')
            if forcing_bar is not None:array(forcing_bar,ev.dtype,(n,d),device,'forcing cotangent')
        supplied=(*inputs,*(x for x in (velocity_gradient,gradient_bar,forcing_bar) if x is not None))
        buffers=getattr(self,'_vjp_buffers',None)
        if buffers is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm material VJP buffers before capture')
            extra=n*(d+1+(2*d*d+d if self.affine else 0))*b.values.element_size()
            if self.bytes+extra>MAX_BYTES:raise ValueError('Native material VJP storage exceeds 1 GiB budget')
            buffers=(torch.empty_like(velocity),torch.empty_like(masses))
            if self.affine:buffers+= (torch.empty_like(velocity_gradient),torch.zeros_like(velocity_gradient),torch.zeros_like(velocity))
            self._vjp_buffers=buffers
        outputs=buffers[:3] if self.affine else buffers[:2]
        if self.affine:
            gradient_bar=buffers[3] if gradient_bar is None else gradient_bar;forcing_bar=buffers[4] if forcing_bar is None else forcing_bar
        else:velocity_gradient=gradient_bar=forcing_bar=self.empty
        inputs=(*inputs,velocity_gradient,gradient_bar,forcing_bar)
        _reject_aliases(supplied,buffers)
        b.launch()
        tensors=(b.values,b.pairs,b.pe,b.offsets,b.evaluation_queries,velocity,masses,velocity_gradient,force_bar,reaction_bar,power_bar,gradient_bar,forcing_bar,*outputs)
        if not self.affine:tensors+= (self.empty,)
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device);stream.wait_event(self.ready)
            for t in tensors:t.record_stream(stream)
        build('material_vjp').material_vjp(tensors,self.dimensions,self.affine)
        return MaterialVJP(buffers[0],buffers[1],buffers[2] if self.affine else None)

    def coefficient_vjp_device(self,velocity,masses,force_bar,reaction_bar,power_bar,velocity_gradient=None,*,gradient_bar=None,forcing_bar=None):
        """First-order VJP in physical packed material-field coefficients.

        Returns [element,alpha,component] in batch.owner.alphas/component order,
        shared with field transpose storage. Original resistance/skeleton/test
        control mappings and geometry/support/CSR are fixed. Inputs must not alias
        batch storage. They follow
        apply_vjp_device's finite/nonnegative-mass device preconditions. Warm
        before capture. Warm calls reuse fixed primal moments without rerunning
        integration. No automatic or higher-order AD is registered here.
        """
        from .search import array,MAX_BYTES
        from .solid_step import _reject_aliases
        b=self.batch;ev=b.evaluator;device=b.values.device;n=len(b.queries);d=ev.geometry.dimension
        inputs=(velocity,masses,force_bar,reaction_bar,power_bar)
        shapes=((n,d),(n,),(n,d),tuple(self.reaction.shape),(n,))
        for value,shape,name in zip(inputs,shapes,('velocity','masses','force cotangent','reaction cotangent','dissipation cotangent')):array(value,ev.dtype,shape,device,name)
        if not self.affine and any(x is not None for x in (velocity_gradient,gradient_bar,forcing_bar)):raise ValueError('Base resistance coefficient VJP does not consume affine inputs/cotangents')
        if self.affine:
            array(velocity_gradient,ev.dtype,(n,d,d),device,'velocity gradient')
            if gradient_bar is not None:array(gradient_bar,ev.dtype,(n,d,d),device,'gradient cotangent')
            if forcing_bar is not None:array(forcing_bar,ev.dtype,(n,d),device,'forcing cotangent')
        supplied=(*inputs,*(x for x in (velocity_gradient,gradient_bar,forcing_bar) if x is not None))
        buffers=getattr(self,'_coefficient_buffers',None)
        if buffers is None:
            if device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm material coefficient VJP before capture')
            extra=(b.count*b.columns+(n*(d*d+d) if self.affine else 0))*b.values.element_size()
            if getattr(b,'_transpose_storage',None) is None:
                shape=tuple(b.owner.coefficients.shape[:3]);extra+=4*(b.count+shape[0]+1)+int(np.prod(shape))*b.values.element_size()
            if self.bytes+extra>MAX_BYTES:raise ValueError('Native material coefficient VJP storage exceeds 1 GiB budget')
            buffers=(torch.empty_like(b.pairs),)
            if self.affine:buffers+=(torch.zeros_like(velocity_gradient),torch.zeros_like(velocity))
            self._coefficient_buffers=buffers
        _reject_aliases(supplied,(*buffers,*b.tensors,*getattr(b,'_transpose_storage',())))
        if self.affine:
            gradient_bar=buffers[1] if gradient_bar is None else gradient_bar;forcing_bar=buffers[2] if forcing_bar is None else forcing_bar
        else:velocity_gradient=gradient_bar=forcing_bar=self.empty
        if not b.launched:b.launch()
        tensors=(b.evaluation_queries,b.pq,b.pe,velocity,masses,velocity_gradient,force_bar,reaction_bar,power_bar,gradient_bar,forcing_bar,buffers[0])
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device);stream.wait_event(self.ready)
            for t in tensors:t.record_stream(stream)
        build('material_coefficient_vjp').material_coefficient_vjp(tensors,self.dimensions,self.affine)
        return b.pair_transpose_device(buffers[0])

    def apply(self,fluid_velocity,masses,velocity_gradient=None):
        ev=self.batch.evaluator;d=self.material.geometry.dimension;N=len(self.batch.queries)
        if not self.affine and velocity_gradient is not None:raise ValueError('Base resistance material does not consume a velocity gradient')
        u=np.asarray(fluid_velocity,dtype=np.float64);mass=np.broadcast_to(np.asarray(masses,dtype=np.float64),(N,))
        if u.shape!=(N,d) or not np.isfinite(u).all() or not np.isfinite(mass).all() or np.any(mass<0):raise ValueError('finite particle velocities and nonnegative masses required')
        L=None
        if self.affine:
            L=np.asarray(velocity_gradient,dtype=np.float64)
            if L.shape!=(N,d,d) or not np.isfinite(L).all():raise ValueError('finite velocities/gradients and nonnegative masses required')
        tensor=lambda a:torch.tensor(a.copy(),device=ev.device,dtype=ev.dtype)
        self.apply_device(tensor(u),tensor(mass),tensor(L) if self.affine else None)
        values=self.batch.numpy();o=self.material.offsets
        return DragResult(self.force.cpu().numpy().copy(),self.reaction.cpu().numpy().copy(),float(self.power.cpu().numpy().sum()),values[:,:d*d].reshape(-1,d,d),values[:,o[1]:o[2]],self.gradient_load.cpu().numpy().copy() if self.affine else None,self.rhs.cpu().numpy().copy() if self.affine else None)

class AffineMaterialBatch(MaterialBatch):affine=True


def local_response(resistance,velocity,forcing,dt,*,precision='float64',device='cpu'):
    D=check_psd(resistance);u=np.asarray(velocity,dtype=np.float64);b=np.asarray(forcing,dtype=np.float64);d=D.shape[-1]
    if D.ndim!=3 or u.shape!=D.shape[:1]+(d,) or b.shape!=u.shape or not np.isfinite(u).all() or not np.isfinite(b).all() or not np.isfinite(dt) or dt<0:raise ValueError('consistent finite batches and nonnegative dt required')
    if precision not in ('float64','float32','float32_compensated'):raise ValueError('Invalid native local-response precision')
    dtype=torch.float64 if precision=='float64' else torch.float32
    tensor=lambda a:torch.tensor(a.copy(),device=device,dtype=dtype)
    matrix=torch.eye(d,device=device,dtype=dtype)+dt*tensor(D);mobility=torch.linalg.inv(matrix)
    out=torch.matmul(mobility,(tensor(u)+dt*tensor(b))[...,None])[...,0]
    return out.cpu().numpy().copy(),mobility.cpu().numpy().copy()
