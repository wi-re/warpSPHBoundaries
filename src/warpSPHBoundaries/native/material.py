"""Native supplied-velocity material forward actions; no fluid solver or AD."""
from copy import copy
import numpy as np
import torch
from ..fluxbridge.material_plan import MaterialData,AffineMaterialData,DragResult,check_psd
from ..fluxbridge.field_plan import PolynomialField
from .fields import FieldEvaluator
from ._build import build

_OPTIONS=('kernel','precision','device','compact','method','nodes','preparation','search')

class ResistanceMaterial(MaterialData):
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
    def bytes(self):return self.batch.bytes+sum(t.numel()*t.element_size() for t in (self.force,self.reaction,self.power,self.gradient_load,self.rhs,self.reverse,self.reverse_offsets,self.empty))

    def apply_device(self,velocity,masses,velocity_gradient=None):
        ev=self.batch.evaluator;b=self.batch
        if not self.affine and velocity_gradient is not None:raise ValueError('Base resistance material does not consume a velocity gradient')
        if velocity.shape!=self.force.shape or masses.shape!=(len(b.queries),) or (self.affine and (velocity_gradient is None or velocity_gradient.shape!=self.gradient_load.shape)):raise ValueError('particle array shape mismatch')
        inputs=(velocity,masses)+( (velocity_gradient,) if self.affine else ())
        if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in inputs):raise NotImplementedError('Native material backwards are not implemented')
        b.launch()
        tensors=(b.values,b.pairs,b.pq,self.reverse,self.reverse_offsets,b.offsets,b.evaluation_queries,velocity,masses,velocity_gradient if self.affine else self.empty,self.force,self.reaction,self.power,self.gradient_load,self.rhs)
        if ev.device.type=='cuda':
            stream=torch.cuda.current_stream(ev.device);stream.wait_event(self.ready)
            for t in tensors:t.record_stream(stream)
        self.op(tensors,self.dimensions)
        return (self.force,self.gradient_load,self.reaction,self.power) if self.affine else (self.force,self.reaction,self.power)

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
