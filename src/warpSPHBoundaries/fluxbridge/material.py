"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Polynomial resistance and work-consistent loads, independent of timestepping.

D has units 1/time; K has units length² and is deliberately a separate input
model. Polynomial K is not inverted coefficientwise. No pressure or porosity
solver is defined here.
"""
from functools import lru_cache
from dataclasses import dataclass
from copy import copy
import numpy as np
import warp as wp
from .fields import PolynomialField,FieldEvaluator
from .wp_func import functions
from .material_plan import MaterialData,DragResult,_pack,check_psd
from .device_buffers import require_array
from ._device_actions import DeviceSum, kernels as action_kernels


class ResistanceMaterial(MaterialData):
    """PSD Bernstein resistance, Lagrange skeleton velocity on straight simplices.

    Positive Bernstein control tensors imply pointwise PSD through P3. This
    guarantee does not extend to arbitrary higher-order Lagrange resistance.
    The immutable prepared field has explicit provenance and no fluid solver.
    """
    def prepare(self,queries,supports,**kwargs):
        raise ValueError('host query preparation is removed; compile then use prepare_device with typed queries/supports')

    def compile(self,**options):
        """Copy material fields and reuse static device preparation across queries.

        Build a new evaluator after changes to geometry/material or evaluation
        options. Each prepare() rebuilds query adjacency and analytic integral storage;
        no completed integrals are cached across queries.
        """
        return MaterialEvaluator(self,MaterialBatch,**options)


class MaterialEvaluator:
    """Explicit compiled material snapshot, independent of any fluid solver."""
    def __init__(self,material,batch_type,*,kernel='w2',precision='float64',device='cpu',compact=True,search=None):
        from .evaluate import validate_construction
        from .contract import KERNELS
        if not isinstance(kernel,str) or kernel not in KERNELS:raise ValueError('unsupported kernel')
        if type(compact) is not bool:raise ValueError('compact must be boolean metadata')
        validate_construction(material.geometry,precision,device,search)
        self.material=type(material)(material.geometry,material.resistance_controls,material.controls,
            resistance_degree=material.provenance['resistance_degree'],velocity_degree=material.provenance['velocity_degree'],precompute=material.precompute)
        self.material.provenance=dict(material.provenance)
        if not material.precompute:
            from ._device_material_direct import DirectEvaluator,DirectMaterialBatch
            self.evaluator=DirectEvaluator(self.material,kernel,precision,device,compact,search)
            self.batch_type=DirectMaterialBatch
            return
        self.evaluator=FieldEvaluator(self.material.field,kernel=kernel,precision=precision,device=device,compact=compact,search=search)
        self.batch_type=batch_type

    def update_device(self,resistance_controls,skeleton_controls):
        """Update this compiled snapshot and its retained contraction buffers."""
        self.material.update_device(resistance_controls,skeleton_controls)
        if not self.material.precompute:return self
        wp.copy(self.evaluator.coefficients,self.material.field.coefficients)
        wp.copy(self.evaluator.coefficient_status,self.material.field.status)
        wp.copy(self.evaluator.coefficient_geometry_generation,self.material.geometry.generation)
        from ._device_lifetime import advance
        wp.launch(advance,1,inputs=[self.evaluator.coefficient_generation],device=self.evaluator.evaluator.device)
        return self

    def prepare(self,queries,supports,**options):
        return self.batch_type(self.material,self.evaluator.prepare(queries,supports,**options))

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        return self.batch_type(self.material,self.evaluator.prepare_device(local_queries,supports,pair_capacity=pair_capacity))

    def apply_streamed(self,queries,supports,fluid_velocity,masses,velocity_gradient=None,**options):
        from .streaming import apply_material_streamed
        return apply_material_streamed(self,queries,supports,fluid_velocity,masses,velocity_gradient,**options)


@lru_cache(None)
def material_functions(precision):
    real=functions(precision).real

    @wp.kernel
    def fluid(values: wp.array2d(dtype=real),velocity: wp.array2d(dtype=real),masses: wp.array(dtype=real),
              b_offset: int,energy_offset: int,forces: wp.array2d(dtype=real),power: wp.array(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        d=forces.shape[1]
        if status[0]!=0:
            power[i]=real(wp.nan)
            for j in range(d):forces[i,j]=real(wp.nan)
            return
        energy=values[i,energy_offset]
        for j in range(d):
            force=real(0.0)
            for k in range(d):
                force=force+values[i,j*d+k]*velocity[i,k]
            energy=energy+velocity[i,j]*(force-real(2.0)*values[i,b_offset+j])
            forces[i,j]=-masses[i]*(force-values[i,b_offset+j])
        power[i]=masses[i]*energy

    @wp.kernel
    def reaction(pairs: wp.array2d(dtype=real),pq: wp.array(dtype=int),reverse: wp.array(dtype=int),offsets: wp.array(dtype=int),
                 velocity: wp.array2d(dtype=real),masses: wp.array(dtype=real),C_offset: int,c_offset: int,
                 loads: wp.array3d(dtype=real),status:wp.array(dtype=int)):
        ei,a,j=wp.tid()
        if status[0]!=0:
            loads[ei,a,j]=real(wp.nan)
            return
        d=loads.shape[2]
        total=real(0.0)
        for index in range(offsets[ei],offsets[ei+1]):
            row=reverse[index]
            qi=pq[row]
            force=-pairs[row,c_offset+a*d+j]
            for k in range(d):
                force=force+pairs[row,C_offset+a*d*d+j*d+k]*velocity[qi,k]
            total=total+masses[qi]*force
        loads[ei,a,j]=total
    return fluid,reaction


class MaterialBatch:
    def __init__(self,material,batch):
        self.material=material
        self.batch=batch
        ev=batch.evaluator
        real=ev.api.real
        d=material.geometry.dimension
        self.force=wp.empty((batch.query_count,d),dtype=real,device=ev.device)
        self.reaction=wp.empty((len(material.geometry.elements),material.test.shape[0],d),dtype=real,device=ev.device)
        self.power=wp.empty(batch.query_count,dtype=real,device=ev.device)
        self.action_status=wp.zeros(1,dtype=int,device=ev.device)
        self.action_query_generation=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.action_coefficient_generation=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.energy_reduction=DeviceSum(batch.query_count,ev.precision,ev.device)
        self.dissipation=self.energy_reduction.output
        self.input_guards=action_kernels(ev.precision)
        self.action_launched=False
        self.fluid_kernel,self.reaction_kernel=material_functions(ev.precision)

    @property
    def bytes(self):
        """Owned field/rule/adjacency and material-action arrays, not static plans.

        Compiled coefficients/BVH, comparison temporaries and allocator scratch
        are separate. The affine subclass's extra action arrays are included.
        """
        names=('force','reaction','power','gradient_load','rhs','o','ao','action_status','action_query_generation','action_coefficient_generation')
        return self.batch.bytes+self.energy_reduction.array_bytes+sum(getattr(self,name).capacity for name in names if hasattr(self,name))

    def apply_device(self,velocity,masses):
        """Allocation-free composed consumer; particle arrays are caller owned."""
        ev=self.batch.evaluator
        require_array(velocity,self.force.shape,ev.api.real,ev.device,"velocity")
        require_array(masses,(self.batch.query_count,),ev.api.real,ev.device,"masses")
        self.batch.launch()
        wp.copy(self.action_status,self.batch.status)
        if self.batch.query_count:
            wp.launch(self.input_guards.point,self.batch.query_count,inputs=[velocity,masses,self.action_status],device=ev.device)
        o=self.material.offsets
        if self.batch.query_count:
            wp.launch(self.fluid_kernel,self.batch.query_count,inputs=[self.batch.values,velocity,masses,int(o[1]),int(o[4]),self.force,self.power,self.action_status],device=ev.device)
        if all(self.reaction.shape):
            wp.launch(self.reaction_kernel,self.reaction.shape,inputs=[self.batch.pairs,self.batch.pq,self.batch.reverse,self.batch.reverse_offsets,
                velocity,masses,int(o[2]),int(o[3]),self.reaction,self.action_status],device=ev.device)
        self.energy_reduction.run(self.power,self.action_status)
        self.record_action()
        self.action_launched=True
        return self.force,self.reaction,self.power

    def update_device(self,local_queries,supports):
        """Update the field batch's qualified fixed candidate set in place."""
        self.batch.update_device(local_queries,supports)
        return self

    def record_action(self):
        wp.copy(self.action_query_generation,self.batch.query_generation)
        wp.copy(self.action_coefficient_generation,self.batch.owner.coefficient_generation)

    def refresh_action_status(self,out):
        """Gate retained physical results against device updates, also in graphs."""
        from ._device_lifetime import result_status
        wp.launch(result_status,1,inputs=[self.action_status,self.batch.query_generation,self.action_query_generation,
            self.batch.owner.coefficient_generation,self.action_coefficient_generation,out],device=self.batch.evaluator.device)
        self.batch.refresh_geometry_status(out)

    def prepare_body_loads(self,element_body,body_count,*,torque=True):
        """Prepare reusable deterministic body reactions from this batch.

        Ownership is a device int32 element-to-body-row array. Output ordering
        follows the caller's body ordering, with torque about supplied centres.
        P0 test functions support force only (torque=False).
        """
        from ._device_body_loads import BodyLoads
        return BodyLoads(self,element_body,body_count,torque)

    def check(self):
        """Explicit status readback; never called by a resident action."""
        self.batch.check()
        self.refresh_action_status(self.action_status)
        if self.action_launched:
            code=int(self.action_status.numpy()[0])
            if code==7:raise ValueError('stale material action: reapply after query or coefficient updates')
            if code:raise ValueError('invalid physical material inputs: finite velocity/gradient and nonnegative finite masses required')
        return self

    def apply(self,fluid_velocity,masses):
        d=self.material.geometry.dimension
        qcount=len(self.batch.queries)
        u=np.asarray(fluid_velocity,dtype=np.float64)
        mass=np.broadcast_to(np.asarray(masses,dtype=np.float64),(qcount,))
        if u.shape!=(qcount,d) or not np.isfinite(u).all() or not np.isfinite(mass).all() or np.any(mass<0):
            raise ValueError("finite particle velocities and nonnegative masses required")
        ev=self.batch.evaluator
        velocity=wp.array(u,dtype=ev.api.real,device=ev.device)
        weights=wp.array(mass,dtype=ev.api.real,device=ev.device)
        self.apply_device(velocity,weights)
        values=self.batch.numpy()
        o=self.material.offsets
        A=values[:,o[0]:o[1]].reshape(-1,d,d)
        b=values[:,o[1]:o[2]]
        return DragResult(self.force.numpy(),self.reaction.numpy(),float(self.dissipation.numpy()[0]),A,b)


@lru_cache(None)
def response_function(precision):
    api=functions(precision)
    real,vec=api.real,api.vec
    mat=wp.types.matrix(shape=(3,3),dtype=real)

    @wp.func
    def mobility(D: mat,dt: real):
        return wp.inverse(wp.identity(3,dtype=real)+dt*D)

    @wp.kernel
    def response(D: wp.array(dtype=mat),u: wp.array(dtype=vec),b: wp.array(dtype=vec),dt: real,
                 out: wp.array(dtype=vec),matrices: wp.array(dtype=mat)):
        i=wp.tid()
        B=mobility(D[i],dt)
        out[i]=B*(u[i]+dt*b[i])
        matrices[i]=B
    return mobility,response,mat


def local_response(resistance,velocity,forcing,dt,*,precision="float64",device="cpu",out=None,status=None):
    """Apply (I+dt D)^-1(u+dt forcing), returning velocity and mobility.

    forcing can include ∫D us W and a supplied acceleration. This is a local
    algebra action, not a split porous-flow solver or pressure projection.
    """
    if isinstance(resistance,wp.array):
        from ._device_response import local_response_into
        return local_response_into(resistance,velocity,forcing,dt,out,status,precision,device)
    if out is not None or status is not None:
        raise ValueError('device out/status require typed device resistance')
    D=check_psd(resistance)
    u=np.asarray(velocity,dtype=np.float64)
    b=np.asarray(forcing,dtype=np.float64)
    d=D.shape[-1]
    if D.ndim!=3 or u.shape!=D.shape[:1]+(d,) or b.shape!=u.shape or not np.isfinite(u).all() or not np.isfinite(b).all() or not np.isfinite(dt) or dt<0:
        raise ValueError("consistent finite batches and nonnegative dt required")
    api=functions(precision)
    _,kernel,mat=response_function(precision)
    padded=np.zeros((len(D),3,3)); padded[:,:d,:d]=D
    pad=lambda v: np.pad(v,((0,0),(0,3-d)))
    arrays=[wp.array(padded,dtype=mat,device=device),wp.array(pad(u),dtype=api.vec,device=device),wp.array(pad(b),dtype=api.vec,device=device)]
    out=wp.empty(len(D),dtype=api.vec,device=device); matrices=wp.empty(len(D),dtype=mat,device=device)
    if len(D):
        wp.launch(kernel,len(D),inputs=arrays+[api.real(dt),out,matrices],device=device)
    return out.numpy()[:,:d],matrices.numpy()[:,:d,:d]
