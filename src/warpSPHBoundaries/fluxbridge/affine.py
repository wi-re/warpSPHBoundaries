"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Supplied-affine fluid/material work, with a gradient-load transpose contract.

No velocity reconstruction or solver is installed here. The caller supplies L
in u(s)=u_i+L_i(s-x_i), then pulls the returned gradient load back through the
same reconstruction's transpose. P1–P3 skeleton tests reproduce position.
"""
from functools import lru_cache
import numpy as np
import warp as wp
from .fields import PolynomialField,FieldEvaluator
from .material import ResistanceMaterial,MaterialBatch,MaterialEvaluator,DragResult,_pack
from .wp_func import functions
from .material_plan import AffineMaterialData
from .device_buffers import require_array

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


class AffineResistanceMaterial(AffineMaterialData,ResistanceMaterial):
    def prepare(self,queries,supports,**kwargs):
        options={k:kwargs.pop(k) for k in list(kwargs) if k in ('kernel','precision','device','compact','search')}
        evaluator=FieldEvaluator(self.field,**options)
        return AffineMaterialBatch(self,evaluator.prepare(queries,supports,**kwargs))

    def compile(self,**options):
        return MaterialEvaluator(self,AffineMaterialBatch,**options)


@lru_cache(None)
def affine_functions(precision):
    api=functions(precision)
    real,vec=api.real,api.vec

    @wp.func
    def first(pairs:wp.array2d(dtype=real),row:int,i:int,k:int,j:int,d:int,delta:vec,ao:wp.array(dtype=int)):
        return pairs[row,ao[1]+(i*d+k)*d+j]-delta[j]*pairs[row,i*d+k]

    @wp.func
    def second(pairs:wp.array2d(dtype=real),row:int,i:int,k:int,j:int,l:int,d:int,delta:vec,ao:wp.array(dtype=int)):
        value=pairs[row,ao[2]+((i*d+k)*d+j)*d+l]
        value=value-delta[j]*pairs[row,ao[1]+(i*d+k)*d+l]
        value=value-delta[l]*pairs[row,ao[1]+(i*d+k)*d+j]
        return value+delta[j]*delta[l]*pairs[row,i*d+k]

    @wp.kernel
    def fluid(pairs:wp.array2d(dtype=real),offsets:wp.array(dtype=int),pe:wp.array(dtype=int),queries:wp.array(dtype=vec),
              shifts:wp.array(dtype=vec),origins:wp.array(dtype=vec),u:wp.array2d(dtype=real),L:wp.array3d(dtype=real),
              masses:wp.array(dtype=real),o:wp.array(dtype=int),ao:wp.array(dtype=int),forces:wp.array2d(dtype=real),
              gradient_load:wp.array3d(dtype=real),power:wp.array(dtype=real),rhs:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid()
        d=forces.shape[1]
        if status[0]!=0:
            power[qi]=real(wp.nan)
            for i in range(d):
                forces[qi,i]=real(wp.nan);rhs[qi,i]=real(wp.nan)
                for j in range(d):gradient_load[qi,i,j]=real(wp.nan)
            return
        power[qi]=real(0.)
        for i in range(d):
            forces[qi,i]=real(0.)
            rhs[qi,i]=real(0.)
            for j in range(d):
                gradient_load[qi,i,j]=real(0.)
        for row in range(offsets[qi],offsets[qi+1]):
            delta=queries[row]
            energy=pairs[row,o[4]]
            for i in range(d):
                b=pairs[row,o[1]+i]
                force=-b
                correction=real(0.)
                for k in range(d):
                    force=force+pairs[row,i*d+k]*u[qi,k]
                    for j in range(d):
                        correction=correction+first(pairs,row,i,k,j,d,delta,ao)*L[qi,k,j]
                force=force+correction
                forces[qi,i]=forces[qi,i]-masses[qi]*force
                rhs[qi,i]=rhs[qi,i]+b-correction
                energy=energy+u[qi,i]*(force-b)
                for j in range(d):
                    c=pairs[row,ao[3]+i*d+j]-delta[j]*b
                    moment=-c
                    for k in range(d):
                        moment=moment+first(pairs,row,i,k,j,d,delta,ao)*u[qi,k]
                        for l in range(d):
                            moment=moment+second(pairs,row,i,k,j,l,d,delta,ao)*L[qi,k,l]
                    gradient_load[qi,i,j]=gradient_load[qi,i,j]-masses[qi]*moment
                    energy=energy+L[qi,i,j]*(moment-c)
            power[qi]=power[qi]+masses[qi]*energy

    @wp.kernel
    def reaction(pairs:wp.array2d(dtype=real),pq:wp.array(dtype=int),reverse:wp.array(dtype=int),offsets:wp.array(dtype=int),
                 queries:wp.array(dtype=vec),shifts:wp.array(dtype=vec),origins:wp.array(dtype=vec),u:wp.array2d(dtype=real),
                 L:wp.array3d(dtype=real),masses:wp.array(dtype=real),o:wp.array(dtype=int),ao:wp.array(dtype=int),
                 loads:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        ei,a,i=wp.tid()
        if status[0]!=0:
            loads[ei,a,i]=real(wp.nan)
            return
        d=loads.shape[2]
        total=real(0.)
        for index in range(offsets[ei],offsets[ei+1]):
            row=reverse[index]
            qi=pq[row]
            delta=queries[row]
            value=-pairs[row,o[3]+a*d+i]
            for k in range(d):
                C=pairs[row,o[2]+(a*d+i)*d+k]
                value=value+C*u[qi,k]
                for j in range(d):
                    moment=pairs[row,ao[4]+((a*d+i)*d+k)*d+j]-delta[j]*C
                    value=value+moment*L[qi,k,j]
            total=total+masses[qi]*value
        loads[ei,a,i]=total
    return fluid,reaction


class AffineMaterialBatch(MaterialBatch):
    def __init__(self,material,batch):
        super().__init__(material,batch)
        ev=batch.evaluator
        d=material.geometry.dimension
        self.gradient_load=wp.empty((batch.query_count,d,d),dtype=ev.api.real,device=ev.device)
        self.rhs=wp.empty(self.force.shape,dtype=ev.api.real,device=ev.device)
        self.relative=batch.field_relative
        self.o=wp.array([int(i) for i in material.offsets],dtype=int,device=ev.device)
        self.ao=wp.array([int(i) for i in material.affine_offsets],dtype=int,device=ev.device)
        self.fluid_kernel,self.reaction_kernel=affine_functions(ev.precision)

    def apply_device(self,velocity,masses,velocity_gradient):
        b=self.batch; ev=b.evaluator
        require_array(velocity,self.force.shape,ev.api.real,ev.device,"velocity")
        require_array(masses,(b.query_count,),ev.api.real,ev.device,"masses")
        require_array(velocity_gradient,self.gradient_load.shape,ev.api.real,ev.device,"velocity gradient")
        b.launch()
        wp.copy(self.action_status,b.status)
        if b.query_count:
            wp.launch(self.input_guards.affine,b.query_count,inputs=[velocity,masses,velocity_gradient,self.action_status],device=ev.device)
        if b.query_count:
            wp.launch(self.fluid_kernel,b.query_count,inputs=[b.pairs,b.offsets,b.pe,self.relative,b.shifts,b.owner.origins,velocity,velocity_gradient,
                masses,self.o,self.ao,self.force,self.gradient_load,self.power,self.rhs,self.action_status],device=ev.device)
        if all(self.reaction.shape):
            wp.launch(self.reaction_kernel,self.reaction.shape,inputs=[b.pairs,b.pq,b.reverse,b.reverse_offsets,self.relative,b.shifts,b.owner.origins,
                velocity,velocity_gradient,masses,self.o,self.ao,self.reaction,self.action_status],device=ev.device)
        self.energy_reduction.run(self.power,self.action_status)
        self.action_launched=True
        return self.force,self.gradient_load,self.reaction,self.power

    def apply(self,fluid_velocity,masses,velocity_gradient):
        ev=self.batch.evaluator; d=self.material.geometry.dimension; count=len(self.batch.queries)
        u=np.asarray(fluid_velocity,dtype=np.float64)
        L=np.asarray(velocity_gradient,dtype=np.float64)
        mass=np.broadcast_to(np.asarray(masses,dtype=np.float64),(count,))
        if u.shape!=(count,d) or L.shape!=(count,d,d) or not np.isfinite(u).all() or not np.isfinite(L).all() or not np.isfinite(mass).all() or np.any(mass<0):
            raise ValueError('finite velocities/gradients and nonnegative masses required')
        self.apply_device(wp.array(u,dtype=ev.api.real,device=ev.device),wp.array(mass,dtype=ev.api.real,device=ev.device),
                          wp.array(L,dtype=ev.api.real,device=ev.device))
        values=self.batch.numpy(); o=self.material.offsets
        return DragResult(self.force.numpy(),self.reaction.numpy(),float(self.dissipation.numpy()[0]),values[:,:d*d].reshape(-1,d,d),
                          values[:,o[1]:o[2]],self.gradient_load.numpy(),self.rhs.numpy())


from .material_plan import pullback_gradient
