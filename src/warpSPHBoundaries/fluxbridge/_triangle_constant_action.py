"""Complete constant resistance actions from live controls and local integrals."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._scratch import ScratchBatch
from .material import MaterialBatch
from .device_buffers import require_array
from ._device_actions import validate_aliases
from ._triangle_constant_loads import schedule,schedules,kernels


class ConstantIntegrationBatch(ScratchBatch):
    def __init__(self,owner,neighbors):
        super().__init__(owner.evaluator,neighbors,value_columns=0)
        self.owner=owner
        self.reverse=neighbors.reverse;self.reverse_offsets=neighbors.reverse_offsets
        self.moments_storage=wp.empty((0,0),dtype=owner.evaluator.api.real,device=owner.evaluator.device)
        self.moments=self.moments_storage;self.moment_values=self.moments_storage
    def launch(self):raise RuntimeError('material inputs required; use apply_device')


class ConstantMaterialBatch(MaterialBatch):
    def __init__(self,material,batch):
        super().__init__(material,batch)
        self.affine=False;b=batch;ev=b.evaluator
        self._context=SimpleNamespace(geometry=material.geometry,neighbors=b.neighbors,evaluator=ev,n=b.query_count,e=material.geometry.element_count)
        self._context._common=lambda:[material.geometry.elements,b.q,b.h,b.offsets,b.pe,b.shifts]
        self._reaction=self.reaction.reshape((material.geometry.element_count,2))
        self._block=128 if ev.precision=='float32' else 64
    def apply_device(self,velocity,masses,velocity_gradient=None):
        if velocity_gradient is not None:raise ValueError('point material does not consume a velocity gradient')
        b=self.batch;ev=b.evaluator;m=self.material
        require_array(velocity,self.force.shape,ev.api.real,ev.device,'velocity')
        require_array(masses,(b.query_count,),ev.api.real,ev.device,'masses')
        validate_aliases(self,(velocity,masses))
        b.refresh_status();wp.copy(self.action_status,b.status)
        from ._triangle_local import validate_batch
        validate_batch(b,self.action_status)
        if b.query_count:wp.launch(self.input_guards.point,b.query_count,inputs=[velocity,masses,self.action_status],device=ev.device)
        self.force.zero_();self.power.zero_();self.reaction.zero_()
        context=self._context;api,_,_,_=schedule(context)
        if context.e:wp.launch(api.material_guard,context.e,inputs=[m.resistance_controls,self.action_status],device=ev.device)
        args=context._common()+[b.neighbors.reverse,b.neighbors.reverse_offsets,b.neighbors.query,
            m.resistance_controls,m.controls,velocity,masses,self.force,self.power,self._reaction,self.action_status]
        if b.query_count:
            wp.launch(api.material_point,b.query_count*(8 if ev.device.is_cuda else 1),inputs=args,device=ev.device,block_dim=self._block)
            if ev.device.is_cuda:
                short=kernels(ev.precision,ev.support_power,1,False,bool(b.neighbors.build_reverse),False,'material',True)
                wp.launch(short.material_point,b.query_count,inputs=args,device=ev.device,block_dim=self._block)
        for load,count,workers,common in schedules(context):
            if count:wp.launch(load.material_element,count,inputs=common+[m.resistance_controls,m.controls,velocity,masses,workers,self._reaction,self.action_status],device=ev.device,block_dim=self._block)
        self.energy_reduction.run(self.power,self.action_status)
        self.output_contract.run(self.action_status);self.record_action();self.action_launched=True
        return self.force,self.reaction,self.power


@lru_cache(None)
def integral_kernel(precision,kernel):
    from ._triangle_local import kernels as local
    k=local(precision,{'cubic':3,'w2':4,'w4':6,'w6':8}[kernel]);real,vec=k.real,k.vec3
    six=wp.types.vector(length=6,dtype=real)
    integral=k.api.integral;coefficients=k.coefficients;normalization=k.normalization
    @wp.kernel(module='unique',enable_backward=False)
    def apply(vertices:wp.array3d(dtype=real),q:wp.array(dtype=vec),h:wp.array(dtype=real),
              offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),
              D:wp.array4d(dtype=real),us:wp.array3d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi=wp.tid()
        total=six(real(0.));error=six(real(0.))
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                e=elements[p];a,b,c,x=k.pair(vertices,q,shifts,qi,e,p)
                w=integral(a,b,c,x,h[qi],coefficients,normalization)
                for j in range(6):
                    value=real(0.)
                    if j<4:value=D[e,0,j//2,j%2]*w
                    else:
                        row=j-4;value=(D[e,0,row,0]*us[e,0,0]+D[e,0,row,1]*us[e,0,1])*w
                    updated=total[j]+value
                    if wp.abs(total[j])>=wp.abs(value):error[j]+=(total[j]-updated)+value
                    else:error[j]+=(value-updated)+total[j]
                    total[j]=updated
        for j in range(6):out[qi,j]=total[j]+error[j]
    return apply


class ConstantIntegrals:
    def __init__(self,material,controller,queries,supports,pair_capacity,neighbors=None):
        from ._device_results import DeviceResults
        ev=controller.evaluator;self.material=material;self.owner=controller
        if neighbors is None:
            _,_,neighbors=ev._device_inputs(queries,supports,pair_capacity,build_reverse=False)
            self.batch=ScratchBatch(ev,neighbors,value_columns=6).update_device(queries,supports)
        else:self.batch=ScratchBatch(ev,neighbors,value_columns=6)
        self.batch.owner=controller
        self.values=self.batch.values;self.status=self.batch.status
        n=self.batch.query_count;item=wp.types.type_size_in_bytes(ev.api.real)
        self.resistance=wp.array(ptr=self.values.ptr,shape=(n,2,2),strides=(6*item,2*item,item),dtype=ev.api.real,device=ev.device)
        self.forcing=wp.array(ptr=self.values.ptr+4*item if n else self.values.ptr,shape=(n,2),strides=(6*item,item),dtype=ev.api.real,device=ev.device)
        self.saved_query=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.saved_coefficients=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.output_contract=DeviceResults((self.values,),ev.precision,ev.device);self.launched=False
    def launch(self):
        b=self.batch;ev=b.evaluator;m=self.material;b.refresh_status()
        from ._triangle_local import validate_batch
        validate_batch(b,self.status)
        if b.query_count:wp.launch(integral_kernel(ev.precision,ev.kernel),b.query_count,inputs=[m.geometry.elements,b.q,b.h,b.offsets,b.pe,b.shifts,m.resistance_controls,m.controls,self.values,self.status],device=ev.device)
        self.output_contract.run(self.status)
        wp.copy(self.saved_query,b.query_generation);wp.copy(self.saved_coefficients,self.owner.coefficient_generation)
        self.launched=True;return self.resistance,self.forcing
    def update_device(self,queries,supports):self.batch.update_device(queries,supports);return self
    def check(self):
        from ._device_lifetime import result_status
        self.batch.check()
        if self.launched:
            wp.launch(result_status,1,inputs=[self.status,self.batch.query_generation,self.saved_query,self.owner.coefficient_generation,self.saved_coefficients,self.status],device=self.batch.evaluator.device)
            if int(self.status.numpy()[0]):raise ValueError('stale or invalid material integrals')
        return self
    @property
    def bytes(self):return self.batch.bytes+self.saved_query.capacity+self.saved_coefficients.capacity
