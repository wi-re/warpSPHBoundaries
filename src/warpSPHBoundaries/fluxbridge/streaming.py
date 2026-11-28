"""Bounded resident execution using windows of the existing particle hash.

Only shape/index metadata is handled by Python. Queries and outputs retain their
selected type/device; preparation allocates, warmed actions reuse all buffers.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from types import SimpleNamespace
import warp as wp
from ._device_actions import validate_aliases
from .device_buffers import require_array,array_span
from ._device_lifetime import advance,result_status,environment_status
from .evaluate import Batch,_join_status


@dataclass(frozen=True)
class EvaluationChunk:
    start:int
    stop:int
    values:wp.array
    metrics:dict


@lru_cache(None)
def kernels(precision,compensated=False):
    real=getattr(wp,precision)

    @wp.kernel(module='unique',enable_backward=False)
    def add(source:wp.array(dtype=real),total:wp.array(dtype=real),residual:wp.array(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            x=source[i];a=total[i];s=a+x
            if wp.static(compensated):
                if wp.abs(a)>=wp.abs(x):residual[i]=residual[i]+((a-s)+x)
                else:residual[i]=residual[i]+((x-s)+a)
                if not wp.isfinite(residual[i]):wp.atomic_max(status,0,6)
            total[i]=s
            if not wp.isfinite(s):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def finish(total:wp.array(dtype=real),residual:wp.array(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            total[i]=total[i]+residual[i]
            if not wp.isfinite(total[i]):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:out[wp.tid()]=real(wp.nan)
    return SimpleNamespace(add=add,finish=finish,gate=gate)


def _slice(array,first,count):
    # Contiguous metadata-only view. The owning array is retained by the batch.
    if first==0 and count==array.shape[0]:return array
    return wp.array(ptr=array.ptr+first*array.strides[0],shape=(count,)+array.shape[1:],dtype=array.dtype,device=array.device,copy=False)


def _flat(array,real):
    # Reshape before exposing matrix/vector scalars, respecting Warp's four axes.
    return array.flatten().view(real).flatten()


class ResidentStream:
    """Internal prepared batch returned by the canonical evaluators.

    Full query outputs are final results. Pair storage, analytic workspace and
    adjacency are bounded by query_capacity/pair_capacity, independent of N.
    A second, smaller batch handles a non-full final window. Only window outputs that feed a live
    consumer are retained; ordinary fixed-order sums need no correction pack.
    """
    def __init__(self,provider,queries,supports,*,query_capacity,pair_capacity,transpose=False):
        from .fields import FieldBatch,FieldEvaluator
        from .material import MaterialEvaluator
        from ._device_material_direct import DirectEvaluator,DirectIntegrationBatch
        if type(query_capacity) is not int or not 1<=query_capacity<=2**31-1:
            raise ValueError('query_capacity must be positive int32 metadata')
        if type(transpose) is not bool:raise ValueError('transpose must be boolean metadata')
        from ._resident_search import _size
        pair_capacity=_size(pair_capacity,'pair_capacity')
        self.provider=provider;self.is_material=isinstance(provider,MaterialEvaluator)
        owner=provider.evaluator if self.is_material else provider
        polygon_field=isinstance(owner,FieldEvaluator) and owner.polygon
        disc_field=isinstance(owner,FieldEvaluator) and owner.disc_field
        self.disc_material=self.is_material and getattr(provider.material.geometry,'is_discs',False)
        self.polygon_material=self.is_material and getattr(provider.material.geometry,'boundary_edges',False)
        self.owner=owner if self.polygon_material or self.disc_material or hasattr(owner,'coefficients') or isinstance(owner,DirectEvaluator) else None
        ev=owner.evaluator if self.owner is not None and not self.polygon_material else owner
        self.evaluator=ev;self.precision=ev.precision;self.device=ev.device;self.real=ev.api.real
        if not isinstance(queries,wp.array) or queries.ndim!=1:raise ValueError('typed vector queries required')
        n=queries.shape[0];require_array(queries,(n,),ev.api.vec,ev.device,'queries');require_array(supports,(n,),self.real,ev.device,'supports')
        if n!=ev.device_search.particle_count:raise ValueError('queries must match the borrowed particle grid')
        if transpose and (self.is_material or not isinstance(owner,FieldEvaluator)):raise ValueError('transpose preparation requires a polynomial field evaluator')
        self.source_queries=queries;self.source_supports=supports;self.query_count=n
        self.query_capacity=min(query_capacity,max(1,n));self.pair_capacity=pair_capacity;self.want_transpose=transpose
        self.api=kernels(self.precision);self.windows=[];self.batches=[]
        self.status=wp.zeros(1,dtype=int,device=self.device);self.query_generation=wp.zeros(1,dtype=wp.int64,device=self.device)
        if self.polygon_material:self.action_revision=self.query_generation
        self.saved_query=wp.empty_like(self.query_generation);self.saved_coefficients=wp.empty_like(self.query_generation)
        self.saved_geometry=wp.empty_like(self.query_generation);self.saved_search=wp.empty_like(self.query_generation)
        self.no_coefficients=wp.zeros(1,dtype=wp.int64,device=self.device)
        by_size={}
        ranges=range(0,n,self.query_capacity) if n else (0,)
        for first in ranges:
            size=min(self.query_capacity,n-first)
            if size not in by_size:
                adjacency=ev.device_search.workspace(size,pair_capacity,scales=ev.scales,status_source=ev.geometry_status,
                    build_reverse=not ev.boundary_edges and not getattr(ev,'disc_exterior',False)
                                  and (self.is_material or (not disc_field and not getattr(owner,'differential',False)) or transpose)
                                  and (self.owner is not None or (not getattr(ev,'direct',False)
                                       and not getattr(ev.api,'raw_stages',()))),query_window=True)
                if polygon_field:
                    from ._polygon_field import PolygonFieldBatch
                    inner=PolygonFieldBatch(owner,adjacency,transpose=transpose)
                elif disc_field:
                    from ._disc_field import DiscFieldBatch
                    inner=DiscFieldBatch(owner,adjacency,transpose=transpose)
                elif self.polygon_material or self.disc_material:inner=owner.make_batch(neighbors=adjacency)
                elif isinstance(owner,FieldEvaluator):inner=FieldBatch(owner,adjacency,transpose=transpose)
                elif isinstance(owner,DirectEvaluator):
                    if owner.local_constant:
                        from ._triangle_constant_action import ConstantIntegrationBatch
                        inner=ConstantIntegrationBatch(owner,adjacency)
                    else:inner=DirectIntegrationBatch(owner,adjacency)
                else:inner=Batch(ev,adjacency)
                batch=provider.batch_type(provider.material,inner) if self.is_material else inner
                by_size[size]=batch;self.batches.append(batch)
            batch=by_size[size];inner=batch.batch if self.is_material else batch
            self.windows.append((first,size,batch,inner,_slice(queries,first,size),_slice(supports,first,size)))
        self.neighbors=self.windows[0][3].neighbors
        self.launched=False;self.action_launched=False
        if self.is_material:
            self.material=provider.material;self.batch=self;self.action_status=self.status
            first=self.batches[0]
            for name in ('force','power','gradient_load','rhs'):
                if hasattr(first,name):setattr(self,name,wp.empty((n,)+getattr(first,name).shape[1:],dtype=self.real,device=self.device))
            self.reaction=wp.empty_like(first.reaction);self.reaction_residual=wp.empty(0,dtype=self.real,device=self.device)
            self.dissipation=wp.empty(1,dtype=self.real,device=self.device);self.energy_residual=wp.empty(0,dtype=self.real,device=self.device)
            self.outputs={name:getattr(self,name) for name in ('force','power','gradient_load','rhs') if hasattr(self,name)}
            self._totals=[(self.reaction.flatten(),self.reaction_residual.flatten()),(self.dissipation,self.energy_residual)]
        else:
            first=self.batches[0]
            if getattr(owner,'differential',False):
                self.results={k:wp.empty((n,)+v.shape[1:],dtype=v.dtype,device=self.device) for k,v in first.results.items()}
                self.outputs=self.results
            else:
                self.values=wp.empty((n,first.values.shape[1]),dtype=self.real,device=self.device);self.outputs={'values':self.values}
            self._totals=[]
        self._gated=[_flat(a,self.real) for a in self.outputs.values()]
        if self.is_material:self._gated += [self.reaction.flatten(),self.dissipation]
        self._add_views={id(b):(b.reaction.flatten(),b.dissipation) for b in self.batches} if self.is_material else {}
        if transpose:
            self.coefficient_residual=wp.empty(0,dtype=self.real,device=self.device)
            self.window_coefficient_load=wp.empty_like(owner.coefficients)
        self._bindings=tuple((a.ptr,a.shape,a.strides,a.dtype,a.device) for a in (queries,supports))

    @property
    def bytes(self):
        arrays=[a for name,a in vars(self).items() if isinstance(a,wp.array) and name not in ('source_queries','source_supports')]
        # Array attributes alias status/query generations, and material .batch=self.
        unique={a.ptr:a.capacity for a in arrays if a.capacity}
        return sum(unique.values())+sum(b.bytes for b in self.batches)+sum(v.capacity for v in self.outputs.values() if v.ptr not in unique)

    @property
    def workspace_bytes(self):
        return sum(b.bytes for b in self.batches)+(self.reaction_residual.capacity+self.energy_residual.capacity if self.is_material else 0)+(self.coefficient_residual.capacity+self.window_coefficient_load.capacity if self.want_transpose else 0)

    def _validate_bindings(self):
        current=tuple((a.ptr,a.shape,a.strides,a.dtype,a.device) for a in (self.source_queries,self.source_supports))
        if current!=self._bindings:raise ValueError('stream query/support bindings changed; recreate the batch and captured graphs')
        self.evaluator.device_search.validate_bindings()

    def _begin(self):
        self._validate_bindings();self.status.zero_()
        wp.launch(advance,1,inputs=[self.query_generation],device=self.device)
        for total,residual in self._totals:total.zero_();residual.zero_()

    def _record(self):
        wp.copy(self.saved_query,self.query_generation)
        wp.copy(self.saved_coefficients,self.owner.coefficient_generation if self.owner is not None else self.no_coefficients)
        wp.copy(self.saved_geometry,self.evaluator.geometry.generation);wp.copy(self.saved_search,self.evaluator.device_search.generation)
        self.launched=True

    def _end(self):
        for total,residual in self._totals:
            if residual.size:wp.launch(self.api.finish,total.size,inputs=[total,residual,self.status],device=self.device)
        for out in self._gated:
            if out.size:wp.launch(self.api.gate,out.size,inputs=[out,self.status],device=self.device)
        self._record()

    def launch(self):
        if self.is_material:raise ValueError('material streaming requires apply_device')
        self._begin()
        for first,size,b,inner,q,h in self.windows:
            inner.update_device(q,h,query_first=first);b.launch()
            wp.launch(_join_status,1,inputs=[inner.status,self.status],device=self.device)
            src=b.results if hasattr(self,'results') else {'values':b.values}
            for name,out in self.outputs.items():
                value=src[name]
                if value.size:wp.copy(out,value,dest_offset=first*prod(value.shape[1:]),count=value.size)
        self._end()
        return self.results if hasattr(self,'results') else self.values

    def apply_device(self,velocity,masses,velocity_gradient=None):
        return self._apply_material_device(velocity,masses,velocity_gradient)

    def _apply_material_device(self,velocity,masses,velocity_gradient=None,*,point_loads=None,centers=None):
        if not self.is_material:raise ValueError('apply_device requires a material evaluator')
        n=self.query_count;require_array(velocity,self.force.shape,self.real,self.device,'velocity');require_array(masses,(n,),self.real,self.device,'masses')
        affine=hasattr(self,'gradient_load')
        if affine:require_array(velocity_gradient,self.gradient_load.shape,self.real,self.device,'velocity gradient')
        elif velocity_gradient is not None:raise ValueError('point material does not consume a velocity gradient')
        validate_aliases(self,(velocity,masses,velocity_gradient) if affine else (velocity,masses))
        self._begin()
        for first,size,b,inner,q,h in self.windows:
            inner.update_device(q,h,query_first=first)
            args=(_slice(velocity,first,size),_slice(masses,first,size))
            if point_loads is not None and self.polygon_material:
                point_loads._point_window(b,centers,*args)
            else:
                if affine:b.apply_device(*args,_slice(velocity_gradient,first,size))
                else:b.apply_device(*args)
                if point_loads is not None:
                    point_loads._integrate_point(b,centers,*args)
            wp.launch(_join_status,1,inputs=[b.action_status,self.status],device=self.device)
            for name,out in self.outputs.items():
                value=getattr(b,name)
                if value.size:wp.copy(out,value,dest_offset=first*prod(value.shape[1:]),count=value.size)
            for source,(total,residual) in zip(self._add_views[id(b)],self._totals):
                if total.size:wp.launch(self.api.add,total.size,inputs=[source,total,residual,self.status],device=self.device)
        self._end();self.action_launched=True
        return (self.force,self.gradient_load,self.reaction,self.power) if affine else (self.force,self.reaction,self.power)

    def retained_arrays(self):
        owners=[self,self.provider,self.owner,getattr(self.owner,'field',None),getattr(self,'material',None),self.evaluator,self.evaluator.geometry,self.evaluator.device_search,self.evaluator.plan]
        owners.extend(plan for _,plan in getattr(self.owner,'_polygon_transpose_stages',()))
        for b in self.batches:
            inner=b.batch if self.is_material else b
            owners.extend((b,inner,inner.neighbors))
            if self.is_material:owners.append(b.energy_reduction)
        arrays=[]
        for owner in owners:
            if owner is not None:
                names=owner._cls.vars if hasattr(owner,'_cls') else vars(owner)
                arrays.extend(getattr(owner,name) for name in names if isinstance(getattr(owner,name),wp.array))
                arrays.extend(getattr(owner,'levels',()))
        return arrays+list(self.outputs.values())

    def transpose_device(self,loads,volumes,out):
        """Recompute bounded window weights and assemble physical coefficient loads.

        This is a complete current-input action. It also refreshes forward outputs;
        no complete-query weights or query snapshots are retained between actions.
        """
        if not self.want_transpose:raise ValueError('prepare the field stream with transpose=True')
        require_array(volumes,(self.query_count,),self.real,self.device,'volumes')
        require_array(out,self.owner.coefficients.shape,self.real,self.device,'coefficient loads')
        differential=getattr(self.owner,'differential',False)
        if differential:
            if not isinstance(loads,dict) or any(k not in self.results for k in loads):raise ValueError('loads must name available differential results')
            for k,v in loads.items():require_array(v,self.results[k].shape,self.results[k].dtype,self.device,k+' loads')
            inputs=list(loads.values())
            from .device_buffers import reject_output_overlap
            for value in self.outputs.values():reject_output_overlap(value,(),(volumes,*inputs,out))
        else:
            require_array(loads,self.values.shape,self.real,self.device,'loads');inputs=[loads]
        target=array_span(out)
        if out.size and any(target[0]<hi and lo<target[1] for lo,hi in map(array_span,self.retained_arrays()+inputs+[volumes])):
            raise ValueError('coefficient loads must not overlap inputs or retained stream state')
        self._begin();out.zero_();self.coefficient_residual.zero_()
        total=out.flatten();residual=self.coefficient_residual.flatten();source=self.window_coefficient_load.flatten()
        for first,size,b,inner,q,h in self.windows:
            inner.update_device(q,h,query_first=first)
            chunk={k:_slice(v,first,size) for k,v in loads.items()} if differential else _slice(loads,first,size)
            if differential:b.launch(loads=chunk,volumes=_slice(volumes,first,size),coefficient_loads=self.window_coefficient_load)
            else:
                b.launch()
                b.transpose_device(chunk,_slice(volumes,first,size),self.window_coefficient_load)
            src=b.results if differential else {'values':b.values}
            for name,value in src.items():
                if value.size:wp.copy(self.outputs[name],value,dest_offset=first*prod(value.shape[1:]),count=value.size)
            wp.launch(_join_status,1,inputs=[b.transpose_status,self.status],device=self.device)
            if total.size:wp.launch(self.api.add,total.size,inputs=[source,total,residual,self.status],device=self.device)
        if residual.size:wp.launch(self.api.finish,total.size,inputs=[total,residual,self.status],device=self.device)
        self._end()
        if total.size:wp.launch(self.api.gate,total.size,inputs=[total,self.status],device=self.device)
        return out

    def refresh_geometry_status(self,status):
        coefficient_geometry=self.owner.coefficient_geometry_generation if self.owner is not None else self.saved_geometry
        wp.launch(environment_status,1,inputs=[self.evaluator.geometry.generation,self.saved_geometry,self.evaluator.device_search.generation,
            self.saved_search,coefficient_geometry,status],device=self.device)

    def refresh_action_status(self,status):
        current=self.owner.coefficient_generation if self.owner is not None else self.no_coefficients
        wp.launch(result_status,1,inputs=[self.status,self.query_generation,self.saved_query,current,self.saved_coefficients,status],device=self.device)
        self.refresh_geometry_status(status)

    def prepare_body_loads(self,element_body,body_count,*,torque=True):
        if not self.is_material:raise ValueError('body loads require material reactions')
        if self.polygon_material:
            from ._polygon_material import PolygonBodyLoads
            return PolygonBodyLoads(self,element_body,body_count,torque)
        from ._device_body_loads import BodyLoads
        return BodyLoads(self,element_body,body_count,torque)

    def check(self):
        if not self.launched:raise RuntimeError('launch/apply the stream before checking its results')
        self.refresh_action_status(self.status)
        code=int(self.status.numpy()[0])
        if code==3:raise OverflowError('stream window pair capacity exceeded; recreate with a larger pair_capacity')
        if code==7:raise ValueError('stale stream result: relaunch after geometry/search/coefficient updates')
        if self.evaluator.is_discs and code:
            from ._disc_evaluate import disc_status_error
            message=disc_status_error(code)
            if message:raise ValueError(message)
        if code:raise ValueError(f'invalid stream inputs or nonrepresentable output (status {code})')
        return self


def iter_evaluate(*args,**kwargs):
    raise ValueError('host chunk iteration is removed; use prepare_streamed_device and explicit device outputs')


def evaluate_streamed(provider,queries,supports,**options):
    batch=provider.prepare_streamed_device(queries,supports,**options);batch.launch()
    return batch


def apply_material_streamed(provider,queries,supports,fluid_velocity,masses,velocity_gradient=None,**options):
    batch=provider.prepare_streamed_device(queries,supports,**options);batch.apply_device(fluid_velocity,masses,velocity_gradient)
    return batch
