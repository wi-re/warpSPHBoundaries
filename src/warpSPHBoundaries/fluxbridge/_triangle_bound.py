"""Caller-owned raw and constant-field actions on canonical shared adjacency."""
from functools import lru_cache
import warp as wp
from .evaluate import Batch
from .device_buffers import require_array,reject_output_overlap
from ._triangle_direct import first_moment_optimization_level,groups,kernels,metadata
from ._triangle_local import kernels as local_kernels
from .triangle_func import power5_optimization_level


@lru_cache(None)
def field_kernel(precision,kernel,kind,entries,components,transpose,lanes=1,powered=None,add=False,optimization_level=None):
    if powered is None:
        weight=kernels(precision,kernel,kind,entries).weight
    types=metadata(precision);real,vec3=types.real,types.vec
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    count=len(entries);tile=min(4,max(1,16//count),components);sums=wp.types.vector(length=count*tile,dtype=real)
    from ._triangle_constant_loads import group_sum_function
    reduce=group_sum_function(precision,lanes)
    module_options=None if optimization_level is None else {'optimization_level':optimization_level}
    @wp.func
    def pair(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),
             q:wp.array(dtype=vec3),h:wp.array(dtype=real),
             elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),qi:int,p:int,unused_output:wp.array2d(dtype=real)):
        e=elements[p]
        if wp.static(powered is not None):
            return powered(q[qi]-shifts[p],h[qi],facets,starts,e,unused_output)
        else:
            return weight(vec(vertices[e,0,0],vertices[e,0,1]),vec(vertices[e,1,0],vertices[e,1,1]),vec(vertices[e,2,0],vertices[e,2,1]),
                          vec(q[qi][0]-shifts[p][0],q[qi][1]-shifts[p][1]),h[qi])
    @wp.kernel(module='unique',enable_backward=False,module_options=module_options)
    def forward(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                fields:wp.array2d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();qi=tid//wp.static((components+tile-1)//tile);component_tile=tid%wp.static((components+tile-1)//tile)
        total=sums(real(0.));error=sums(real(0.))
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                value=pair(vertices,facets,starts,q,h,elements,shifts,qi,p,fields);e=elements[p]
                for c in range(wp.static(tile)):
                    component=component_tile*wp.static(tile)+c
                    if component<wp.static(components):
                        for j in range(wp.static(count)):
                            index=wp.static(j*tile)+c;term=value[j]*fields[e,component];updated=total[index]+term
                            if wp.abs(total[index])>=wp.abs(term):error[index]+=(total[index]-updated)+term
                            else:error[index]+=(term-updated)+total[index]
                            total[index]=updated
        for c in range(wp.static(tile)):
            component=component_tile*wp.static(tile)+c
            if component<wp.static(components):
                for j in range(wp.static(count)):
                    result=total[wp.static(j*tile)+c]+error[wp.static(j*tile)+c]
                    if wp.static(add):
                        out[qi,wp.static(entries[j][0]),component]+=result
                    else:
                        out[qi,wp.static(entries[j][0]),component]=result
    @wp.kernel(module='unique',enable_backward=False,module_options=module_options)
    def adjoint(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
                queries:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                indices:wp.array(dtype=int),offsets:wp.array(dtype=int),loads:wp.array3d(dtype=real),volumes:wp.array(dtype=real),
                workers:int,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes);worker=(tid//wp.static(lanes))%workers
        e=target//wp.static(components);component=target%wp.static(components);total=real(0.);error=real(0.)
        if status[0]==0:
            for row in range(offsets[e]+worker*wp.static(lanes)+lane,offsets[e+1],workers*wp.static(lanes)):
                p=indices[row];qi=queries[p];values=pair(vertices,facets,starts,q,h,elements,shifts,qi,p,out)
                for j in range(wp.static(count)):
                    value=volumes[qi]*loads[qi,wp.static(entries[j][0]),component]*values[j];updated=total+value
                    if wp.abs(total)>=wp.abs(value):error+=(total-updated)+value
                    else:error+=(value-updated)+total
                    total=updated
        value=reduce(total,error)
        if lane==0:wp.atomic_add(out,e,component,value)
    return forward,adjoint,tile


class BoundBatch(Batch):
    def __init__(self,evaluator,neighbors):
        if not neighbors._built:raise ValueError('bind current built device adjacency')
        super().__init__(evaluator,neighbors,value_columns=0)
        self.last_status=None
        # The measured C6 FP64 PTX option applies to these complete, pure
        # bundles when they are bound to a single coefficient component.
        requests=evaluator.requests
        default_c6_power5_ptx=(
            self.local_powered_raw and not evaluator.boundary_edges
            and evaluator.precision=='float64' and evaluator.kernel=='w6'
            and evaluator.device.is_cuda and wp.config.optimization_level is None
            and evaluator.device.get_cuda_output_format()=='ptx'
            and len(requests)==len(set(requests))
            and all(r.profile=='kernel_power5' for r in requests))
        self._power5_bound_opt2=(default_c6_power5_ptx
            and (len(requests)==4 and all(sum(r.alpha)==1 and len(r.derivative)==1 for r in requests)
                 or len(requests)==3 and all(sum(r.alpha)==2 and not r.derivative for r in requests)))
        self._power5_linear_hessian_field_opt2=(
            default_c6_power5_ptx and len(requests)==6
            and all(sum(r.alpha)==1 and len(r.derivative)==2 for r in requests)
            and len({(r.alpha,tuple(sorted(r.derivative))) for r in requests})==6)
        self.local=local_kernels(evaluator.precision,{'w2':4,'w4':6,'w6':8}.get(evaluator.kernel,4))
    def _begin(self,inputs,outputs,status):
        ev=self.evaluator;real=ev.api.real
        require_array(status,(1,),int,ev.device,'status')
        for out in (*outputs,status):reject_output_overlap(out,(ev,ev.geometry,self.neighbors,ev.device_search),tuple(inputs)+tuple(a for a in (*outputs,status) if a is not out))
        self.refresh_status();wp.copy(status,self.status)
        from ._triangle_local import validate_batch
        validate_batch(self,status)
        for a in inputs:
            if a.dtype==real and a.size:wp.launch(self.local.finite,a.size,inputs=[a.flatten(),status,False,False],device=ev.device)
        self.last_status=status
    def _finish(self,outputs,status):
        ev=self.evaluator
        for out in outputs:
            if out.size:wp.launch(self.local.result_finite,out.size,inputs=[out.flatten(),status],device=ev.device)
        for out in outputs:
            if out.size:wp.launch(self.local.gate,out.size,inputs=[out.flatten(),status],device=ev.device)
    def launch(self,*,out,status):
        ev=self.evaluator
        require_array(out,(self.query_count,len(ev.requests)),ev.api.real,ev.device,'requested integrals')
        self._begin((),(out,),status)
        if ev.is_discs:
            from ._disc_evaluate import launch
            launch(self,out,status)
            self._finish((out,),status)
            return out
        if self.local_powered_raw:
            self._launch_local_powered(out,status)
            self._finish((out,),status)
            return out
        for kind,entries in groups(ev.requests,not ev.device.is_cuda):
            if self.query_count:
                optimization_level=first_moment_optimization_level(ev,kind)
                stage=kernels(ev.precision,ev.kernel,kind,entries,optimization_level).query
                wp.launch(stage,self.query_count,inputs=[ev.geometry.elements,self.q,self.h,self.offsets,self.pe,self.shifts,status,out],device=ev.device)
        self._finish((out,),status);return out
    def _field_families(self,component_count=1,*,transpose=False):
        ev=self.evaluator
        if self.local_powered_raw:
            tune=self._power5_bound_opt2 or (not transpose and self._power5_linear_hessian_field_opt2)
            if tune and component_count==1:
                return tuple((None,entries,powered,add,2) for entries,powered,add in ev.api.raw_field_weights)
            return tuple((None,entries,powered,add,
                          power5_optimization_level(ev.precision,ev.kernel,ev.requests[entries[0][0]])
                          if ev.api.power5_ptx_tuning else None)
                         for entries,powered,add in ev.api.raw_field_weights)
        return tuple((kind,entries,None,False,first_moment_optimization_level(ev,kind))
                     for kind,entries in groups(ev.requests,not ev.device.is_cuda))

    def interpolate_device(self,values,*,out,status):
        ev=self.evaluator;e=ev.geometry.element_count
        if not isinstance(values,wp.array) or values.ndim!=2:raise ValueError('constant element values require [E,C]')
        c=values.shape[1];require_array(values,(e,c),ev.api.real,ev.device,'element values')
        require_array(out,(self.query_count,len(ev.requests),c),ev.api.real,ev.device,'field results')
        self._begin((values,),(out,),status)
        if ev.is_discs:
            from ._disc_field import kernels as disc_fields
            api=disc_fields(ev.precision,(),c,bound_channels=ev.disc_channels,kernel_name=ev.kernel,
                            periodic=ev.device_search.periodic_images,outside=ev.disc_exterior)
            if self.query_count and c:
                g=ev.geometry
                wp.launch(api.forward,(self.query_count,api.blocks),inputs=[
                    self.q,self.h,g.centers,g.radii,self.offsets,self.pe,self.shifts,values.reshape((e,1,c)),
                    out.reshape((self.query_count,len(ev.requests)*c)),status,None,None,None,None,None],device=ev.device)
            self._finish((out,),status)
            return out
        for kind,entries,powered,add,optimization_level in self._field_families(c):
            f,_,tile=field_kernel(ev.precision,ev.kernel,kind,entries,c,False,powered=powered,add=add,
                                   optimization_level=optimization_level)
            if self.query_count and c:wp.launch(f,self.query_count*((c+tile-1)//tile),inputs=[ev.geometry.elements,ev.facets,ev.starts,self.q,self.h,self.offsets,self.pe,self.shifts,values,out,status],device=ev.device)
        self._finish((out,),status);return out
    def transpose_device(self,loads,volumes,out,*,status):
        ev=self.evaluator;e=ev.geometry.element_count
        if not self.neighbors.build_reverse and not getattr(ev,'disc_exterior',False):
            raise ValueError('coefficient loads require reverse adjacency prepared explicitly')
        if not isinstance(out,wp.array) or out.ndim!=2:raise ValueError('constant coefficient loads require [E,C]')
        c=out.shape[1];require_array(out,(e,c),ev.api.real,ev.device,'coefficient loads')
        require_array(loads,(self.query_count,len(ev.requests),c),ev.api.real,ev.device,'field loads')
        require_array(volumes,(self.query_count,),ev.api.real,ev.device,'query volumes')
        self._begin((loads,volumes),(out,),status);out.zero_()
        if volumes.size:wp.launch(self.local.finite,volumes.size,inputs=[volumes,status,False,True],device=ev.device)
        if ev.is_discs:
            from ._disc_field import kernels as disc_fields
            api=disc_fields(ev.precision,(),c,bound_channels=ev.disc_channels,kernel_name=ev.kernel,
                            periodic=ev.device_search.periodic_images,outside=ev.disc_exterior)
            if e and c:
                g=ev.geometry
                wp.launch(api.transpose,(e,api.blocks),inputs=[
                    self.q,self.h,g.centers,g.radii,self.pq,self.neighbors.reverse,self.neighbors.reverse_offsets,
                    self.shifts,loads.reshape((self.query_count,len(ev.requests)*c)),volumes,out.reshape((e,1,c)),status],
                    device=ev.device)
            self._finish((out,),status)
            return out
        lanes=32 if ev.device.is_cuda else 1
        workers=min(512 if ev.precision=='float32' else 1024,max(1,(self.count+max(1,e)*31)//(max(1,e)*32))) if ev.device.is_cuda else 1
        for kind,entries,powered,add,optimization_level in self._field_families(c,transpose=True):
            _,f,_=field_kernel(ev.precision,ev.kernel,kind,entries,c,True,lanes,powered,add,optimization_level)
            if e and c:wp.launch(f,e*c*lanes*workers,inputs=[ev.geometry.elements,ev.facets,ev.starts,self.q,self.h,self.pq,self.pe,self.shifts,self.neighbors.reverse,self.neighbors.reverse_offsets,loads,volumes,workers,out,status],device=ev.device)
        self._finish((out,),status);return out
    def check(self):
        super().check()
        if self.last_status is not None:
            code=int(self.last_status.numpy()[0])
            if self.evaluator.is_discs and code:
                from ._disc_evaluate import disc_status_error
                message=disc_status_error(code)
                if message:raise ValueError(message)
            if code:raise ValueError('invalid direct action inputs or result')
        return self
