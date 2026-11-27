"""Constant point resistance of one planar polygon domain."""
from numbers import Integral
from types import SimpleNamespace

import warp as wp

from ._device_polygon import kernels
from .contract import Request
from ._device_actions import DeviceSum, validate_aliases
from ._device_lifetime import advance, result_status, validate
from ._device_body_loads import join_status
from ._device_results import DeviceResults
from .device_buffers import reject_output_overlap, require_array
from .evaluate import Batch, Evaluator
from .material import MaterialBatch


class PolygonMaterialEvaluator(Evaluator):
    def __init__(self, material, kernel, precision, device, compact, search):
        super().__init__(material.geometry,[Request((0,0))],kernel=kernel,precision=precision,
                         device=device,compact=compact,search=search,_polygon_field=True)
        self.material = material
        self.status_source = material.status
        self.coefficient_generation = material.generation
        self.coefficient_geometry_generation = material.geometry.generation

    def make_batch(self, local_queries=None, supports=None, pair_capacity=0, value_columns=0, *, neighbors=None):
        if neighbors is None:
            _, _, neighbors = self._device_inputs(local_queries,supports,pair_capacity,build_reverse=False)
        batch = Batch(self,neighbors,retain_pairs=False,workspace_count=0,value_columns=value_columns)
        batch.owner = self
        if local_queries is not None:
            batch.update_device(local_queries,supports)
        return batch

    def prepare_device(self, local_queries, supports, *, pair_capacity):
        return self.make_batch(local_queries,supports,pair_capacity)


def moment_function(evaluator, source_tile=False):
    api = evaluator.api
    real, vec, Plan = api.real, api.vec, api.Plan
    integrate, totals, fma = api.direct_edge, api.direct_values, api.multiply_add
    polygon = kernels(evaluator.precision)
    winding,periodic_winding,fold_tile = polygon.winding,polygon.periodic_winding,polygon.fold_tile
    periodic = evaluator.device_search.periodic_images
    spanning = evaluator.device_search.spanning_polygon
    outside = evaluator.geometry.solid == 'outside'
    count = len(evaluator.requests)
    compact_torque=source_tile and periodic and not spanning

    @wp.func
    def trace(a:vec,b:vec,query:vec,radius:real,plan:Plan,
              weights:totals,residual:totals,columns:int):
        p0,p1 = (a-query)/radius,(b-query)/radius
        tangent = wp.normalize(b-a)
        endpoint = p0
        if wp.dot(p1,p1)<wp.dot(p0,p0):
            endpoint = p1
        height = fma(tangent[1],endpoint[0],-tangent[0]*endpoint[1])
        return integrate(p0,p1,tangent,plan,real(0),weights,residual,columns,height)

    @wp.func
    def moments(i:int,q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                offsets:wp.array(dtype=int),edges:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                cut:wp.array(dtype=vec),seams:wp.array2d(dtype=int),plan:Plan,status:wp.array(dtype=int)):
        if wp.static(spanning):
            occupancy = periodic_winding(q[i],facets,cut)
        else:
            occupancy = winding(q[i],facets)
        if occupancy < real(0) or occupancy > real(1):
            wp.atomic_max(status,0,4)
        weight,residual = totals(),totals()
        shift_moment,shift_residual=vec(),vec()
        for p in range(offsets[i],offsets[i+1]):
            row = edges[p]
            a,b = facets[row,0],facets[row,1]
            query=q[i]
            if wp.static(periodic):
                query-=shifts[p]
            if wp.static(compact_torque):
                shift=shifts[p]
                if shift[0]!=real(0) or shift[1]!=real(0):
                    # A non-nearest image cannot contain the support centre
                    # under the compact chart guard. Its mass is edge flux.
                    flux,_=trace(a,b,query,h[i],plan,totals(),totals(),wp.static(count))
                    term=flux-residual
                    updated=weight+term
                    residual=(updated-weight)-term
                    weight=updated
                    lever=-shift*flux[0]-shift_residual
                    updated_shift=shift_moment+lever
                    shift_residual=(updated_shift-shift_moment)-lever
                    shift_moment=updated_shift
                    continue
            weight,residual=trace(a,b,query,h[i],plan,weight,residual,wp.static(count))
        if wp.static(outside):
            weight = -weight
            weight[0] += real(1)-occupancy
        else:
            weight[0] += occupancy
        if wp.static(count == 3):
            weight[1] *= h[i]
            weight[2] *= h[i]
        if wp.static(compact_torque):
            weight[1]+=shift_moment[0]
            weight[2]+=shift_moment[1]
        return weight
    return moments


def point_kernels(evaluator):
    api = evaluator.api
    real, vec, Plan, fma = api.real, api.vec, api.Plan, api.multiply_add
    moments = moment_function(evaluator)

    @wp.kernel(module='unique',enable_backward=False)
    def apply(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
              offsets:wp.array(dtype=int),edges:wp.array(dtype=int),shifts:wp.array(dtype=vec),
              cut:wp.array(dtype=vec),seams:wp.array2d(dtype=int),plan:Plan,
              resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
              velocity:wp.array2d(dtype=real),masses:wp.array(dtype=real),status:wp.array(dtype=int),
              force:wp.array2d(dtype=real),power:wp.array(dtype=real)):
        i = wp.tid()
        if status[0] != 0:
            return
        mass = masses[i]*moments(i,q,h,facets,offsets,edges,shifts,cut,seams,plan,status)[0]
        dx,dy = velocity[i,0]-skeleton[0,0,0],velocity[i,1]-skeleton[0,0,1]
        fx = -mass*fma(resistance[0,0,0,0],dx,resistance[0,0,0,1]*dy)
        fy = -mass*fma(resistance[0,0,1,0],dx,resistance[0,0,1,1]*dy)
        force[i,0] = fx
        force[i,1] = fy
        power[i] = -fma(fx,dx,fy*dy)

    @wp.kernel(module='unique',enable_backward=False)
    def reaction_sum(total:wp.array(dtype=real),component:int,reaction:wp.array3d(dtype=real)):
        reaction[0,0,component] = -total[0]

    @wp.kernel(module='unique',enable_backward=False)
    def integrals(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                  offsets:wp.array(dtype=int),edges:wp.array(dtype=int),shifts:wp.array(dtype=vec),
              cut:wp.array(dtype=vec),seams:wp.array2d(dtype=int),plan:Plan,
                  resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
                  values:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i = wp.tid()
        if status[0] != 0:
            return
        weight = moments(i,q,h,facets,offsets,edges,shifts,cut,seams,plan,status)[0]
        for d in range(wp.static(2)):
            x = weight*resistance[0,0,d,0]
            y = weight*resistance[0,0,d,1]
            values[i,2*d] = x
            values[i,2*d+1] = y
            values[i,4+d] = fma(x,skeleton[0,0,0],y*skeleton[0,0,1])

    wp.set_module_options({'fuse_fp':False},module=apply.module)
    wp.set_module_options({'fuse_fp':False},module=integrals.module)
    return SimpleNamespace(apply=apply,reaction_sum=reaction_sum,integrals=integrals)


class PolygonPointBatch(MaterialBatch):
    def __init__(self,material,batch):
        super().__init__(material,batch,direct=True)
        self.kernels = point_kernels(batch.evaluator)
        self.force_components = (self.force[:,0],self.force[:,1]) if batch.query_count else (self.power,self.power)
        self.action_revision = wp.zeros(1,dtype=wp.int64,device=batch.evaluator.device)

    @property
    def bytes(self):
        return super().bytes+self.action_revision.capacity

    def begin_action(self, velocity, masses):
        b = self.batch
        ev = b.evaluator
        require_array(velocity,self.force.shape,ev.api.real,ev.device,'velocity')
        require_array(masses,(b.query_count,),ev.api.real,ev.device,'masses')
        validate_aliases(self,(velocity,masses))
        b.refresh_status()
        wp.copy(self.action_status,b.status)
        if b.query_count:
            wp.launch(self.input_guards.point,b.query_count,inputs=[velocity,masses,self.action_status],device=ev.device)

    def apply_device(self, velocity, masses):
        self.begin_action(velocity,masses)
        b = self.batch
        ev = b.evaluator
        if b.query_count:
            wp.launch(self.kernels.apply,b.query_count,inputs=[
                b.q,b.h,ev.facets,b.offsets,b.pe,b.shifts,getattr(ev.geometry,'cut_chart',None),ev.geometry.periodic_seams,ev.plan,self.material.resistance_controls,
                self.material.controls,velocity,masses,self.action_status,self.force,self.power],device=ev.device)
        return self.finish_action()

    def finish_action(self):
        ev = self.batch.evaluator
        for component, force in enumerate(self.force_components):
            self.energy_reduction.run(force,self.action_status)
            wp.launch(self.kernels.reaction_sum,1,inputs=[self.dissipation,component,self.reaction],device=ev.device)
        self.energy_reduction.run(self.power,self.action_status)
        self.output_contract.run(self.action_status)
        self.record_action()
        wp.launch(advance,1,inputs=[self.action_revision],device=ev.device)
        self.action_launched = True
        return self.force,self.reaction,self.power

    def prepare_body_loads(self,element_body,body_count,*,torque=True):
        return PolygonBodyLoads(self,element_body,body_count,torque)

    def prepare_integrals_device(self):
        return PolygonIntegrals(self.batch.evaluator,neighbors=self.batch.neighbors)


class PolygonIntegrals:
    """Compact A/b integrals sharing the live constant material and search."""
    def __init__(self,evaluator,local_queries=None,supports=None,pair_capacity=0,*,neighbors=None):
        self.batch = evaluator.make_batch(local_queries,supports,pair_capacity,6,neighbors=neighbors)
        self.values = self.batch.values
        self.status = self.batch.status
        real, device = evaluator.api.real, evaluator.device
        n = self.batch.query_count
        size = wp.types.type_size_in_bytes(real)
        self.resistance = wp.array(ptr=self.values.ptr,shape=(n,2,2),strides=(6*size,2*size,size),dtype=real,device=device)
        self.forcing = wp.array(ptr=self.values.ptr+4*size if n else self.values.ptr,
                                shape=(n,2),strides=(6*size,size),dtype=real,device=device)
        self.kernel = point_kernels(evaluator).integrals
        self.saved_query = wp.empty(1,dtype=wp.int64,device=device)
        self.saved_coefficients = wp.empty(1,dtype=wp.int64,device=device)
        self.saved_status = wp.empty(1,dtype=int,device=device)
        self.launched = False

    @property
    def bytes(self):
        return self.batch.bytes+sum(a.capacity for a in (self.saved_query,self.saved_coefficients,self.saved_status))

    def launch(self):
        b = self.batch
        ev = b.evaluator
        material = ev.material
        b.refresh_status()
        if b.query_count:
            wp.launch(self.kernel,b.query_count,inputs=[
                b.q,b.h,ev.facets,b.offsets,b.pe,b.shifts,getattr(ev.geometry,'cut_chart',None),ev.geometry.periodic_seams,ev.plan,material.resistance_controls,
                material.controls,self.values,self.status],device=ev.device)
        b.output_contract.run(self.status)
        wp.copy(self.saved_status,self.status)
        wp.copy(self.saved_query,b.query_generation)
        wp.copy(self.saved_coefficients,material.generation)
        self.launched = True
        return self.resistance,self.forcing

    def update_device(self,local_queries,supports):
        self.batch.update_device(local_queries,supports)
        return self

    def check(self):
        b = self.batch
        b.check()
        ev = b.evaluator
        if self.launched:
            wp.launch(result_status,1,inputs=[
                self.saved_status,b.query_generation,self.saved_query,ev.material.generation,
                self.saved_coefficients,self.status],device=ev.device)
            if int(self.status.numpy()[0]):
                raise ValueError('stale or invalid polygon material integrals')
        return self


def body_kernels(evaluator, torque, tiled, point_evaluator):
    api = evaluator.api
    real, vec, Plan, fma = api.real, api.vec, api.Plan, api.multiply_add
    spanning=evaluator.device_search.spanning_polygon and torque
    moments = moment_function(evaluator,source_tile=torque and evaluator.device_search.periodic_images and not spanning)
    fold_tile=kernels(evaluator.precision).fold_tile
    framed = evaluator.device_search.framed

    @wp.kernel(module='unique',enable_backward=False)
    def check_owner(owner:wp.array(dtype=int),count:int,centers:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        body = owner[0]
        if body < 0 or body >= count:
            wp.atomic_max(status,0,5)
        elif wp.static(torque):
            if not wp.isfinite(centers[body,0]) or not wp.isfinite(centers[body,1]):
                wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def partial_torque(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                       offsets:wp.array(dtype=int),edges:wp.array(dtype=int),shifts:wp.array(dtype=vec),
              cut:wp.array(dtype=vec),seams:wp.array2d(dtype=int),plan:Plan,
                       resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
                       velocity:wp.array2d(dtype=real),masses:wp.array(dtype=real),
                       owner:wp.array(dtype=int),centers:wp.array2d(dtype=real),
                       frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                       partials:wp.array(dtype=real),status:wp.array(dtype=int),
                       point_status:wp.array(dtype=int),force:wp.array2d(dtype=real),
                       power:wp.array(dtype=real)):
        block,lane = wp.tid()
        width = wp.block_dim() if wp.static(tiled) else 1
        total,residual = real(0),real(0)
        if point_status[0] == 0:
            body = owner[0]
            use_torque = status[0] == 0
            about_x,about_y = real(0),real(0)
            if use_torque:
                about_x,about_y = real(centers[body,0]),real(centers[body,1])
                if wp.static(framed):
                    x,y = about_x-frame_center[0],about_y-frame_center[1]
                    about_x = fma(rotation[0,0],x,rotation[1,0]*y)
                    about_y = fma(rotation[0,1],x,rotation[1,1]*y)
            for i in range(block*width+lane,q.shape[0],partials.shape[0]*width):
                weight = moments(i,q,h,facets,offsets,edges,shifts,cut,seams,plan,point_status)
                dx = velocity[i,0]-skeleton[0,0,0]
                dy = velocity[i,1]-skeleton[0,0,1]
                traction_x = fma(resistance[0,0,0,0],dx,resistance[0,0,0,1]*dy)
                traction_y = fma(resistance[0,0,1,0],dx,resistance[0,0,1,1]*dy)
                mass = masses[i]
                fx = -mass*weight[0]*traction_x
                fy = -mass*weight[0]*traction_y
                force[i,0] = fx
                force[i,1] = fy
                power[i] = -fma(fx,dx,fy*dy)
                if use_torque:
                    point=q[i]
                    if wp.static(spanning):
                        point=fold_tile(point,cut)
                    arm_x = fma(point[0]-about_x,weight[0],weight[1])
                    arm_y = fma(point[1]-about_y,weight[0],weight[2])
                    term = mass*fma(arm_x,traction_y,-arm_y*traction_x)-residual
                    updated = total+term
                    residual = (updated-total)-term
                    total = updated
        if wp.static(tiled):
            total = wp.tile_sum(wp.tile(total))[0]
        if lane == 0:
            partials[block] = total

    if spanning:
        polygon=kernels(evaluator.precision)
        winding=polygon.winding
        scalar_api=point_evaluator.api
        integrate,Totals,ScalarPlan=scalar_api.direct_edge,scalar_api.direct_values,scalar_api.Plan
        outside=evaluator.geometry.solid=='outside'

        @wp.func
        def cut_terms(q:vec,h:real,facets:wp.array2d(dtype=vec),edges:wp.array(dtype=int),
                      shifts:wp.array(dtype=vec),begin:int,end:int,cut:wp.array(dtype=vec),
                      seams:wp.array2d(dtype=int),plan:ScalarPlan):
            axis=int(cut[0][2])
            lo,hi=cut[0][0],cut[0][1]
            neighbour=fold_tile(q,cut)
            wrap=real(0)
            if neighbour[axis]-h<lo:
                wrap=hi-lo
            elif neighbour[axis]+h>hi:
                wrap=lo-hi
            if wrap==real(0):
                return real(0),axis
            neighbour[axis]+=wrap
            adjacent=winding(neighbour,facets)
            face=hi if wrap>real(0) else lo
            sign=real(1) if wrap>real(0) else real(-1)
            if wp.static(outside):
                adjacent=-adjacent
                if neighbour[axis]==face:
                    adjacent+=real(.5)
            mass,residual=Totals(),Totals()
            physical=end-begin
            closed=physical+2*seams.shape[0]
            for index in range(closed+wp.static(int(outside))):
                left,right,tangent=vec(),vec(),vec()
                if index==closed:
                    # The outside phase occupies the rest of the source strip.
                    tangent=vec(real(0),sign,real(0)) if axis==0 else vec(-sign,real(0),real(0))
                    center=vec()
                    center[axis]=(face-neighbour[axis])/h
                    left,right=center-tangent,center+tangent
                else:
                    row=int(0)
                    query=neighbour
                    if index<physical:
                        live=begin+index
                        row=edges[live]
                        query=q-shifts[live]
                        along=query[axis]
                        if (wrap>real(0) and along<hi) or (wrap<real(0) and along>=lo):
                            continue
                    else:
                        seam=index-physical
                        row=seams[seam//2,seam%2]
                    start=wp.static(1 if outside else 0)
                    a,b=facets[row,start],facets[row,1-start]
                    left,right=(a-query)/h,(b-query)/h
                    tangent=wp.normalize(b-a)
                endpoint=left
                if wp.dot(right,right)<wp.dot(left,left):
                    endpoint=right
                height=fma(tangent[1],endpoint[0],-tangent[0]*endpoint[1])
                mass,residual=integrate(left,right,tangent,plan,real(0),mass,residual,1,height)
            return wrap*(adjacent+mass[0]),axis

        @wp.kernel(module='unique',enable_backward=False,module_options={'fuse_fp':False})
        def cut_correction(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                           offsets:wp.array(dtype=int),edges:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                           cut:wp.array(dtype=vec),seams:wp.array2d(dtype=int),plan:ScalarPlan,
                           resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
                           velocity:wp.array2d(dtype=real),masses:wp.array(dtype=real),
                           partials:wp.array(dtype=real),status:wp.array(dtype=int),point_status:wp.array(dtype=int)):
            block,lane=wp.tid()
            width=wp.block_dim() if wp.static(tiled) else 1
            total,residual=real(0),real(0)
            if point_status[0]==0 and status[0]==0:
                for i in range(block*width+lane,q.shape[0],partials.shape[0]*width):
                    arm,axis=cut_terms(q[i],h[i],facets,edges,shifts,offsets[i],offsets[i+1],cut,seams,plan)
                    if arm!=real(0):
                        dx,dy=velocity[i,0]-skeleton[0,0,0],velocity[i,1]-skeleton[0,0,1]
                        across=1-axis
                        traction=fma(resistance[0,0,across,0],dx,resistance[0,0,across,1]*dy)
                        if axis==1:
                            traction=-traction
                        term=masses[i]*arm*traction-residual
                        updated=total+term
                        residual=(updated-total)-term
                        total=updated
            if wp.static(tiled):
                total=wp.tile_sum(wp.tile(total))[0]
            if lane==0:
                partials[block]+=total
    else:
        cut_correction=None

    @wp.kernel(module='unique',enable_backward=False)
    def write(owner:wp.array(dtype=int),reaction:wp.array3d(dtype=real),
              moment:wp.array(dtype=real),rotation:wp.array2d(dtype=real),body_force:wp.array2d(dtype=real),
              body_torque:wp.array(dtype=real),status:wp.array(dtype=int)):
        b = wp.tid()
        owned = status[0] == 0 and b == owner[0]
        fx,fy = real(0),real(0)
        if owned:
            fx,fy = real(reaction[0,0,0]),real(reaction[0,0,1])
            if wp.static(framed):
                x,y = fx,fy
                fx = fma(rotation[0,0],x,rotation[0,1]*y)
                fy = fma(rotation[1,0],x,rotation[1,1]*y)
        body_force[b,0] = fx
        body_force[b,1] = fy
        if wp.static(torque):
            body_torque[b] = moment[0] if owned else real(0)

    wp.set_module_options({'fuse_fp':False},module=partial_torque.module)
    return SimpleNamespace(guard=check_owner,partial_torque=partial_torque,cut_correction=cut_correction,write=write)


class PolygonBodyLoads:
    """Body loads of one polygon domain, with optional distributed torque."""
    def __init__(self,batch,element_body,body_count,torque):
        if not isinstance(body_count,Integral) or not 0 < body_count < 2**31:
            raise ValueError('polygon material body_count must be a positive static int32 extent')
        if type(torque) is not bool:
            raise ValueError('torque must be boolean metadata')
        ev = batch.batch.evaluator
        if torque and ev.device_search.periodic_images and not ev.device_search.spanning_polygon and ev.geometry.solid=='outside':
            raise NotImplementedError('periodic polygon body torque requires an authored image lever-arm convention')
        require_array(element_body,(1,),wp.int32,ev.device,'domain body row')
        self.batch,self.evaluator = batch,ev
        self.streamed = getattr(batch,'polygon_material',False)
        self.body_count,self.want_torque = int(body_count),torque
        self.element_body = wp.clone(element_body,requires_grad=False)
        self.force = wp.empty((self.body_count,2),dtype=ev.api.real,device=ev.device)
        self.torque = wp.empty(self.body_count,dtype=ev.api.real,device=ev.device) if torque else None
        self.status = wp.full(1,7,dtype=int,device=ev.device)
        self.current_status = wp.empty_like(self.status)
        self.saved_action = wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.output_contract = DeviceResults((self.force,self.torque) if torque else (self.force,),
                                             ev.precision,ev.device)
        self.moment_evaluator = ev
        if torque:
            requests = [Request((0,0)),Request((1,0)),Request((0,1))]
            self.moment_evaluator = Evaluator(ev.geometry,requests,kernel=ev.kernel,precision=ev.precision,
                                              device=ev.device,search=ev.device_search,_polygon_field=True)
            width = 128 if ev.device.is_cuda else 1024
            self.lanes = width if ev.device.is_cuda else 1
            limit = 4*ev.device.sm_count if ev.device.is_cuda else 64
            count = batch.batch.query_count
            if self.streamed:
                from .streaming import kernels as sums
                count = min(count,batch.query_capacity)
                self.accumulate = sums(ev.precision,compensated=True)
                self.total = wp.empty(1,dtype=ev.api.real,device=ev.device)
                self.residual = wp.empty_like(self.total)
            blocks = min((count+width-1)//width,limit)
            self.partials = wp.empty(blocks,dtype=ev.api.real,device=ev.device)
            self.sum = DeviceSum(blocks,ev.precision,ev.device)
        self.kernels = body_kernels(self.moment_evaluator,torque,ev.device.is_cuda,ev)

    @property
    def workspace_bytes(self):
        if not self.want_torque:return 0
        accumulation = self.total.capacity+self.residual.capacity if self.streamed else 0
        return self.partials.capacity+self.sum.array_bytes+accumulation

    @property
    def array_bytes(self):
        outputs = self.torque.capacity if self.want_torque else 0
        control = self.element_body.capacity+self.status.capacity+self.current_status.capacity+self.saved_action.capacity
        return self.workspace_bytes+self.force.capacity+control+outputs

    def update_device(self,element_body):
        ev = self.evaluator
        require_array(element_body,(1,),wp.int32,ev.device,'domain body row')
        wp.copy(self.element_body,element_body)
        self.status.fill_(7)
        return self

    def _point_window(self,window,centers,velocity,masses):
        b = window.batch
        ev = self.evaluator
        search = ev.device_search
        frame_center = search.frame_center if search.framed else None
        rotation = search.frame_rotation if search.framed else None
        window.begin_action(velocity,masses)
        if self.partials.size:
            material = ev.material
            wp.launch(self.kernels.partial_torque,(self.partials.size,self.lanes),block_dim=self.lanes,
                      inputs=[b.q,b.h,ev.facets,b.offsets,b.pe,b.shifts,getattr(ev.geometry,'cut_chart',None),
                              ev.geometry.periodic_seams,self.moment_evaluator.plan,
                              material.resistance_controls,material.controls,velocity,masses,
                              self.element_body,centers,frame_center,rotation,self.partials,self.status,
                              window.action_status,window.force,window.power],device=ev.device)
            if self.kernels.cut_correction is not None:
                wp.launch(self.kernels.cut_correction,(self.partials.size,self.lanes),block_dim=self.lanes,
                          inputs=[b.q,b.h,ev.facets,b.offsets,b.pe,b.shifts,ev.geometry.cut_chart,
                                  ev.geometry.periodic_seams,ev.plan,material.resistance_controls,
                                  material.controls,velocity,masses,self.partials,self.status,
                                  window.action_status],device=ev.device)
        window.finish_action()
        wp.launch(join_status,1,inputs=[window.action_status,self.status],device=ev.device)
        self.sum.run(self.partials,self.status)
        if self.streamed:
            wp.launch(self.accumulate.add,1,inputs=[self.sum.output,self.total,self.residual,self.status],
                      device=ev.device)
        return self.sum.output

    def apply_device(self,centers=None,*,velocity=None,masses=None):
        batch,ev = self.batch,self.evaluator
        rotation = ev.device_search.frame_rotation if ev.device_search.framed else None
        moment = None
        if self.want_torque:
            if velocity is None or masses is None:
                raise ValueError('point body torque requires current velocity and masses')
            require_array(centers,(self.body_count,2),ev.api.real,ev.device,'body centers',contiguous=False)
            protected = [self.force,self.torque,self.status,self.partials,self.saved_action,*self.sum.levels]
            if self.streamed:protected.extend((self.total,self.residual))
            require_array(velocity,batch.force.shape,ev.api.real,ev.device,'velocity')
            require_array(masses,(batch.batch.query_count,),ev.api.real,ev.device,'masses')
            validate_aliases(batch,(centers,velocity,masses))
            for out in protected:
                reject_output_overlap(out,(),(centers,velocity,masses))
            self.status.zero_()
            wp.launch(self.kernels.guard,1,inputs=[self.element_body,self.body_count,centers,self.status],device=ev.device)
            if self.streamed:
                self.total.zero_()
                self.residual.zero_()
                batch._apply_material_device(velocity,masses,point_loads=self,centers=centers)
                wp.launch(join_status,1,inputs=[batch.status,self.status],device=ev.device)
                wp.launch(self.accumulate.finish,1,inputs=[self.total,self.residual,self.status],device=ev.device)
                moment = self.total
            else:
                moment = self._point_window(batch,centers,velocity,masses)
        else:
            if centers is not None or velocity is not None or masses is not None:
                raise ValueError('force-only body loads consume the last point action')
            if not batch.action_launched:
                raise RuntimeError('apply the polygon material before its body loads')
            batch.refresh_action_status(self.status)
            wp.launch(self.kernels.guard,1,inputs=[self.element_body,self.body_count,centers,self.status],device=ev.device)
        wp.launch(self.kernels.write,self.body_count,inputs=[
            self.element_body,batch.reaction,moment,rotation,self.force,self.torque,self.status],device=ev.device)
        self.output_contract.run(self.status)
        wp.copy(self.saved_action,batch.action_revision)
        return self.force,self.torque

    def check(self):
        self.batch.refresh_action_status(self.current_status)
        wp.launch(validate,1,inputs=[self.batch.action_revision,self.saved_action,self.status,self.current_status],
                  device=self.evaluator.device)
        if int(self.status.numpy()[0]) or int(self.current_status.numpy()[0]):
            raise ValueError('stale or invalid polygon material body loads')
        return self
