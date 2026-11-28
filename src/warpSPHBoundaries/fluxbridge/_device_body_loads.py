"""Deterministic body loads from existing element reactions, without host data.

Internal prepared consumer of MaterialBatch. Ownership rows follow the caller's
body order; torque is about its world-space centre, as in SceneReaction/Body.
Constant-skeleton point material integrates its physical torque from current inputs.
"""
from functools import lru_cache
import operator
from numbers import Integral
from types import SimpleNamespace
import warp as wp
from ._static_array import static_array
from .device_buffers import require_array,array_span
from ._device_fields import lattice
from ._integer_ops import Scan64,MergePairs

BLOCK=128
wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@wp.kernel(enable_backward=False)
def ownership(ids:wp.array(dtype=int),body_count:int,keys:wp.array(dtype=wp.int64),
              rows:wp.array(dtype=int),counts:wp.array(dtype=wp.int64),status:wp.array(dtype=int)):
    e=wp.tid();b=ids[e]
    if b<0 or b>=body_count:
        wp.atomic_max(status,0,5);b=body_count
    else:wp.atomic_add(counts,b,wp.int64(1))
    keys[e]=wp.int64(b)*wp.int64(ids.shape[0])+wp.int64(e);rows[e]=e


@wp.kernel(enable_backward=False)
def tile_counts(offsets:wp.array(dtype=wp.int64),counts:wp.array(dtype=wp.int64)):
    b=wp.tid();counts[b]=wp.int64(0)
    if b+1<offsets.shape[0]:counts[b]=(offsets[b+1]-offsets[b]+(wp.int64(BLOCK)-wp.int64(1)))//wp.int64(BLOCK)


@wp.kernel(enable_backward=False)
def join_status(source:wp.array(dtype=int),target:wp.array(dtype=int)):
    wp.atomic_max(target,0,source[0])


@wp.kernel(enable_backward=False)
def point_generation(query:wp.array(dtype=wp.int64), controls:wp.array(dtype=wp.int64),
                     saved:wp.array(dtype=wp.int64), status:wp.array(dtype=int), record:bool):
    if record:
        saved[0]=query[0]
        saved[1]=controls[0]
    elif saved[0]!=query[0] or saved[1]!=controls[0]:
        wp.atomic_max(status,0,7)


@lru_cache(None)
def source_center(precision, framed):
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d

    @wp.func
    def local(body:int, centers:wp.array2d(dtype=real), origin:wp.array(dtype=real),
              rotation:wp.array2d(dtype=real)):
        x = centers[body,0]
        y = centers[body,1]
        if wp.static(framed):
            # The supplied centre belongs to the chosen source tile. Folding it
            # as a particle query would change the physical moment arm.
            x -= origin[0]
            y -= origin[1]
            return vec(rotation[0,0]*x + rotation[1,0]*y,
                       rotation[0,1]*x + rotation[1,1]*y)
        return vec(x,y)

    return local


@lru_cache(None)
def point_torque_kernel(precision, power, lanes, framed, resistance_degree=0, discs=False,
                        disc_periodic=False, disc_exterior=False):
    from ._triangle_constant_loads import helpers
    h = helpers(precision, power, lanes)
    k = h.k
    real, vec, vec3 = k.real, k.vec, k.vec3
    radial, norm = k.coefficients, k.normalization
    if discs:
        from ._disc_evaluate import terms
        kernel={3:'cubic',4:'w2',6:'w4',8:'w6'}[power]
        disc_moments = terms(precision,(('kernel',(0,0),()),('kernel',(1,0),()),('kernel',(0,1),())),
                             kernel,outside=disc_exterior).contribution
    elif resistance_degree:
        from ._triangle_material_reference import functions as projection
        kernel={3:'cubic',4:'w2',6:'w4',8:'w6'}[power]
        degree=resistance_degree
        projection_moments=projection(precision,degree+1,homogeneous=True,kernel=kernel,local=True)
        nodes=lattice(degree)
        indices={alpha:i for i,alpha in enumerate(lattice(degree+1))}
        products=tuple(tuple(indices[tuple(n+(i==j) for i,n in enumerate(alpha))]
                             for j in range(3)) for alpha in nodes)
        # B_alpha^p lambda_j = (alpha_j+1)/(p+1) B_(alpha+e_j)^(p+1).
        factors=tuple(tuple((n+1)/(degree+1) for n in alpha) for alpha in nodes)
    else:
        integral = k.api.integral
        if power == 3:
            mass_first = k.api.mass_first
        else:
            first_moment = k.api.first_moment
    local_center = source_center(precision, framed)

    @wp.func
    def store(index:int, value:real, accumulate:bool, moment:wp.array(dtype=real),
              body_force:wp.array2d(dtype=real), status:wp.array(dtype=int)):
        result = value
        if accumulate:
            # Across stream windows the final body force has not yet been
            # reduced. Its two slots can hold the ordered torque sum and error.
            total, error = h.add(value, body_force[index,0], body_force[index,1])
            body_force[index,0] = total
            body_force[index,1] = error
            result = total + error
        moment[index] = result
        if not wp.isfinite(result):
            wp.atomic_max(status,0,6)

    @wp.kernel(module='unique', enable_backward=False)
    def apply(rows: wp.array(dtype=int), body_offsets: wp.array(dtype=wp.int64),
              centers: wp.array2d(dtype=real), frame_origin: wp.array(dtype=real),
              rotation: wp.array2d(dtype=real), vertices: wp.array3d(dtype=real),
              disc_centers:wp.array(dtype=vec3),disc_radii:wp.array(dtype=real),
              positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
              shifts: wp.array(dtype=vec3), queries: wp.array(dtype=int),
              reverse: wp.array(dtype=int), offsets: wp.array(dtype=int),
              resistance: wp.array4d(dtype=real), skeleton: wp.array3d(dtype=real),
              velocity: wp.array2d(dtype=real), masses: wp.array(dtype=real),
              workers: int, moment: wp.array(dtype=real), body_force:wp.array2d(dtype=real),
              accumulate:bool, series:wp.array2d(dtype=real), status: wp.array(dtype=int)):
        group = wp.tid() // wp.static(lanes)
        body = group // workers
        worker = group % workers
        lane = wp.tid() % wp.static(lanes)
        total = real(0.)
        error = real(0.)
        if status[0] == 0:
            center = local_center(body, centers, frame_origin, rotation)
            begin = int(body_offsets[body])
            end = int(body_offsets[body + 1])
            # Distribute owned elements first. If a body has fewer elements
            # than groups, split their reverse-adjacency rows across the peers.
            row_groups = wp.min(workers, wp.max(1, end - begin))
            row_group = worker % row_groups
            peer = worker // row_groups
            peers = (workers - 1 - row_group) // row_groups + 1
            for row in range(begin + row_group, end, row_groups):
                e = rows[row]
                lo,hi = int(0),positions.shape[0]
                if wp.static(not disc_exterior):
                    lo,hi = int(offsets[e]),int(offsets[e+1])
                for slot in range(lo + peer*wp.static(lanes) + lane,hi,peers*wp.static(lanes)):
                    pair,qi = int(0),slot
                    if wp.static(not disc_exterior):
                        pair = int(reverse[slot])
                        qi = int(queries[pair])
                    if wp.static(discs):
                        position = positions[qi]
                        if wp.static(disc_periodic):
                            # Accumulate the periodic image on its authored
                            # disc with the source-frame physical lever.
                            position-=shifts[pair]
                        delta = vec(velocity[qi,0]-skeleton[e,0,0],velocity[qi,1]-skeleton[e,0,1])
                        density = masses[qi]*vec(
                            resistance[e,0,0,0]*delta[0]+resistance[e,0,0,1]*delta[1],
                            resistance[e,0,1,0]*delta[0]+resistance[e,0,1,1]*delta[1])
                        moments = disc_moments(position,disc_centers[e],disc_radii[e],supports[qi],status)
                        lever = vec(moments[1],moments[2])+(vec(position[0],position[1])-center)*moments[0]
                        total,error = h.add(lever[0]*density[1]-lever[1]*density[0],total,error)
                    else:
                        a, b, c, q = k.pair(vertices, positions, shifts, qi, e, pair)
                        radius = supports[qi]
                        slip = vec(velocity[qi, 0] - skeleton[e, 0, 0],
                                   velocity[qi, 1] - skeleton[e, 0, 1])
                        if wp.static(resistance_degree > 0):
                            qa=(a-q)/radius
                            qb=(b-q)/radius
                            qc=(c-q)/radius
                            weights=projection_moments(vec3(qa[0],qa[1],real(0.)),vec3(qb[0],qb[1],real(0.)),
                                                       vec3(qc[0],qc[1],real(0.)),series)
                            for node in range(wp.static(len(products))):
                                node=wp.static(node)
                                arm=vec(real(0.))
                                for vertex in range(wp.static(3)):
                                    vertex=wp.static(vertex)
                                    offset=a-center
                                    if wp.static(vertex==1):offset=b-center
                                    if wp.static(vertex==2):offset=c-center
                                    weight=weights[wp.static(products[node][vertex])]*real(wp.static(factors[node][vertex]))
                                    arm+=offset*weight
                                density=masses[qi]*vec(resistance[e,node,0,0]*slip[0]+resistance[e,node,0,1]*slip[1],
                                                       resistance[e,node,1,0]*slip[0]+resistance[e,node,1,1]*slip[1])
                                total,error=h.add(arm[0]*density[1]-arm[1]*density[0],total,error)
                        else:
                            if wp.static(power == 3):
                                moments = mass_first(a, b, c, q, radius, radial, norm)
                                arm = vec(moments[1], moments[2]) + (q - center) * moments[0]
                            else:
                                weight = integral(a, b, c, q, radius, radial, norm)
                                arm = first_moment(a, b, c, q, radius, radial, norm) + (q - center) * weight
                            density = masses[qi] * vec(resistance[e, 0, 0, 0] * slip[0] + resistance[e, 0, 0, 1] * slip[1],
                                                      resistance[e, 0, 1, 0] * slip[0] + resistance[e, 0, 1, 1] * slip[1])
                            total, error = h.add(arm[0] * density[1] - arm[1] * density[0], total, error)
        value = h.group_sum(total, error)
        if lane == 0:
            store(group,value,accumulate,moment,body_force,status)

    @wp.kernel(module='unique', enable_backward=False)
    def finish(partials: wp.array(dtype=real), workers: int, moment: wp.array(dtype=real),
               body_force:wp.array2d(dtype=real), accumulate:bool,status: wp.array(dtype=int)):
        body = wp.tid() // wp.static(lanes)
        lane = wp.tid() % wp.static(lanes)
        total = real(0.)
        error = real(0.)
        for worker in range(lane, workers, wp.static(lanes)):
            total, error = h.add(partials[body*workers + worker], total, error)
        value = h.group_sum(total, error)
        if lane == 0:
            store(body,value,accumulate,moment,body_force,status)

    if lanes>1 and resistance_degree:
        # CUDA 12.9 spends minutes optimizing this projection at O3.
        # Preserve explicit Warp settings and its architecture fallback.
        options={}
        if wp.config.optimization_level is None:options['optimization_level']=2
        if wp.config.cuda_output is None:options['cuda_output']='cubin'
        if options:wp.set_module_options(options,module=apply.module)
    return apply, finish


@lru_cache(None)
def kernels(precision,degree,torque,first,framed=False,disc_affine=False):
    real=getattr(wp,precision);channels=3 if torque else 2
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    local_center=source_center(precision,framed)

    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual

    @wp.func
    def chunk(body:int,start:int,end:int,c:int,rows:wp.array(dtype=int),
              reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),disc_centers:wp.array(dtype=vec),
              centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),values:wp.array2d(dtype=real),
              frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real)):
        total=real(0.0);residual=real(0.0);cx=real(0.0);cy=real(0.0)
        if wp.static(first and torque):
            if c==2:
                center=local_center(body,centers,frame_center,rotation)
                cx=center[0];cy=center[1]
        for row in range(start,end):
            if wp.static(first):
                e=rows[row]
                if wp.static(disc_affine):
                    value=real(0.0)
                    if c<2:value=reaction[e,0,c]
                    elif wp.static(torque):
                        x=disc_centers[e][0]-cx
                        y=disc_centers[e][1]-cy
                        value=(x*reaction[e,0,1]-y*reaction[e,0,0])+reaction[e,1,1]-reaction[e,2,0]
                    total,residual=add(total,residual,value)
                else:
                    for a in range(reaction.shape[1]):
                        value=real(0.0)
                        if c<2:value=reaction[e,a,c]
                        elif wp.static(torque):
                            # Subtract the torque origin before interpolation.
                            x=vertices[e,0,0]-cx;y=vertices[e,0,1]-cy
                            if wp.static(degree>0):
                                s=real(bary[a,0])/real(degree);t=real(bary[a,1])/real(degree)
                                x=x+s*(vertices[e,1,0]-vertices[e,0,0])+t*(vertices[e,2,0]-vertices[e,0,0])
                                y=y+s*(vertices[e,1,1]-vertices[e,0,1])+t*(vertices[e,2,1]-vertices[e,0,1])
                            value=x*reaction[e,a,1]-y*reaction[e,a,0]
                        total,residual=add(total,residual,value)
            else:total,residual=add(total,residual,values[row,c])
        return total+residual

    @wp.kernel(module='unique',enable_backward=False)
    def tiles(rows:wp.array(dtype=int),reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
              disc_centers:wp.array(dtype=vec),
              centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),values:wp.array2d(dtype=real),
              offsets:wp.array(dtype=wp.int64),next_offsets:wp.array(dtype=wp.int64),
              out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tile,c=wp.tid();value=real(0.0);bodies=next_offsets.shape[0]-1
        if status[0]==0 and wp.int64(tile)<next_offsets[bodies]:
            lo=int(0);hi=bodies
            while lo<hi:
                mid=(lo+hi)//2
                if next_offsets[mid+1]<=wp.int64(tile):lo=mid+1
                else:hi=mid
            start=offsets[lo]+(wp.int64(tile)-next_offsets[lo])*wp.int64(BLOCK)
            end=wp.min(start+wp.int64(BLOCK),offsets[lo+1])
            value=chunk(lo,int(start),int(end),c,rows,reaction,vertices,disc_centers,centers,bary,values,frame_center,rotation)
            if not wp.isfinite(value):wp.atomic_max(status,0,6)
        out[tile,c]=value

    @wp.kernel(module='unique',enable_backward=False)
    def finish(rows:wp.array(dtype=int),reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
               disc_centers:wp.array(dtype=vec),
               centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),values:wp.array2d(dtype=real),
               offsets:wp.array(dtype=wp.int64),force:wp.array2d(dtype=real),moment:wp.array(dtype=real),status:wp.array(dtype=int)):
        body,c=wp.tid();value=real(0.0)
        if status[0]==0:
            value=chunk(body,int(offsets[body]),int(offsets[body+1]),c,rows,reaction,vertices,disc_centers,centers,bary,values,frame_center,rotation)
            if wp.static(framed):
                if c<2:
                    # Only the final bounded chunk is reread for the other force
                    # component. No global transformed reaction/position buffer.
                    other=chunk(body,int(offsets[body]),int(offsets[body+1]),1-c,rows,reaction,vertices,disc_centers,centers,bary,values,frame_center,rotation)
                    value=rotation[c,c]*value+rotation[c,1-c]*other
            if not wp.isfinite(value):wp.atomic_max(status,0,6)
        if c<2:force[body,c]=value
        elif wp.static(torque):moment[body]=value

    @wp.kernel(module='unique',enable_backward=False)
    def guard_reactions(reaction:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a=wp.tid()
        if status[0]==0:
            if not wp.isfinite(reaction[e,a,0]) or not wp.isfinite(reaction[e,a,1]):wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def guard_centers(centers:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        b=wp.tid()
        if status[0]==0:
            if not wp.isfinite(centers[b,0]) or not wp.isfinite(centers[b,1]):wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(force:wp.array2d(dtype=real),moment:wp.array(dtype=real),status:wp.array(dtype=int)):
        b=wp.tid()
        if status[0]!=0:
            force[b,0]=real(wp.nan);force[b,1]=real(wp.nan)
            if wp.static(torque):moment[b]=real(wp.nan)

    return SimpleNamespace(tiles=tiles,finish=finish,reactions=guard_reactions,centers=guard_centers,gate=gate)


class BodyLoads:
    """Batch-bound preparation, not a geometry evaluator or a Scene adapter."""
    def __init__(self,batch,element_body,body_count,torque):
        geo=batch.material.geometry
        if not getattr(geo,'device_resident',False) or geo.dimension!=2:
            raise NotImplementedError('body loads require typed 2D material batches')
        prepared=getattr(getattr(batch,'batch',None),'neighbors',None)
        self.search=getattr(prepared,'search',None)
        self.framed=getattr(self.search,'framed',False)
        if not isinstance(body_count,Integral):raise ValueError('body_count must be static nonnegative int32 integer metadata')
        body_count=operator.index(body_count)
        if body_count<0 or body_count>2**31-1:raise ValueError('body_count must be a nonnegative int32 integer')
        if type(torque) is not bool:raise ValueError('torque must be a boolean')
        degree=batch.material.provenance['velocity_degree']
        self.discs = getattr(geo,'is_discs',False)
        disc_affine = self.discs and degree>0
        self.point_torque = torque and degree == 0
        self.stream_torque = False
        if self.point_torque:
            from ._triangle_constant_action import ConstantMaterialBatch
            from .streaming import ResidentStream
            self.stream_torque = isinstance(batch, ResidentStream)
            windows = batch.batches if self.stream_torque else (batch,)
            from ._device_material_direct import DirectMaterialBatch
            if self.discs:
                kernel=windows[0].batch.evaluator.kernel
                power,resistance_degree = {'cubic':3,'w2':4,'w4':6,'w6':8}[kernel],0
            elif all(isinstance(window,ConstantMaterialBatch) for window in windows):
                power=windows[0].batch.evaluator.support_power
                resistance_degree=0
            elif all(isinstance(window,DirectMaterialBatch) and not window.affine and
                     window.material.provenance['resistance_degree'] in (1,2,3)
                     for window in windows):
                kernel=windows[0].batch.evaluator.kernel
                power={'cubic':3,'w2':4,'w4':6,'w6':8}[kernel]
                resistance_degree=windows[0].material.provenance['resistance_degree']
            else:
                raise NotImplementedError('P0 torque requires P0–P3 point resistance')
        require_array(element_body,(geo.element_count,),int,geo.device,'element body rows')
        self.batch=batch;self.geo=geo;self.body_count=body_count;self.want_torque=torque;self.degree=degree
        reduce_nodal_torque = torque and not self.point_torque
        self.device=geo.device;self.real=geo.radii.dtype if self.discs else geo.elements.dtype
        self.channels=3 if reduce_nodal_torque else 2
        self.frame_center=self.search.frame_center if self.framed else wp.empty(0,dtype=self.real,device=self.device)
        self.frame_rotation=self.search.frame_rotation if self.framed else wp.empty((0,0),dtype=self.real,device=self.device)
        self.frame_generation=wp.empty(1 if self.framed else 0,dtype=wp.int64,device=self.device)
        self.element_body=wp.empty_like(element_body)
        self.ownership_status=wp.empty(1,dtype=int,device=self.device);self.status=wp.empty_like(self.ownership_status)
        self.sort=MergePairs(geo.element_count,self.device)
        self.counts=wp.empty(body_count+1,dtype=wp.int64,device=self.device)
        self.scan=Scan64(body_count+1,self.device);self.offsets=self.scan.output
        self.schedules=[];maximum=geo.element_count;capacity=maximum
        while maximum>BLOCK:
            capacity=min(capacity,(capacity+(BLOCK-1)*min(body_count,capacity))//BLOCK)
            counts=wp.empty(body_count+1,dtype=wp.int64,device=self.device);scan=Scan64(body_count+1,self.device)
            self.schedules.append((counts,scan,capacity));maximum=(maximum+BLOCK-1)//BLOCK
        # Only two partial-load buffers are live at a time. Smaller later
        # schedules reuse bounded views; nothing scales with query-pair capacity.
        self.work=[wp.empty((s[2],self.channels),dtype=self.real,device=self.device) for s in self.schedules[:2]]
        self.views=[wp.array(ptr=self.work[i%2].ptr,shape=(s[2],self.channels),dtype=self.real,device=self.device,copy=False) for i,s in enumerate(self.schedules)]
        self.force=wp.empty((body_count,2),dtype=self.real,device=self.device)
        self.torque=wp.empty(body_count,dtype=self.real,device=self.device) if torque else None
        self._moment=self.torque if torque else self.force.flatten()
        self._no_centers=wp.empty((0,2),dtype=self.real,device=self.device)
        self.bary=(static_array([(b[1],b[2]) for b in lattice(degree)],dtype=int,device=self.device)
                   if reduce_nodal_torque and not disc_affine else wp.empty((0,2),dtype=int,device=self.device))
        self.first=kernels(geo.precision,degree,reduce_nodal_torque,True,self.framed,disc_affine)
        self.partial=kernels(geo.precision,degree,reduce_nodal_torque,False,self.framed)
        self.gate = kernels(geo.precision,degree,torque,True,self.framed).gate
        if self.point_torque:
            self.lanes = 32 if self.device.is_cuda else 1
            from ._triangle_material_cap import device_series
            self.cap_series=device_series(geo.precision,{3:'cubic',4:'w2',6:'w4',8:'w6'}[power],
                                          resistance_degree+1,self.device,resistance_degree>0 and geo.element_count>0)
            periodic_disc=self.discs and self.search.periodic_images
            exterior_disc=self.discs and geo.solid=='outside'
            self.integrate_torque,self.finish_torque = point_torque_kernel(
                geo.precision,power,self.lanes,self.framed,resistance_degree,self.discs,periodic_disc,exterior_disc)
            self.torque_schedules = {}
            self.energy_buffers = []
            for window in windows:
                levels = window.energy_reduction.levels
                self.energy_buffers.extend(levels)
                # The final level is the public dissipation. Earlier levels
                # are available after each window finishes its material action.
                workers = max(1,levels[0].size//max(1,body_count)) if self.device.is_cuda and len(levels)>1 else 1
                self.torque_schedules[window] = (workers,levels[0] if workers>1 else self.torque)
            self.workers,self.torque_partials = self.torque_schedules[windows[0]]
            self.point_generation = wp.empty(2,dtype=wp.int64,device=self.device)
        self.update_device(element_body);self.launched=False

    @property
    def workspace_bytes(self):return sum(a.capacity for a in self.work)

    @property
    def array_bytes(self):
        arrays=(self.element_body,self.ownership_status,self.status,self.counts,self.force,self.bary,self._no_centers,self.frame_generation)
        point_bytes=self.point_generation.capacity+self.cap_series.capacity if self.point_torque else 0
        return sum(a.capacity for a in arrays)+point_bytes+(self.torque.capacity if self.torque is not None else 0)+self.workspace_bytes+self.sort.array_bytes+self.scan.array_bytes+sum(c.capacity+s.array_bytes for c,s,_ in self.schedules)

    def update_device(self,element_body):
        require_array(element_body,self.element_body.shape,int,self.device,'element body rows')
        wp.copy(self.element_body,element_body);self.ownership_status.zero_();self.counts.zero_()
        if self.geo.element_count:
            wp.launch(ownership,self.geo.element_count,inputs=[self.element_body,self.body_count,self.sort.keys[0],self.sort.values[0],self.counts,self.ownership_status],device=self.device)
            self.sort.run()
        self.scan.run(self.counts);previous=self.offsets
        for counts,scan,_ in self.schedules:
            wp.launch(tile_counts,counts.shape,inputs=[previous,counts],device=self.device)
            scan.run(counts);previous=scan.output
        # An independently captured action can refresh this status at replay.
        # A Python flag reset here would hide device errors after that replay.
        self.status.fill_(7)
        return self

    def apply_device(self,centers=None,*,velocity=None,masses=None):
        """P0 torque refreshes material force and torque from the same live inputs."""
        if self.point_torque:
            if velocity is None or masses is None:
                raise ValueError('P0 torque requires current velocity and masses')
        elif velocity is not None or masses is not None:
            raise ValueError('only P0 point torque consumes current velocity and masses')
        elif not self.batch.action_launched:
            raise RuntimeError('apply the material batch before reducing body loads')
        if self.want_torque:
            require_array(centers,(self.body_count,2),self.real,self.device,'body centers',contiguous=False)
            cs=array_span(centers)
            protected=[self.force,self.status,self.ownership_status,*self.work,self.torque]
            if self.point_torque:
                protected.extend([self.point_generation,self.cap_series,*self.energy_buffers])
            if any(cs[0]<array_span(a)[1] and array_span(a)[0]<cs[1] for a in protected):
                raise ValueError('body centers must not overlap body outputs, status or workspace')
        elif centers is not None:raise ValueError('force-only body loads do not consume centers')
        else:centers=self._no_centers
        if self.point_torque:
            from ._device_actions import validate_aliases
            require_array(velocity,self.batch.force.shape,self.real,self.device,'velocity')
            require_array(masses,(self.batch.batch.query_count,),self.real,self.device,'masses')
            validate_aliases(self.batch,(centers,velocity,masses))
            for source in (velocity,masses):
                lo,hi=array_span(source)
                if source.size and any(lo<array_span(a)[1] and array_span(a)[0]<hi for a in protected):
                    raise ValueError('material inputs must not overlap body outputs, status or workspace')
            if self.stream_torque:
                self.force.zero_()
                wp.copy(self.status,self.ownership_status)
                if self.body_count:
                    wp.launch(self.first.centers,self.body_count,inputs=[centers,self.status],device=self.device)
                self.batch._apply_material_device(velocity,masses,point_loads=self,centers=centers)
            else:self.batch.apply_device(velocity,masses)
        if self.stream_torque:
            wp.launch(join_status,1,inputs=[self.batch.status,self.status],device=self.device)
        else:
            self.batch.refresh_action_status(self.status)
            wp.launch(join_status,1,inputs=[self.ownership_status,self.status],device=self.device)
        if self.point_torque:
            self._point_lifetime(True)
        if self.framed:wp.copy(self.frame_generation,self.search.generation)
        if self.batch.reaction.size:
            wp.launch(self.first.reactions,self.batch.reaction.shape[:2],inputs=[self.batch.reaction,self.status],device=self.device)
        if self.want_torque and self.body_count and not self.stream_torque:
            wp.launch(self.first.centers,self.body_count,inputs=[centers,self.status],device=self.device)
        args=[self.sort.sorted_values,self.batch.reaction,None if self.discs else self.geo.elements,
              self.geo.centers if self.discs else None,centers,self.bary,self.frame_center,self.frame_rotation]
        offsets=self.offsets;values=self.force;api=self.first
        for (_,scan,capacity),out in zip(self.schedules,self.views):
            if capacity:wp.launch(api.tiles,out.shape,inputs=[*args,values,offsets,scan.output,out,self.status],device=self.device)
            offsets=scan.output;values=out;api=self.partial
        if self.body_count:
            wp.launch(api.finish,(self.body_count,self.channels),inputs=[*args,values,offsets,self.force,self._moment,self.status],device=self.device)
            if self.point_torque and not self.stream_torque:
                self._integrate_point(self.batch,centers,velocity,masses)
            wp.launch(self.gate,self.body_count,inputs=[self.force,self._moment,self.status],device=self.device)
        self.launched=True
        return self.force,self.torque

    def _integrate_point(self,window,centers,velocity,masses):
        if self.stream_torque:
            wp.launch(join_status,1,inputs=[window.action_status,self.status],device=self.device)
        if not self.body_count:return
        b=window.batch
        workers,partials=self.torque_schedules[window]
        wp.launch(self.integrate_torque,self.body_count*workers*self.lanes,inputs=[
            self.sort.sorted_values,self.offsets,centers,self.frame_center,self.frame_rotation,
            None if self.discs else self.geo.elements,
            self.geo.centers if self.discs else None,self.geo.radii if self.discs else None,
            b.q,b.h,b.shifts,b.pq,b.neighbors.reverse,b.neighbors.reverse_offsets,
            window.material.resistance_controls,window.material.controls,velocity,masses,workers,
            partials,self.force,self.stream_torque and workers==1,self.cap_series,self.status],device=self.device)
        if workers>1:
            wp.launch(self.finish_torque,self.body_count*self.lanes,inputs=[
                partials,workers,self.torque,self.force,self.stream_torque,self.status],device=self.device)

    def _point_lifetime(self,record):
        b=self.batch.batch
        wp.launch(point_generation,1,inputs=[b.query_generation,b.owner.coefficient_generation,
            self.point_generation,self.status,record],device=self.device)

    def check(self):
        """Explicit synchronizing diagnostic, never part of apply/update."""
        self.batch.check()
        if int(self.ownership_status.numpy()[0]):raise ValueError('element body rows must be in [0, body_count)')
        if self.launched:
            if self.point_torque:
                self._point_lifetime(False)
            if self.framed:
                from ._device_lifetime import validate
                wp.launch(validate,1,inputs=[self.search.generation,self.frame_generation,self.search.status,self.status],device=self.device)
            code=int(self.status.numpy()[0])
            if code==7:raise ValueError('stale body loads: rerun after ownership, frame, query or material updates')
            if code:raise ValueError(f'invalid/nonrepresentable body loads (status {code})')
        return self
