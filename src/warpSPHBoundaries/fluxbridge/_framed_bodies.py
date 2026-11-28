"""One resident work area for typed framed bodies sharing a particle grid."""
from copy import copy
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from .contract import Request
from .device_buffers import reject_output_overlap, require_array
from .evaluate import Batch, Evaluator, _join_status
from .geometry import require_geometry
from ._device_disc_geometry import cavity_index, validate_cavity_frames
from ._device_lifetime import validate
from ._resident_search import PreparedSearch


def _rotation_plan(requests):
    raw = list(requests)

    def column(alpha, derivative, profile):
        request = Request(alpha,tuple(sorted(derivative)),profile)
        if request not in raw:
            raw.append(request)
        return raw.index(request)

    transforms = []
    for r in requests:
        degree = sum(r.alpha)
        order = len(r.derivative)
        if degree == order == 0 and r.profile in ('kernel','support'):
            transforms.append((0,(raw.index(r),),0,0))
        elif degree == 0 and order == 1 and r.profile in ('kernel','cone'):
            transforms.append((1,tuple(column((0,0),(axis,),r.profile) for axis in range(2)),r.derivative[0],0))
        elif degree == 0 and order == 2 and r.profile == 'kernel':
            columns = tuple(column((0,0),(a,b),r.profile) for a in range(2) for b in range(2))
            transforms.append((2,columns,*r.derivative))
        elif degree == order == 1 and r.profile == 'kernel':
            columns = tuple(column(alpha,(b,),r.profile) for alpha in ((1,0),(0,1)) for b in range(2))
            transforms.append((2,columns,0 if r.alpha[0] else 1,r.derivative[0]))
        else:
            raise NotImplementedError('framed body bulk requests require occupancy, support, gradient, covariance, cone or Hessian')
    return tuple(raw),tuple(transforms)


@lru_cache(None)
def kernels(precision, transforms):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.kernel(module='unique',enable_backward=False)
    def accumulate(raw:wp.array2d(dtype=real), rotation:wp.array2d(dtype=real),
                   status:wp.array(dtype=int), out:wp.array2d(dtype=real)):
        i,c = wp.tid()
        if status[0] != 0:
            return
        value = real(0.)
        for column in range(wp.static(len(transforms))):
            if c == wp.static(column):
                if wp.static(transforms[column][0] == 0):
                    value = raw[i,wp.static(transforms[column][1][0])]
                elif wp.static(transforms[column][0] == 1):
                    for a in range(wp.static(2)):
                        value += rotation[wp.static(transforms[column][2]),a]*raw[i,wp.static(transforms[column][1][a])]
                else:
                    for a in range(wp.static(2)):
                        for b in range(wp.static(2)):
                            value += (rotation[wp.static(transforms[column][2]),a]*rotation[wp.static(transforms[column][3]),b]
                                      *raw[i,wp.static(transforms[column][1][2*a+b])])
        out[i,c] += value

    @wp.kernel(module='unique',enable_backward=False)
    def local_axes(source:wp.array(dtype=vec),rotation:wp.array2d(dtype=real),out:wp.array(dtype=vec)):
        i=wp.tid()
        axis=source[i]
        out[i]=vec(rotation[0,0]*axis[0]+rotation[1,0]*axis[1],
                   rotation[0,1]*axis[0]+rotation[1,1]*axis[1],axis[2])

    @wp.kernel(module='unique',enable_backward=False)
    def add(local:wp.array(dtype=real),out:wp.array(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            out[i]+=local[i]

    @wp.kernel(module='unique',enable_backward=False)
    def finite(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if not wp.isfinite(out[wp.tid()]):
            wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:
            out[wp.tid()]=real(wp.nan)

    return SimpleNamespace(accumulate=accumulate,local_axes=local_axes,add=add,finite=finite,gate=gate)


class FramedBodyBatch:
    def __init__(self, bodies, requests, *, particle_grid, cell_width, support_bound, cell_capacity,
                 pair_capacity, periodic=None, domain_max=None, kernel='w2', project_gradient=False):
        if not isinstance(bodies,(tuple,list)) or not bodies or any(not isinstance(b,tuple) or len(b)!=3 for b in bodies):
            raise ValueError('framed bodies require a nonempty sequence of (geometry, centre, rotation) tuples')
        if kernel != 'w2':
            raise NotImplementedError('framed moving body actions currently require Wendland C2')
        if type(project_gradient) is not bool:
            raise ValueError('project_gradient is preparation metadata')
        requests = tuple(requests)
        if not requests or any(not isinstance(r,Request) for r in requests):
            raise ValueError('framed bodies require a fixed nonempty tuple of Request objects')
        self.bodies = tuple(bodies)
        self._cavity = cavity_index(self.bodies)
        self.requests = requests
        require_geometry(bodies[0][0])
        self.precision = bodies[0][0].precision
        self.device = bodies[0][0].device
        self.real = getattr(wp,self.precision)
        self.vec = wp.vec3 if self.precision == 'float32' else wp.vec3d
        self.kernel = kernel
        self.query_count = particle_grid.sortedPositions.shape[0]
        self.n = self.query_count
        self.body_count = len(bodies)
        raw, transform = _rotation_plan(requests)
        self.api = kernels(self.precision,transform)
        kw = dict(device=self.device)
        self.values = wp.empty((self.n,len(requests)),dtype=self.real,**kw)
        self._bulk = wp.empty((self.n,len(raw)),dtype=self.real,**kw)
        self._local = wp.empty(self.n,dtype=self.vec,**kw)
        self._sector = wp.empty(self.n if any(r.profile=='support' for r in requests) else 0,dtype=self.real,**kw)
        self.status = wp.zeros(1,dtype=wp.int32,**kw)
        self.sector_status = wp.empty_like(self.status)
        self._transform_status = wp.empty_like(self.status)
        self._batches = []
        self._geometry_saved = []
        shared = None
        tasks = None
        for i,(geometry,centre,rotation) in enumerate(self.bodies):
            require_geometry(geometry)
            if geometry.dimension != 2 or getattr(geometry,'periodic_seams',None) is not None:
                raise NotImplementedError('framed body integration requires planar interiors or one circular exterior')
            body_periodic = None if self._cavity is not None and i!=self._cavity else periodic
            search = PreparedSearch(geometry,particle_grid=particle_grid,cell_width=cell_width,
                support_bound=support_bound,cell_capacity=cell_capacity,periodic=body_periodic,domain_max=domain_max,
                image_capacity=9*geometry.element_count,device=self.device,precision=self.precision,
                frame=(centre,rotation),_shared_tasks=tasks)
            evaluator = Evaluator(geometry,raw,kernel=kernel,precision=self.precision,device=self.device,search=search)
            if shared is None:
                shared = search.workspace(self.n,pair_capacity,scales=evaluator.scales,
                                          status_source=evaluator.geometry_status,build_reverse=False)
                adjacency = shared
                tasks = search.work_elements,search.work_cells
            else:
                adjacency = copy(shared)
                adjacency.search = search
                adjacency.scales = evaluator.scales
                adjacency.status_source = evaluator.geometry_status
            batch = Batch(evaluator,adjacency,workspace_count=0,retain_pairs=False,_shared_values=self._bulk)
            if not (batch.direct or batch.local_powered_raw):
                raise NotImplementedError('framed body requests must reduce without retaining pair values')
            self._batches.append(batch)
            self._geometry_saved.append(wp.empty_like(geometry.generation))
        self._frames = tuple((batch.evaluator.geometry,batch.evaluator.device_search.frame_center,
                              batch.evaluator.device_search.frame_rotation) for batch in self._batches)
        self._body_arrays = tuple(array for _,centre,rotation in self.bodies for array in (centre,rotation))
        self._body_owners = tuple(owner for batch in self._batches for owner in (
            batch,batch.evaluator,batch.neighbors,batch.evaluator.geometry,batch.evaluator.device_search))
        from ._framed_rigid_actions import plans
        self._terms = tuple(plans(batch,project_gradient) for batch in self._batches)
        self._active = None
        self._inputs = None
        self._ready = False
        self.projection = None
        if project_gradient:
            from ._framed_rigid_actions import ProjectionRows
            self.projection = ProjectionRows(self,min(shared.pair_capacity,self.n*self.body_count))

    def _activate(self, body):
        if self._inputs is None:
            raise RuntimeError('framed bodies require current world queries and supports')
        batch = self._batches[body]
        if body != self._active:
            search = batch.evaluator.device_search
            search.rebuild_device()
            search.local_queries_device(self._inputs[0],out=self._local,status=self._transform_status)
            batch.update_device(self._local,self._inputs[1])
            self._active = body
        return batch

    def update_device(self, world_positions, supports):
        require_array(world_positions,(self.n,2),self.real,self.device,'world query positions',contiguous=False)
        require_array(supports,(self.n,),self.real,self.device,'query supports')
        self._inputs = world_positions,supports
        self._active = None
        self._ready = False
        self.h = supports
        return self

    def _check_snapshot(self, status):
        if not self._ready:
            raise RuntimeError('launch the framed body batch after world query or frame updates')
        if status is not self.status:
            wp.copy(status,self.status)
        for (geometry,_,_),saved in zip(self.bodies,self._geometry_saved):
            wp.launch(validate,1,[geometry.generation,saved,geometry.status,status],device=self.device)

    def _reject_overlap(self,out,*inputs):
        reject_output_overlap(out,(self,self.projection,*self._body_owners),
                              (*(self._inputs or ()),*self._body_arrays,*self._geometry_saved,*inputs))

    @property
    def retained_pair_value_bytes(self):
        """Bytes in raw per-pair value storage across the body reducers."""
        return sum(batch.pairs.capacity+batch.work_storage.capacity for batch in self._batches)

    def check(self):
        """Read the aggregate device status explicitly for diagnostics."""
        self._check_snapshot(self.status)
        code = int(self.status.numpy()[0])
        if code == 3:
            raise OverflowError('framed cell, element-pair or projection-row capacity exceeded')
        if code == 8:
            # Search and disc integration both use code 8. Inspect search
            # status only during this explicit diagnostic to preserve its origin.
            if any(int(batch.evaluator.device_search.status.numpy()[0]) == 8 for batch in self._batches):
                raise OverflowError('framed periodic image capacity exceeded')
        if code == 7:
            raise ValueError('framed geometry changed: launch a fresh snapshot before consuming it')
        if code == 10:
            raise NotImplementedError('a circular exterior requires a nonperiodic domain')
        if code == 11:
            raise ValueError('every compact solid must be contained within the circular cavity')
        if code:
            from ._disc_evaluate import disc_status_error
            raise ValueError(disc_status_error(code) or f'invalid framed body snapshot or terms (status {code})')
        return self

    def _finish(self, out, status):
        if out.size:
            flat = out.reshape((out.size,))
            wp.launch(self.api.finite,out.size,[flat,status],device=self.device)
            wp.launch(self.api.gate,out.size,[flat,status],device=self.device)
        return out

    def launch(self):
        if self._inputs is None:
            raise RuntimeError('framed bodies require current world queries and supports')
        self.values.zero_()
        self.status.zero_()
        self._active = None
        if self.projection is not None:
            self.projection.begin()
        for body, (geometry,centre,rotation) in enumerate(self.bodies):
            _,saved_centre,saved_rotation = self._frames[body]
            wp.copy(saved_centre,centre)
            wp.copy(saved_rotation,rotation)
            wp.copy(self._geometry_saved[body],geometry.generation)
        if self._cavity is not None:
            validate_cavity_frames(self._frames,self._cavity,self.status)
        for body,(_,_,saved_rotation) in enumerate(self._frames):
            batch = self._activate(body)
            batch.launch()
            wp.launch(_join_status,1,[batch.status,self.status],device=self.device)
            if self.values.size:
                wp.launch(self.api.accumulate,self.values.shape,[self._bulk,saved_rotation,self.status,self.values],device=self.device)
            if self.projection is not None:
                self.projection.record(body,batch,saved_rotation)
        self._ready = True
        return self._finish(self.values,self.status)

    def rigid_contact_device(self,*outputs,status,**options):
        self._check_snapshot(self.status)
        # The active body's validated local queries anchor the common world
        # domain. All sources share the same prepared pose snapshot.
        batch = self._batches[self._active]
        options.setdefault('world_positions',self._inputs[0])

        def snapshot(source,label):
            if (type(label) is not int or not 0<=label<self.body_count or
                    (source is not None and (not isinstance(source,tuple) or len(source)!=3 or
                    any(provided is not known for provided,known in zip(source,self.bodies[label]))))):
                raise ValueError('rigid contact requires a body label and its registered frame')
            return self._frames[label]

        options['body_frame'] = snapshot(options.get('body_frame'),options['body_id'])
        options['additional_bodies'] = tuple((snapshot(source,label),label,linear,angular)
            for source,label,linear,angular in options.get('additional_bodies',()))
        optional=tuple(options.get(k) for k in ('world_point','wall_velocity','body_ids','solid_support','source_translation'))
        for out in (*outputs,*optional,status):
            if out is not None:
                self._reject_overlap(out)
        result = batch.rigid_contact_device(*outputs,status=status,**options)
        wp.launch(_join_status,1,[self.status,status],device=self.device)
        if self.n:
            from ._device_rigid_contact import kernels as contact_kernels
            _,gate = contact_kernels(self.precision,False)
            wp.launch(gate,self.n,[status,*outputs,*optional],device=self.device)
        return result

    def sector_area_device(self,axes,half_angles,out):
        require_array(out,(self.n,),self.real,self.device,'sector area')
        require_array(axes,(self.n,),self.vec,self.device,'sector axes')
        require_array(half_angles,(self.n,),self.real,self.device,'sector angles')
        if self._sector.shape[0]!=self.n:
            raise RuntimeError('prepare the support measure before a framed sector request')
        self._reject_overlap(out,axes,half_angles)
        self._check_snapshot(self.sector_status)
        out.zero_()
        stage = self._sector
        if self.n:
            for body, (_,_,rotation) in enumerate(self._frames):
                batch = self._activate(body)
                wp.launch(self.api.local_axes,self.n,[axes,rotation,self._local],device=self.device)
                batch.sector_area_device(self._local,half_angles,stage,_action_status=self._transform_status)
                wp.launch(_join_status,1,[self._transform_status,self.sector_status],device=self.device)
                wp.launch(self.api.add,self.n,[stage,out,self.sector_status],device=self.device)
        return self._finish(out,self.sector_status)

    def rigid_body_gradient_device(self,values,out,*,packing,status,mode='forward'):
        if self.projection is None:
            raise RuntimeError('prepare framed bodies with project_gradient=True before a projection action')
        return self.projection.apply(values,out,packing,status,mode)

    def rigid_body_gradient_moments_device(self,direction,out,*,packing,status,body,query_first=0):
        from ._framed_rigid_actions import moments
        return moments(self,direction,out,packing,status,body,query_first)

    def rigid_morris_moments_device(self,out,*,body,body_ids,normals,source_translation,packing,
                                    contact_status,status,query_first=0,include_selected_occupancy=True):
        """Write aggregate W and selected image K moments, with optional selected W."""
        from ._framed_rigid_actions import morris
        return morris(self,out,body,body_ids,normals,source_translation,packing,contact_status,status,query_first,
                      include_selected_occupancy)
