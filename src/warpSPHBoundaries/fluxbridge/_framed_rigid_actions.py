"""Source-resolved moments and sparse rigid projection rows for framed bodies."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from .contract import RIGID_GRADIENT_REQUESTS, RIGID_MORRIS_REQUESTS, Request
from .device_buffers import require_array
from .evaluate import _join_status
from ._resident_search import frame_kernels


@lru_cache(None)
def triangle_terms(precision,kernel,affine,include_occupancy=False):
    from ._triangle_direct import primitives, metadata
    from ._triangle_morris_local import functions

    api, _, radial, norm = primitives(precision,kernel)
    real, vec = metadata(precision).real, metadata(precision).vec
    v2 = wp.vec2 if precision == 'float32' else wp.vec2d
    profile = functions(precision,4).contractions
    v4 = wp.types.vector(4,real)

    @wp.func
    def gradient(q:vec,h:real,first:int,last:int,vertices:wp.array3d(dtype=real),
                 elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),direction:vec):
        g,a = vec(real(0.)),vec(real(0.))
        for slot in range(first,last):
            e = elements[slot]
            x = v2(q[0]-shifts[slot][0],q[1]-shifts[slot][1])
            u = v2(vertices[e,0,0],vertices[e,0,1])
            v = v2(vertices[e,1,0],vertices[e,1,1])
            w = v2(vertices[e,2,0],vertices[e,2,1])
            if wp.static(affine):
                value,moment = api.pressure_terms(u,v,w,x,h,v2(direction[0],direction[1]),radial,norm)
                a += vec(moment[0],moment[1],x[0]*moment[1]-x[1]*moment[0])
                g += vec(value[0],value[1],x[0]*value[1]-x[1]*value[0])
            else:
                value = api.gradient(u,v,w,x,h,radial,norm)
                g += vec(value[0],value[1],x[0]*value[1]-x[1]*value[0])
        return g,a

    @wp.func
    def morris(q:vec,h:real,first:int,last:int,vertices:wp.array3d(dtype=real),
               elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),image:vec,normal:vec):
        result,error = v4(),v4()
        for slot in range(first,last):
            if not shifts[slot] == image:
                continue
            e = elements[slot]
            x = v2(q[0]-image[0],q[1]-image[1])
            u = v2(vertices[e,0,0],vertices[e,0,1])
            v = v2(vertices[e,1,0],vertices[e,1,1])
            w = v2(vertices[e,2,0],vertices[e,2,1])
            overlap = real(0.)
            if wp.static(include_occupancy):
                overlap = wp.max(real(0.),api.integral(u,v,w,x,h,radial,norm))
            value = profile(u,v,w,x,h,v2(normal[0],normal[1]),norm)
            item = v4(overlap,value[0],value[1],value[2])
            for j in range(4):
                updated = result[j]+item[j]
                if wp.abs(result[j]) >= wp.abs(item[j]):
                    error[j] += (result[j]-updated)+item[j]
                else:
                    error[j] += (item[j]-updated)+result[j]
                result[j] = updated
        return result+error

    return gradient,morris


@lru_cache(None)
def frame_vectors(precision):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.func
    def local(value:vec,R:wp.array2d(dtype=real)):
        return vec(R[0,0]*value[0]+R[1,0]*value[1],R[0,1]*value[0]+R[1,1]*value[1],real(0.))

    @wp.func
    def world(value:vec,R:wp.array2d(dtype=real)):
        return vec(R[0,0]*value[0]+R[0,1]*value[1],R[1,0]*value[0]+R[1,1]*value[1],value[2])

    return real,vec,local,world


@lru_cache(None)
def gradient_kernels(precision,shape,gradient_plan,gradient):
    real,vec,local,world = frame_vectors(precision)

    @wp.func
    def gradient_at(i:int,q:wp.array(dtype=vec),h:wp.array(dtype=real),offsets:wp.array(dtype=int),
                    elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                    facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),centres:wp.array(dtype=vec),
                    radii:wp.array(dtype=real),plan:gradient_plan,direction:vec,status:wp.array(dtype=int)):
        if wp.static(shape=='polygon'):
            return gradient(q[i],h[i],offsets[i],offsets[i+1],facets,starts,elements,shifts,plan,direction,status)
        elif wp.static(shape=='disc'):
            return gradient(q[i],h[i],offsets[i],offsets[i+1],centres,radii,elements,shifts,direction,status)
        else:
            return gradient(q[i],h[i],offsets[i],offsets[i+1],vertices,elements,shifts,direction)

    @wp.kernel(module='unique',enable_backward=False)
    def moments(q:wp.array(dtype=vec),h:wp.array(dtype=real),offsets:wp.array(dtype=int),
                elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),centres:wp.array(dtype=vec),
                radii:wp.array(dtype=real),plan:gradient_plan,R:wp.array2d(dtype=real),
                direction:wp.array(dtype=real),packing:wp.array(dtype=real),first:int,
                status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
        row = wp.tid()
        G,A = vec(real(0.)),vec(real(0.))
        if status[0]==0:
            if not wp.isfinite(direction[0]) or not wp.isfinite(direction[1]) or not wp.isfinite(packing[0]) or packing[0]<real(0.):
                wp.atomic_max(status,0,5)
            else:
                d = local(vec(direction[0],direction[1],real(0.)),R)
                g,a = gradient_at(first+row,q,h,offsets,elements,shifts,vertices,facets,starts,centres,radii,plan,d,status)
                G = packing[0]*world(g,R)
                A = packing[0]*world(a,R)
        for j in range(3):
            out[row,j] = G[j]
            out[row,j+3] = A[j]

    @wp.kernel(module='unique',enable_backward=False)
    def record(q:wp.array(dtype=vec),h:wp.array(dtype=real),offsets:wp.array(dtype=int),
               elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
               facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),centres:wp.array(dtype=vec),
               radii:wp.array(dtype=real),plan:gradient_plan,R:wp.array2d(dtype=real),
               scan:wp.array(dtype=wp.int64),starts_body:wp.array(dtype=int),body:int,
               status:wp.array(dtype=int),row:wp.array(dtype=int),coefficients:wp.array(dtype=vec)):
        i = wp.tid()
        if status[0]==0 and scan[i]!=scan[i+1]:
            g,unused = gradient_at(i,q,h,offsets,elements,shifts,vertices,facets,starts,centres,radii,plan,vec(real(0.)),status)
            value = world(g,R)
            if not wp.isfinite(value):
                wp.atomic_max(status,0,6)
            slot = starts_body[body]+int(scan[i])
            row[slot] = i
            coefficients[slot] = value

    return SimpleNamespace(record=record,moments=moments)


@lru_cache(None)
def morris_kernel(precision,shape,periodic,morris_plan,morris,include_occupancy):
    from warpSPHCore.math.wp_distance import project_mod
    real,vec,local,world = frame_vectors(precision)
    frame = frame_kernels(precision,2,periodic)
    first_column = 2 if include_occupancy else 1

    @wp.kernel(module='unique',enable_backward=False)
    def selected_morris(q:wp.array(dtype=vec),h:wp.array(dtype=real),offsets:wp.array(dtype=int),
               elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
               facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),centres:wp.array(dtype=vec),
               radii:wp.array(dtype=real),plan:morris_plan,R:wp.array2d(dtype=real),
               original:wp.array2d(dtype=real),centre:wp.array(dtype=real),lo:wp.array(dtype=real),
               hi:wp.array(dtype=real),periods:wp.array(dtype=bool),first:int,body:int,bodies:int,ids:wp.array(dtype=int),
               normals:wp.array(dtype=vec),translation:wp.array(dtype=vec),packing:wp.array(dtype=real),
               bulk:wp.array2d(dtype=real),mass_column:int,status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
        row=wp.tid()
        i=first+row
        for j in range(wp.static(first_column+3)):
            out[row,j]=real(0.)
        if status[0]!=0:
            return
        if ids[i]<-1 or ids[i]>=bodies:
            wp.atomic_max(status,0,5)
            return
        if ids[i]!=body:
            return
        image = translation[i]
        normal = normals[i]
        valid = (wp.isfinite(image) and image[2]==real(0.) and wp.isfinite(normal) and normal[2]==real(0.)
                 and wp.abs(wp.dot(normal,normal)-real(1.))<=real(1.e-5)
                 and wp.isfinite(packing[0]) and packing[0]>=real(0.))
        for axis in range(2):
            if wp.static(periodic):
                if periods[axis]:
                    length=hi[axis]-lo[axis]
                    valid=valid and image[axis]==wp.round(image[axis]/length)*length
                else:
                    valid=valid and image[axis]==real(0.)
            else:
                valid=valid and image[axis]==real(0.)
        if not valid:
            wp.atomic_max(status,0,5)
            return
        if wp.static(periodic):
            point=vec(original[i,0],original[i,1],real(0.))
            wrapped=point
            for axis in range(2):
                if periods[axis]:
                    wrapped[axis]=project_mod(point[axis],lo[axis],hi[axis])
            shift=frame.wrapped_translation(point,wrapped,image,lo,hi,periods)
            image=frame.image_shift(point,shift,centre,R,lo,hi,periods)
        n=local(normal,R)
        if wp.static(shape=='polygon'):
            value=morris(q[i],h[i],offsets[i],offsets[i+1],facets,starts,elements,shifts,plan,True,image,n,status)
        elif wp.static(shape=='disc'):
            value=morris(q[i],h[i],offsets[i],offsets[i+1],centres,radii,elements,shifts,True,image,n,status)
        else:
            value=morris(q[i],h[i],offsets[i],offsets[i+1],vertices,elements,shifts,image,n)
        first_moment=world(vec(value[1],value[2],real(0.)),R)
        out[row,0]=packing[0]*bulk[i,mass_column]
        if wp.static(include_occupancy):
            out[row,1]=value[0]
        out[row,wp.static(first_column)]=first_moment[0]
        out[row,wp.static(first_column+1)]=first_moment[1]
        out[row,wp.static(first_column+2)]=value[3]

    return selected_morris


@wp.struct
class EmptyPlan:
    unused: int


def plans(batch, projection):
    ev = batch.evaluator
    precision, kernel, period = ev.precision,ev.kernel,ev.device_search.periodic_images
    shape = 'disc' if ev.is_discs else 'polygon' if ev.boundary_edges else 'triangle'
    if shape=='polygon':
        from ._device_rigid_polygon import polygon_plan, gradient_function, morris_function
        grad_requests = RIGID_GRADIENT_REQUESTS[:2] if projection else RIGID_GRADIENT_REQUESTS
        grad_api, grad_plan = polygon_plan(precision,kernel,ev.device,grad_requests)
        morris_api, morris_plan = polygon_plan(precision,kernel,ev.device,RIGID_MORRIS_REQUESTS[1:])
        grad = gradient_function(precision,kernel,grad_api,not projection)
        profiles = tuple(morris_function(precision,kernel,morris_api,include_occupancy=flag) for flag in (False,True))
    else:
        grad_plan = morris_plan = EmptyPlan()
        if shape=='disc':
            from ._device_rigid_disc import gradient_function,morris_function
            grad = gradient_function(precision,kernel,period,not projection,outside=ev.disc_exterior)
            profiles = tuple(morris_function(precision,kernel,period,include_occupancy=flag,outside=ev.disc_exterior)
                             for flag in (False,True))
        else:
            grad,morris = triangle_terms(precision,kernel,not projection)
            profiles = (morris,triangle_terms(precision,kernel,not projection,True)[1])
    actions = gradient_kernels(precision,shape,grad_api.Plan if shape=='polygon' else EmptyPlan,grad)
    morris_actions = tuple(morris_kernel(precision,shape,period,morris_api.Plan if shape=='polygon' else EmptyPlan,profile,bool(flag))
                           for flag,profile in enumerate(profiles))
    return SimpleNamespace(actions=actions,grad_plan=grad_plan,morris_actions=morris_actions,morris_plan=morris_plan)


def common(batch, plan):
    ev = batch.evaluator
    g = ev.geometry
    return [batch.q,batch.h,batch.offsets,batch.pe,batch.shifts,
            None if ev.is_discs else g.elements,getattr(g,'facets',None),getattr(g,'starts',None),
            getattr(g,'centers',None),getattr(g,'radii',None),plan]


@lru_cache(None)
def sparse_kernels(precision,lanes):
    from ._disc_circle import circle_functions
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    contains = circle_functions(precision).contains_support

    @wp.kernel(enable_backward=False)
    def mark(offsets:wp.array(dtype=int),counts:wp.array(dtype=wp.int64)):
        i=wp.tid()
        counts[i]=wp.int64(0)
        if i+1<offsets.shape[0] and offsets[i]!=offsets[i+1]:
            counts[i]=wp.int64(1)

    @wp.kernel(module='unique',enable_backward=False)
    def mark_cavity(q:wp.array(dtype=vec),h:wp.array(dtype=real),centres:wp.array(dtype=vec),
                    radii:wp.array(dtype=real),offsets:wp.array(dtype=int),counts:wp.array(dtype=wp.int64)):
        i=wp.tid()
        counts[i]=wp.int64(0)
        # Completely solid support and support wholly in fluid both have
        # zero constant kernel gradient and make no projection row.
        if i<q.shape[0] and offsets[i]!=offsets[i+1] and not contains(q[i],centres[0],radii[0],h[i]):
            counts[i]=wp.int64(1)

    @wp.kernel(enable_backward=False)
    def bound(scan:wp.array(dtype=wp.int64),end:wp.array(dtype=int),body:int,capacity:wp.int64,status:wp.array(dtype=int)):
        stop=wp.int64(end[body])+scan[scan.shape[0]-1]
        end[body+1]=end[body]
        if status[0]==0:
            if stop>capacity:
                wp.atomic_max(status,0,3)
            else:
                end[body+1]=int(stop)

    @wp.kernel(module='unique',enable_backward=False)
    def forward(rows:wp.array(dtype=int),coefficients:wp.array(dtype=vec),end:wp.array(dtype=int),body:int,
                controls:wp.array2d(dtype=real),packing:wp.array(dtype=real),quadratic:bool,
                status:wp.array(dtype=int),out:wp.array(dtype=real)):
        slot=end[body]+wp.tid()
        if status[0]==0 and slot<end[body+1]:
            value=vec(controls[body,0],controls[body,1],controls[body,2])
            g=packing[0]*coefficients[slot]
            if quadratic:
                value=wp.cw_mul(value,g)
            out[rows[slot]]+=wp.dot(g,value)

    @wp.kernel(module='unique',enable_backward=False)
    def transpose(rows:wp.array(dtype=int),coefficients:wp.array(dtype=vec),end:wp.array(dtype=int),
                  controls:wp.array(dtype=real),packing:wp.array(dtype=real),status:wp.array(dtype=int),
                  out:wp.array2d(dtype=real)):
        body,lane=wp.tid()
        total,error=vec(real(0.)),vec(real(0.))
        if status[0]==0:
            for slot in range(end[body]+lane,end[body+1],wp.static(lanes)):
                value=(packing[0]*coefficients[slot])*controls[rows[slot]]
                updated=total+value
                for j in range(3):
                    if wp.abs(total[j]) >= wp.abs(value[j]):
                        error[j]+=(total[j]-updated[j])+value[j]
                    else:
                        error[j]+=(value[j]-updated[j])+total[j]
                total=updated
        total+=error
        for axis in range(wp.static(3)):
            if wp.static(lanes==1):
                out[body,axis]=total[axis]
            else:
                reduced=wp.tile_sum(wp.tile(total[axis]))[0]
                if lane==0:
                    out[body,axis]=reduced

    @wp.kernel(enable_backward=False)
    def validate_controls(values:wp.array(dtype=real),packing:wp.array(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if (i==0 and (not wp.isfinite(packing[0]) or packing[0]<real(0.))) or (i<values.shape[0] and not wp.isfinite(values[i])):
            wp.atomic_max(status,0,5)

    return SimpleNamespace(mark=mark,mark_cavity=mark_cavity,bound=bound,forward=forward,transpose=transpose,validate=validate_controls)


class ProjectionRows:
    def __init__(self,owner,capacity):
        self.owner=owner
        self.capacity=capacity
        self.lanes=32 if owner.device.is_cuda else 1
        self.api=sparse_kernels(owner.precision,self.lanes)
        self.rows=wp.empty(capacity,dtype=wp.int32,device=owner.device)
        self.coefficients=wp.empty(capacity,dtype=owner.vec,device=owner.device)
        self.ends=wp.zeros(owner.body_count+1,dtype=wp.int32,device=owner.device)

    @property
    def bytes(self):
        return self.rows.capacity+self.coefficients.capacity+self.ends.capacity

    def begin(self):
        self.ends.zero_()

    def record(self,body,batch,rotation):
        owner=self.owner
        device=owner.device
        adj=batch.neighbors
        term=owner._terms[body]
        if getattr(batch.evaluator,'disc_exterior',False):
            geometry = batch.evaluator.geometry
            wp.launch(self.api.mark_cavity,owner.n+1,[batch.q,batch.h,geometry.centers,geometry.radii,
                      batch.offsets,adj.counts],device=device)
        else:
            wp.launch(self.api.mark,owner.n+1,[batch.offsets,adj.counts],device=device)
        adj.scan.run(adj.counts)
        scan=adj.scan.output
        wp.launch(self.api.bound,1,[scan,self.ends,body,wp.int64(self.capacity),owner.status],device=device)
        if owner.n:
            wp.launch(term.actions.record,owner.n,[*common(batch,term.grad_plan),rotation,
                scan,self.ends,body,owner.status,self.rows,self.coefficients],device=device)

    def apply(self,values,out,packing,status,mode):
        owner=self.owner
        n,b,device=owner.n,owner.body_count,owner.device
        if mode not in ('forward','quadratic','transpose'):
            raise ValueError('framed gradient mode must be forward, quadratic or transpose')
        transpose=mode=='transpose'
        require_array(values,(n,) if transpose else (b,3),owner.real,device,'rigid controls')
        require_array(out,(b,3) if transpose else (n,),owner.real,device,'rigid contraction')
        require_array(packing,(1,),owner.real,device,'packing')
        require_array(status,(1,),wp.int32,device,'rigid contraction status')
        owner._reject_overlap(out,values,packing,status)
        owner._reject_overlap(status,values,packing,out)
        owner._check_snapshot(status)
        flat=values.reshape((values.size,))
        wp.launch(self.api.validate,max(1,values.size),[flat,packing,status],device=device)
        if transpose:
            wp.launch(self.api.transpose,(b,self.lanes),[self.rows,self.coefficients,self.ends,
                values,packing,status,out],device=device,block_dim=self.lanes)
        else:
            out.zero_()
            count=min(self.capacity,n)
            if count:
                for body in range(b):
                    wp.launch(self.api.forward,count,[self.rows,self.coefficients,self.ends,body,
                        values,packing,mode=='quadratic',status,out],device=device)
        return owner._finish(out,status)


def _window(owner,out,packing,status,body,first,columns,inputs):
    if (type(body) is not int or not 0<=body<owner.body_count or type(first) is not int
            or not isinstance(out,wp.array) or out.ndim!=2 or not 0<=first<=owner.n-out.shape[0]):
        raise ValueError('framed moments require a fixed body and in-range query window')
    n=out.shape[0]
    require_array(out,(n,columns),owner.real,owner.device,'framed moment window')
    require_array(packing,(1,),owner.real,owner.device,'packing')
    require_array(status,(1,),wp.int32,owner.device,'framed moment status')
    owner._reject_overlap(out,*inputs,packing,status)
    owner._reject_overlap(status,*inputs,packing,out)
    owner._check_snapshot(status)
    batch=owner._activate(body)
    batch.refresh_status()
    wp.launch(_join_status,1,[batch.status,status],device=owner.device)
    return batch,n


def moments(owner,direction,out,packing,status,body,query_first):
    if owner.projection is not None:
        raise RuntimeError('affine RHS moments require a non-projection framed batch')
    require_array(direction,(2,),owner.real,owner.device,'affine direction')
    batch,n=_window(owner,out,packing,status,body,query_first,6,(direction,))
    term=owner._terms[body]
    if n:
        wp.launch(term.actions.moments,n,[*common(batch,term.grad_plan),batch.evaluator.device_search.frame_rotation,direction,
            packing,query_first,status,out],device=owner.device)
    return owner._finish(out,status)


def morris(owner,out,body,body_ids,normals,source_translation,packing,contact_status,status,query_first,include_occupancy):
    n=owner.n
    require_array(body_ids,(n,),wp.int32,owner.device,'selected body IDs')
    require_array(normals,(n,),owner.vec,owner.device,'world contact normals')
    require_array(source_translation,(n,),owner.vec,owner.device,'world source image translations')
    require_array(contact_status,(1,),wp.int32,owner.device,'live contact status')
    if type(include_occupancy) is not bool:
        raise ValueError('include_occupancy is a static boolean')
    columns=5 if include_occupancy else 4
    batch,count=_window(owner,out,packing,status,body,query_first,columns,(body_ids,normals,source_translation,contact_status))
    wp.launch(_join_status,1,[contact_status,status],device=owner.device)
    term=owner._terms[body]
    search=batch.evaluator.device_search
    mass=owner.requests.index(Request((0,0)))
    if count:
        wp.launch(term.morris_actions[include_occupancy],count,[*common(batch,term.morris_plan),search.frame_rotation,
            owner._inputs[0],search.frame_center,search.qmin,search.qmax,search.periodic,
            query_first,body,owner.body_count,body_ids,normals,source_translation,packing,owner.values,mass,status,out],device=owner.device)
    return owner._finish(out,status)
