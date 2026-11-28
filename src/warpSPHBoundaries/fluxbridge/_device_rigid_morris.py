"""Morris profile contractions for the selected rigid body and source image."""
from functools import lru_cache
import operator

import warp as wp

from .device_buffers import reject_output_overlap, require_array


@wp.kernel(enable_backward=False)
def guard_owners(owners: wp.array(dtype=int),status: wp.array(dtype=int)):
    if owners[wp.tid()] < 0:
        wp.atomic_max(status,0,5)


@lru_cache(None)
def moments_kernel(precision,kernel,periodic):
    from warpSPHCore.math.wp_distance import project_mod
    from ._device_rigid_gradient import kernels
    from ._resident_search import frame_kernels
    from ._triangle_direct import metadata, primitives
    from ._triangle_morris_local import functions

    types = metadata(precision)
    real, vec = types.real, types.vec
    v2 = wp.vec2 if precision == 'float32' else wp.vec2d
    source = kernels(precision,kernel,1).source
    wrap = frame_kernels(precision,2,periodic).wrapped_translation
    api, _, radial, normalization = primitives(precision,kernel)
    occupancy = api.integral
    morris = functions(precision,{'w2':4,'w4':6,'w6':8}[kernel]).contractions

    @wp.kernel(module='unique',enable_backward=False)
    def moments(vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec), h: wp.array(dtype=real),
                offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                owners: wp.array(dtype=int), selected: wp.array(dtype=int), normal: wp.array(dtype=vec),
                original: wp.array(dtype=vec), translation: wp.array(dtype=vec),
                lo: wp.array(dtype=real), hi: wp.array(dtype=real), axes: wp.array(dtype=bool),
                packing: wp.array(dtype=real), first: int, status: wp.array(dtype=int),out: wp.array2d(dtype=real)):
        row = wp.tid()
        i = first+row
        total, selected_occupancy = real(0.), real(0.)
        geometric, error = vec(real(0.)), vec(real(0.))
        if status[0] == 0:
            body = selected[i]
            position = original[i]
            image = translation[i]
            valid_image = wp.isfinite(image) and image[2] == real(0.)
            for axis in range(2):
                if wp.static(periodic):
                    if axes[axis]:
                        period = hi[axis]-lo[axis]
                        valid_image = valid_image and image[axis] == wp.round(image[axis]/period)*period
                    else:
                        valid_image = valid_image and image[axis] == real(0.)
                else:
                    valid_image = valid_image and image[axis] == real(0.)
            if wp.static(periodic):
                image = wrap(position,q[i],image,lo,hi,axes)
                for axis in range(2):
                    if axes[axis]:
                        position[axis] = project_mod(position[axis],lo[axis],hi[axis])
            g = normal[i]
            if (body < -1 or not wp.isfinite(packing[0]) or packing[0] < real(0.)
                    or position[0] != q[i][0] or position[1] != q[i][1] or position[2] != real(0.)
                    or (body >= 0 and (not valid_image or not wp.isfinite(image)
                                      or not wp.isfinite(g) or g[2] != real(0.)
                                      or wp.abs(wp.dot(g,g)-real(1.)) > real(1.e-5)))):
                wp.atomic_max(status,0,5)
            else:
                for slot in range(offsets[i],offsets[i+1]):
                    a,b,c,x = source(i,slot,vertices,q,elements,shifts)
                    measure = wp.max(real(0.),occupancy(a,b,c,x,h[i],radial,normalization))
                    total += packing[0]*measure
                    if body >= 0 and owners[elements[slot]] == body and shifts[slot] == image:
                        selected_occupancy += measure
                        term = morris(a,b,c,x,h[i],v2(g[0],g[1]),normalization)
                        for axis in range(3):
                            updated = geometric[axis]+term[axis]
                            if wp.abs(geometric[axis]) >= wp.abs(term[axis]):
                                error[axis] += (geometric[axis]-updated)+term[axis]
                            else:
                                error[axis] += (term[axis]-updated)+geometric[axis]
                            geometric[axis] = updated
        out[row,0] = total
        out[row,1] = selected_occupancy
        for axis in range(3):
            out[row,axis+2] = geometric[axis]+error[axis]

    return moments


def launch(batch, out, element_body_ids, body_ids, normals, original_positions, source_translation,
           packing, contact_status, status, query_first):
    from ._device_rigid_gradient import finish_action, kernels
    from ._resident_search import _join_status

    ev = batch.evaluator
    geometry, search = ev.geometry, ev.device_search
    if (geometry.dimension != 2 or ev.boundary_edges or ev.is_discs or search.framed
            or getattr(geometry,'periodic_seams',None) is not None or ev.kernel not in ('w2','w4','w6')):
        raise NotImplementedError('rigid Morris moments currently require world-space Wendland triangle areas')
    real, vec, device = ev.api.real, ev.api.vec, ev.device
    n = batch.query_count
    if isinstance(query_first,bool) or not isinstance(out,wp.array) or out.ndim != 2:
        raise ValueError('rigid Morris moments require a caller-owned row window and integer query offset')
    first = operator.index(query_first)
    count = out.shape[0]
    if not 0 <= first <= n-count:
        raise ValueError('rigid Morris moment window exceeds the prepared batch')
    require_array(element_body_ids,(geometry.element_count,),wp.int32,device,'element body IDs')
    require_array(body_ids,(n,),wp.int32,device,'selected body IDs')
    require_array(normals,(n,),vec,device,'selected wall normals')
    require_array(original_positions,(n,),vec,device,'original query positions')
    require_array(source_translation,(n,),vec,device,'selected source translations')
    require_array(packing,(1,),real,device,'packing')
    require_array(contact_status,(1,),wp.int32,device,'contact status')
    require_array(status,(1,),wp.int32,device,'rigid Morris moments status')
    require_array(out,(count,5),real,device,'rigid Morris moment window')
    retained = (batch,ev,batch.neighbors,geometry,search)
    inputs = (element_body_ids,body_ids,normals,original_positions,source_translation,packing,contact_status)
    reject_output_overlap(out,retained,(*inputs,status))
    reject_output_overlap(status,retained,(*inputs,out))
    search.validate_bindings()
    wp.copy(status,batch.neighbors.status)
    batch.refresh_status(status)
    wp.launch(_join_status,1,[contact_status,status],device=device)
    if element_body_ids.size:
        wp.launch(guard_owners,element_body_ids.size,[element_body_ids,status],device=device)
    if count:
        wp.launch(moments_kernel(ev.precision,ev.kernel,search.periodic_images),count,[
            geometry.elements,batch.q,batch.h,batch.offsets,batch.pe,batch.shifts,
            element_body_ids,body_ids,normals,original_positions,source_translation,
            search.qmin,search.qmax,search.periodic,packing,first,status,out],device=device)
    return finish_action(kernels(ev.precision,ev.kernel,1),out,status,device)
