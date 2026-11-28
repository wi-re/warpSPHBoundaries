"""Physical rigid gradient contractions on resident triangle interactions."""
from functools import lru_cache
import operator
from types import SimpleNamespace

import warp as wp

from .device_buffers import reject_output_overlap, require_array


@lru_cache(None)
def kernels(precision, kernel, lanes):
    from ._triangle_direct import metadata, primitives

    types = metadata(precision)
    real, vec = types.real, types.vec
    v2 = wp.vec2 if precision == 'float32' else wp.vec2d
    api, _, radial, normalization = primitives(precision, kernel)

    @wp.kernel(module='unique', enable_backward=False)
    def guard(owners: wp.array(dtype=int), centres: wp.array2d(dtype=real),
              control: wp.array(dtype=real), packing: wp.array(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        if i == 0 and (not wp.isfinite(packing[0]) or packing[0] < real(0.)):
            wp.atomic_max(status, 0, 5)
        if i < owners.shape[0]:
            if owners[i] < 0 or owners[i] >= centres.shape[0] or (i > 0 and owners[i] < owners[i-1]):
                wp.atomic_max(status, 0, 5)
        if i < centres.shape[0] and (not wp.isfinite(centres[i,0]) or not wp.isfinite(centres[i,1])):
            wp.atomic_max(status, 0, 5)
        if i < control.shape[0] and not wp.isfinite(control[i]):
            wp.atomic_max(status, 0, 5)

    @wp.func
    def source(i: int, slot: int, vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec),
               elements: wp.array(dtype=int), shifts: wp.array(dtype=vec)):
        e = elements[slot]
        a = v2(vertices[e,0,0], vertices[e,0,1])
        b = v2(vertices[e,1,0], vertices[e,1,1])
        c = v2(vertices[e,2,0], vertices[e,2,1])
        x = v2(q[i][0]-shifts[slot][0], q[i][1]-shifts[slot][1])
        return a, b, c, x

    @wp.func
    def with_moment(term: v2, x: v2, centres: wp.array2d(dtype=real), body: int):
        # The solid-point displacement is parallel to the radial kernel
        # gradient. The torque uses only the query's source-image lever.
        rx, ry = x[0]-centres[body,0], x[1]-centres[body,1]
        return vec(term[0], term[1], rx*term[1]-ry*term[0])

    @wp.func
    def body_start(first: int, last: int, body: int, elements: wp.array(dtype=int), owners: wp.array(dtype=int)):
        while first < last:
            mid = first+(last-first)//2
            if owners[elements[mid]] < body:
                first = mid+1
            else:
                last = mid
        return first

    @wp.func
    def body_gradient(i: int, first: int, last: int, body: int, vertices: wp.array3d(dtype=real),
                      q: wp.array(dtype=vec), h: wp.array(dtype=real), elements: wp.array(dtype=int),
                      shifts: wp.array(dtype=vec), owners: wp.array(dtype=int), centres: wp.array2d(dtype=real)):
        gradient = vec(real(0.))
        while first < last and owners[elements[first]] == body:
            a, b, c, x = source(i,first,vertices,q,elements,shifts)
            term = api.gradient(a,b,c,x,h[i],radial,normalization)
            gradient += with_moment(term,x,centres,body)
            first += 1
        return gradient, first

    @wp.kernel(module='unique', enable_backward=False)
    def forward(vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec), h: wp.array(dtype=real),
                offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                owners: wp.array(dtype=int), centres: wp.array2d(dtype=real), packing: wp.array(dtype=real),
                field: wp.array2d(dtype=real), quadratic: bool, status: wp.array(dtype=int), out: wp.array(dtype=real)):
        i = wp.tid()
        total = real(0.)
        if status[0] == 0:
            first, last = int(offsets[i]), int(offsets[i+1])
            while first < last:
                body = owners[elements[first]]
                g, first = body_gradient(i,first,last,body,vertices,q,h,elements,shifts,owners,centres)
                g *= packing[0]
                value = vec(field[body,0],field[body,1],field[body,2])
                if quadratic:
                    value = wp.cw_mul(value,g)
                total += wp.dot(g,value)
        out[i] = total

    @wp.kernel(module='unique', enable_backward=False)
    def transpose(vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec), h: wp.array(dtype=real),
                  offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                  owners: wp.array(dtype=int), centres: wp.array2d(dtype=real), packing: wp.array(dtype=real),
                  query_weight: wp.array(dtype=real), status: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        body, lane = wp.tid()
        total, correction = vec(real(0.)), vec(real(0.))
        if status[0] == 0:
            for i in range(lane, q.shape[0], wp.static(lanes)):
                if query_weight[i] == real(0.):
                    continue
                lo = body_start(offsets[i],offsets[i+1],body,elements,owners)
                if lo < offsets[i+1] and owners[elements[lo]] == body:
                    g, _ = body_gradient(i,lo,offsets[i+1],body,vertices,q,h,elements,shifts,owners,centres)
                    value = (packing[0]*g)*query_weight[i]
                    for axis in range(3):
                        updated = total[axis]+value[axis]
                        if wp.abs(total[axis]) >= wp.abs(value[axis]):
                            correction[axis] += (total[axis]-updated)+value[axis]
                        else:
                            correction[axis] += (value[axis]-updated)+total[axis]
                        total[axis] = updated
        total += correction
        for axis in range(wp.static(3)):
            if wp.static(lanes == 1):
                out[body,axis] = total[axis]
            else:
                reduced = wp.tile_sum(wp.tile(total[axis]))[0]
                if lane == 0:
                    out[body,axis] = reduced

    @wp.kernel(module='unique', enable_backward=False)
    def moments(vertices: wp.array3d(dtype=real), q: wp.array(dtype=vec), h: wp.array(dtype=real),
                offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                owners: wp.array(dtype=int), centres: wp.array2d(dtype=real), packing: wp.array(dtype=real),
                direction: wp.array(dtype=real), body: int, query_first: int, status: wp.array(dtype=int),
                out: wp.array2d(dtype=real)):
        row = wp.tid()
        i = query_first+row
        gradient, affine = vec(real(0.)), vec(real(0.))
        if status[0] == 0:
            stop = offsets[i+1]
            slot = body_start(offsets[i],stop,body,elements,owners)
            direction_value = v2(direction[0], direction[1])
            weight = packing[0]
            while slot < stop and owners[elements[slot]] == body:
                a, b, c, x = source(i,slot,vertices,q,elements,shifts)
                g, hydro = api.pressure_terms(a,b,c,x,h[i],direction_value,radial,normalization)
                gradient += with_moment(weight*g,x,centres,body)
                affine += with_moment(weight*hydro,x,centres,body)
                slot += 1
        for axis in range(wp.static(3)):
            out[row,axis] = gradient[axis]
            out[row,axis+3] = affine[axis]

    @wp.kernel(module='unique', enable_backward=False)
    def finite(out: wp.array(dtype=real), status: wp.array(dtype=int)):
        if not wp.isfinite(out[wp.tid()]):
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(out: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] != 0:
            out[wp.tid()] = real(wp.nan)

    return SimpleNamespace(guard=guard,source=source,forward=forward,transpose=transpose,moments=moments,finite=finite,gate=gate)


def body_layout(batch, element_body_ids, centres, packing, status):
    ev = batch.evaluator
    geometry, search = ev.geometry, ev.device_search
    if (geometry.dimension != 2 or ev.boundary_edges or ev.is_discs or search.framed
            or getattr(geometry, 'periodic_seams', None) is not None or ev.kernel not in ('w2','w4','w6')):
        raise NotImplementedError('rigid gradient contractions currently require world-space Wendland triangle areas')
    real, device = ev.api.real, ev.device
    if not isinstance(centres,wp.array) or centres.ndim != 2 or not centres.shape[0]:
        raise ValueError('rigid gradient requires at least one body centre')
    b = centres.shape[0]
    require_array(centres,(b,2),real,device,'world body centres')
    require_array(element_body_ids,(geometry.element_count,),wp.int32,device,'element body IDs')
    require_array(packing,(1,),real,device,'packing')
    require_array(status,(1,),wp.int32,device,'rigid gradient status')
    return real, device, b


def prepare_action(batch, values, out, element_body_ids, centres, packing, status):
    ev = batch.evaluator
    geometry, search, device = ev.geometry, ev.device_search, ev.device
    inputs = (element_body_ids,centres,packing,values)
    owners = (batch,ev,batch.neighbors,geometry,search)
    reject_output_overlap(out,owners,(*inputs,status))
    reject_output_overlap(status,owners,(*inputs,out))
    search.validate_bindings()
    wp.copy(status,batch.neighbors.status)
    batch.refresh_status(status)
    lanes = 32 if device.is_cuda else 1
    api = kernels(ev.precision,ev.kernel,lanes)
    controls = values.reshape((values.size,))
    wp.launch(api.guard,max(geometry.element_count,centres.shape[0],values.size),
              [element_body_ids,centres,controls,packing,status],device=device)
    common = [geometry.elements,batch.q,batch.h,batch.offsets,batch.pe,batch.shifts,
              element_body_ids,centres,packing,values]
    return api, lanes, common


def finish_action(api, out, status, device):
    if out.size:
        flat = out.reshape((out.size,))
        wp.launch(api.finite,out.size,[flat,status],device=device)
        wp.launch(api.gate,out.size,[flat,status],device=device)
    return out


def launch(batch, values, out, element_body_ids, centres, packing, status, mode):
    real, device, b = body_layout(batch,element_body_ids,centres,packing,status)
    if mode not in ('forward','quadratic','transpose'):
        raise ValueError('rigid gradient mode must be forward, quadratic or transpose')
    n = batch.query_count
    is_transpose = mode == 'transpose'
    require_array(values,(n,) if is_transpose else (b,3),real,device,'rigid gradient input')
    require_array(out,(b,3) if is_transpose else (n,),real,device,'rigid gradient output')
    api, lanes, common = prepare_action(batch,values,out,element_body_ids,centres,packing,status)
    if is_transpose:
        wp.launch(api.transpose,(b,lanes),common+[status,out],device=device,block_dim=lanes)
    elif n:
        wp.launch(api.forward,n,common+[mode == 'quadratic',status,out],device=device)
    return finish_action(api,out,status,device)


def launch_moments(batch, direction, out, element_body_ids, centres, packing, status, body, query_first):
    real, device, b = body_layout(batch,element_body_ids,centres,packing,status)
    if isinstance(body,bool) or isinstance(query_first,bool):
        raise ValueError('body ID and query offset require integer metadata')
    body, query_first = operator.index(body), operator.index(query_first)
    if not isinstance(out,wp.array) or not 0 <= query_first <= batch.query_count or not 0 <= body < b:
        raise ValueError('rigid moments require a caller-owned window and valid body/query index')
    count = out.shape[0]
    if query_first+count > batch.query_count:
        raise ValueError('rigid moments window exceeds the prepared batch')
    require_array(direction,(2,),real,device,'affine gradient direction')
    require_array(out,(count,6),real,device,'rigid moments output')
    api, _, common = prepare_action(batch,direction,out,element_body_ids,centres,packing,status)
    if count:
        wp.launch(api.moments,count,common+[body,query_first,status,out],device=device)
    return finish_action(api,out,status,device)
