"""Direct polygon fifth-power contractions with query-wide winding."""
from functools import lru_cache

import warp as wp

from ._device_polygon import full_moment, kernels
from .contract import Request
from ._polygon_c6_power5 import gradient_edge, hessian_edge, scalar_edge
from ._triangle_power5_terms import functions as powered
from .wp_func import functions


@lru_cache(None)
def actions(precision, kernel, requests, solid, tune_cuda=False, spanning=False, periodic=False):
    tune_c6_scalar = tune_cuda and kernel=='w6'
    result = []
    families = {}
    for i,r in enumerate(requests):
        if r.profile=='kernel_power5':
            families.setdefault((sum(r.alpha),len(r.derivative)),[]).append(i)
    for (degree,order),indices in sorted(families.items()):
        xy = degree==2 and order==0 and requests[indices[0]].alpha==(1,1)
        options = 2 if tune_c6_scalar and (degree==order==0 or degree==1 or xy) else None
        if degree==order==1:
            diagonal = tuple(i for i in indices if requests[i].alpha[requests[i].derivative[0]])
            if diagonal:
                mass = Request((0,0),profile='kernel_power5')
                mass_requests = tuple(mass if i in diagonal else r for i,r in enumerate(requests))
                mass_options = 2 if tune_c6_scalar else None
                result.append(action(precision,kernel,mass_requests,diagonal,solid=='outside',
                                     mass_options,spanning,positive_mass=kernel in ('w2','w4')))
        result.append(action(precision,kernel,requests,tuple(indices),solid=='outside',options,spanning,periodic=periodic))
        if degree==order==1 and periodic and (solid=='outside' or kernel=='cubic'):
            result.append(full_chord_gradient_action(precision,kernel,requests,tuple(indices),spanning,solid=='outside'))
        if degree==order==1 and kernel=='cubic' and precision=='float32':
            from ._polygon_cubic_power5 import weighted_gradient_edge
            edge,eligible=weighted_gradient_edge()
            result.append(exterior_weighted_action(kernel,requests,tuple(indices),solid=='outside',edge,eligible,spanning=spanning))
        if degree==order==1 and periodic and kernel!='cubic' and precision=='float32':
            from ._polygon_weighted_gradient_exterior import weighted_gradient_edge
            edge,eligible=weighted_gradient_edge(kernel)
            result.append(exterior_weighted_action(kernel,requests,tuple(indices),solid=='outside',edge,eligible,
                                                   optimization_level=2 if tune_cuda else None,spanning=spanning))
        if degree==1 and order==2 and precision=='float32':
            from ._polygon_weighted_hessian import weighted_hessian_edge
            edge,eligible=weighted_hessian_edge(kernel,physical_half=periodic and kernel!='cubic')
            result.append(exterior_weighted_action(kernel,requests,tuple(indices),solid=='outside',edge,eligible,
                                                   optimization_level=2 if tune_cuda else None,spanning=spanning))
    return tuple(result)


def full_chord_gradient_action(precision,kernel,requests,columns,spanning,outside):
    from ._polygon_weighted_gradient import full_chord_gradient, period_cubic_gradient

    api=functions(precision)
    real,vec=api.real,api.vec
    polygon=kernels(precision)
    winding,periodic_winding=polygon.image_winding,polygon.periodic_winding
    edge=period_cubic_gradient(precision) if kernel=='cubic' else full_chord_gradient(precision,kernel)
    power=api.power
    selected=tuple(requests[i] for i in columns)
    axes=tuple((0 if r.alpha[0] else 2)+r.derivative[0] for r in selected)
    full=tuple(full_moment(r,kernel) for r in selected)
    Tensor=wp.types.vector(4,real)

    @wp.kernel(module='unique',enable_backward=False,module_options={'fuse_fp':False,'optimization_level':2})
    def integrate(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                  starts:wp.array(dtype=int),offsets:wp.array(dtype=int),edges:wp.array(dtype=int),
                  shifts:wp.array(dtype=vec),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                  cut:wp.array(dtype=vec)):
        i=wp.tid()
        if status[0]!=0 or offsets[i]==offsets[i+1]:
            return
        if wp.static(spanning):
            occupied=periodic_winding(q[i],facets,cut)
        else:
            occupied=winding(q[i],facets,cut)
        if wp.static(kernel=='cubic'):
            if occupied!=real(0) and occupied!=real(1):
                return
            if wp.static(not outside):
                if occupied==real(1):
                    return
        elif occupied!=real(1):
            return
        orientation=real(2)*occupied-real(1)
        scale=power(h[i],wp.static(selected[0].scale))
        total,residual=Tensor(),Tensor()
        clipped=bool(False)
        for k in range(offsets[i],offsets[i+1]):
            row=edges[k]
            for face in range(starts[row],starts[row+1]):
                if wp.static(kernel=='cubic'):
                    edge_value,valid,live=edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1],scale,orientation)
                else:
                    edge_value,valid,live=edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1],scale)
                if not valid:
                    return
                clipped=clipped or live
                increment=edge_value-residual
                updated=total+increment
                residual=(updated-total)-increment
                total=updated
        if clipped:
            for c in range(wp.static(len(columns))):
                value=total[wp.static(axes[c])]
                if wp.static(kernel=='cubic' and outside):
                    if occupied==real(0):
                        value=real(wp.static(full[c]))*scale-value
                out[i,wp.static(columns[c])]=value

    return integrate


def exterior_weighted_action(kernel,requests,columns,outside,edge,eligible,optimization_level=None,spanning=False):
    real,vec=wp.float32,wp.vec3
    polygon=kernels('float32')
    winding,periodic_winding=polygon.image_winding,polygon.periodic_winding
    power=functions('float32').power
    selected=tuple(requests[i] for i in columns)
    axis_count=len(selected[0].derivative)+1
    axes=tuple((0 if r.alpha[0] else axis_count)+sum(r.derivative) for r in selected)
    full=tuple(full_moment(r,kernel) for r in selected)
    Vector=wp.types.vector(2*axis_count,wp.float32)
    options={'fuse_fp':False}
    if optimization_level is not None:
        options['optimization_level']=optimization_level

    @wp.kernel(module='unique',enable_backward=False,module_options=options)
    def compact(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                starts:wp.array(dtype=int),offsets:wp.array(dtype=int),edges:wp.array(dtype=int),
                shifts:wp.array(dtype=vec),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                cut:wp.array(dtype=vec)):
        i=wp.tid()
        if status[0]!=0 or offsets[i]==offsets[i+1]:
            return
        needs_exterior_chart=bool(False)
        for k in range(offsets[i],offsets[i+1]):
            row=edges[k]
            for face in range(starts[row],starts[row+1]):
                valid,use_chart=eligible(q[i]-shifts[k],h[i],facets[face,0],facets[face,1])
                if not valid:
                    return
                needs_exterior_chart=needs_exterior_chart or use_chart
        if not needs_exterior_chart:
            return
        if wp.static(spanning):
            occupied=periodic_winding(q[i],facets,cut)
        else:
            occupied=winding(q[i],facets,cut)
        if occupied!=real(0):
            return
        scale=power(h[i],wp.static(selected[0].scale))
        total,residual=Vector(),Vector()
        for k in range(offsets[i],offsets[i+1]):
            row=edges[k]
            for face in range(starts[row],starts[row+1]):
                increment=edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1],scale)-residual
                updated=total+increment
                residual=(updated-total)-increment
                total=updated
        for iout in range(wp.static(len(columns))):
            value=total[wp.static(axes[iout])]
            if wp.static(outside):
                value=real(wp.static(full[iout]))*scale-value
            out[i,wp.static(columns[iout])]=value
    return compact


def action(precision,kernel,requests,columns,outside,optimization_level,spanning,positive_mass=False,periodic=False):
    api = functions(precision)
    real,vec,power = api.real,api.vec,api.power
    polygon = kernels(precision)
    winding, periodic_winding = polygon.image_winding, polygon.periodic_winding
    component = tuple(requests[i] for i in columns)
    full = tuple(full_moment(r,kernel) for r in component)
    scale = component[0].scale
    count = len(columns)
    Result = wp.types.vector(count,real)
    weighted = bool(sum(component[0].alpha))
    weighted_xy = component[0].alpha==(1,1) and not component[0].derivative
    weighted_first = weighted and not component[0].derivative and not weighted_xy
    weighted_gradient = weighted and len(component[0].derivative)==1
    conditioned_scalar = (kernel == 'w6' or positive_mass) and not component[0].derivative and not weighted_first and not weighted_xy
    c6_gradient = kernel == 'w6' and len(component[0].derivative)==1 and not weighted
    conditioned_hessian = (not weighted and len(component[0].derivative)==2 and
                           (kernel=='w6' or kernel=='w4' and precision=='float32' and
                            any(r.profile=='kernel_power5' and any(r.alpha) for r in requests)))
    conditioned_weighted_hessian = periodic and weighted and len(component[0].derivative)==2
    if weighted_xy:
        from ._polygon_weighted_gradient import edge_function
        weighted_trace = edge_function(precision,kernel,mass_tail=True)
        axes = (1,)*count
    elif weighted_gradient:
        from ._polygon_weighted_gradient import edge_function
        weighted_trace = edge_function(precision,kernel)
        axes = tuple((0 if r.alpha[0] else 2)+r.derivative[0] for r in component)
    elif conditioned_weighted_hessian:
        edge = hessian_edge(precision,kernel,first_weight=True)
        axes = tuple((0 if r.alpha[0] else 3)+sum(r.derivative) for r in component)
    elif weighted_first:
        from ._polygon_first_moment import first_edge
        edge = first_edge(precision,kernel,power=5,
                          knot_tail=spanning and kernel=='cubic' and precision=='float32')
        axes = tuple(0 if r.alpha[0] else 1 for r in component)
    elif c6_gradient:
        edge = gradient_edge(precision)
        axes = tuple(r.derivative[0] for r in component)
    elif conditioned_scalar:
        edge = scalar_edge(precision,kernel)
    elif conditioned_hessian:
        edge = hessian_edge(precision,kernel)
        axes = tuple(sum(r.derivative) for r in component)
    else:
        edge = powered(precision,component,kernel,compact_edge=True,local_output=True).element
    include_winding = any(full) and not weighted_gradient

    module_options = {'fuse_fp':False}
    if optimization_level is not None:
        module_options['optimization_level'] = optimization_level

    @wp.kernel(module='unique',enable_backward=False,module_options=module_options)
    def integrate(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                  starts:wp.array(dtype=int),offsets:wp.array(dtype=int),edges:wp.array(dtype=int),
                  shifts:wp.array(dtype=vec),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                  cut:wp.array(dtype=vec)):
        i = wp.tid()
        if status[0] != 0:
            return
        total,residual = Result(),Result()
        length = power(h[i],wp.static(scale))
        if wp.static(include_winding):
            if wp.static(spanning):
                occupancy = periodic_winding(q[i],facets,cut)
            else:
                occupancy = winding(q[i],facets,cut)
            if occupancy < real(0) or occupancy > real(1):
                wp.atomic_max(status,0,4)
            if wp.static(conditioned_scalar and outside):
                occupancy = real(1)-occupancy
            if wp.static(conditioned_scalar or weighted_gradient):
                occupancy *= length
            for c in range(wp.static(count)):
                total[wp.static(c)] = occupancy*real(wp.static(full[c]))
        for k in range(offsets[i],offsets[i+1]):
            row = edges[k]
            if wp.static(weighted_gradient or weighted_xy):
                values = Result()
                for face in range(starts[row],starts[row+1]):
                    query = q[i]-shifts[k]
                    a,b = facets[face,0],facets[face,1]
                    side = weighted_trace(query,h[i],a,b,length)
                    for c in range(wp.static(count)):
                        values[wp.static(c)] += side[wp.static(axes[c])]
            elif wp.static(c6_gradient or conditioned_hessian or weighted_first or conditioned_weighted_hessian):
                values = Result()
                for face in range(starts[row],starts[row+1]):
                    if wp.static(conditioned_hessian or weighted_first or conditioned_weighted_hessian):
                        side = edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1],length)
                    else:
                        side = edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1])
                    for c in range(wp.static(count)):
                        values[wp.static(c)] += side[wp.static(axes[c])]
            elif wp.static(conditioned_scalar):
                mass = real(0)
                for face in range(starts[row],starts[row+1]):
                    mass += edge(q[i]-shifts[k],h[i],facets[face,0],facets[face,1],length)
                if wp.static(outside):
                    mass = -mass
                values = Result()
                for c in range(wp.static(count)):
                    values[wp.static(c)] = mass
            else:
                values = edge(q[i]-shifts[k],h[i],facets,starts[row],starts[row+1],out,i)
            for c in range(wp.static(count)):
                term = values[wp.static(c)]-residual[wp.static(c)]
                updated = total[wp.static(c)]+term
                residual[wp.static(c)] = (updated-total[wp.static(c)])-term
                total[wp.static(c)] = updated
        for c in range(wp.static(count)):
            value = total[wp.static(c)]
            if wp.static(outside and not conditioned_scalar):
                if wp.static(weighted_gradient):
                    value = -value
                else:
                    value = real(wp.static(full[c]))-value
            if wp.static(not (conditioned_scalar or conditioned_hessian or weighted_first or weighted_gradient or weighted_xy or conditioned_weighted_hessian)):
                value *= length
            if wp.static(weighted_gradient):
                if wp.static(axes[c] in (0,3)):
                    # The previous scalar stage wrote this diagonal's mass
                    # into the actual result column, in physical units.
                    value += out[i,wp.static(columns[c])]
            out[i,wp.static(columns[c])] = value

    return integrate


@lru_cache(None)
def ordinary_edge_coordinates(real, vec, fma):
    @wp.func
    def coordinates(query:vec,h:real,a:vec,b:vec):
        p,r = (a-query)/h,(b-query)/h
        tangent = wp.normalize(b-a)
        foot = p
        if wp.dot(r,r)<wp.dot(p,p):
            foot = r
        return p,r,tangent,fma(tangent[1],foot[0],-tangent[0]*foot[1])

    return coordinates


def ordinary_action(precision,kernel,requests,columns,solid,api,planned_slots,trace_slots,mass_slot,spanning,indexed=False):
    """Contract only the ordinary columns into the joint query result."""
    real,vec,power = api.real,api.vec,api.power
    Plan,integrate,Values,fma = api.Plan,api.direct_edge,api.direct_values,api.multiply_add
    coordinates = ordinary_edge_coordinates(real,vec,fma)
    polygon = kernels(precision)
    winding, periodic_winding = polygon.image_winding, polygon.periodic_winding
    count = len(columns)
    selected = tuple(requests[i] for i in columns)
    full = tuple(full_moment(r,kernel) for r in selected)
    scales = tuple(r.scale for r in selected)
    outside = solid == 'outside'
    first_moments = tuple((slot,0 if selected[slot].alpha[0] else 1)
                          for slot in trace_slots if not selected[slot].derivative)
    if first_moments:
        from ._polygon_first_moment import first_edge
        first_trace = first_edge(precision,kernel)
    hessians = tuple((slot,3*sum(selected[slot].derivative)) for slot in trace_slots
                     if len(selected[slot].derivative)==2)
    if hessians:
        from ._polygon_boundary_hessian import trace_function
        hessian_trace = trace_function(precision,kernel)
    gradient_slots = tuple(slot for slot in trace_slots if len(selected[slot].derivative)==1)
    gradients = ()
    if gradient_slots:
        from ._polygon_c6_derivatives import functions as c6_traces
        basis = tuple(sorted({selected[i].alpha for i in gradient_slots},key=lambda a:(sum(a),a)))
        gradient_trace = c6_traces(basis,False).edge
        gradients = tuple((slot,2*basis.index(selected[slot].alpha)+selected[slot].derivative[0])
                          for slot in gradient_slots)
    needs_mass = tuple(i in gradient_slots and bool(r.alpha[r.derivative[0]]) for i,r in enumerate(selected))
    contract_count = max(planned_slots,default=-1)+1

    @wp.func
    def coverage(point:vec,facets:wp.array2d(dtype=vec),cut:wp.array(dtype=vec),status:wp.array(dtype=int)):
        occupied = real(0)
        if wp.static(any(full)):
            if wp.static(spanning):
                occupied = periodic_winding(point,facets,cut)
            else:
                occupied = winding(point,facets,cut)
            if occupied < real(0) or occupied > real(1):
                wp.atomic_max(status,0,4)
        return occupied

    @wp.kernel(module='unique',enable_backward=False,module_options={'fuse_fp':False})
    def accumulate(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                   starts:wp.array(dtype=int),offsets:wp.array(dtype=int),elements:wp.array(dtype=int),
                   shifts:wp.array(dtype=vec),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                   plan:Plan,cut:wp.array(dtype=vec),pair_queries:wp.array(dtype=int)):
        i = wp.tid()
        if status[0] != 0:
            return
        if wp.static(indexed):
            # Only the first live CSR pair owns this query. Many queries can
            # share an edge, and each query still has exactly one writer.
            if i >= offsets[q.shape[0]]:
                return
            row = pair_queries[i]
            if i != offsets[row]:
                return
            i = row
        total, residual = Values(), Values()
        for pair in range(offsets[i],offsets[i+1]):
            element = elements[pair]
            query = q[i]-shifts[pair]
            for side in range(starts[element],starts[element+1]):
                p,r,tangent,height = coordinates(query,h[i],facets[side,0],facets[side,1])
                if wp.static(bool(planned_slots)):
                    total,residual = integrate(p,r,tangent,plan,real(0),total,residual,wp.static(contract_count),height)
                if wp.static(bool(first_moments)):
                    response_first = first_trace(query,h[i],facets[side,0],facets[side,1])
                    for row in range(wp.static(len(first_moments))):
                        slot = wp.static(first_moments[row][0])
                        term = response_first[wp.static(first_moments[row][1])]-residual[slot]
                        updated = total[slot]+term
                        residual[slot] = (updated-total[slot])-term
                        total[slot] = updated
                if wp.static(bool(hessians)):
                    response_hessian = hessian_trace(p,r,tangent,height)
                    for row in range(wp.static(len(hessians))):
                        slot = wp.static(hessians[row][0])
                        term = response_hessian[wp.static(hessians[row][1])]-residual[slot]
                        updated = total[slot]+term
                        residual[slot] = (updated-total[slot])-term
                        total[slot] = updated
                if wp.static(bool(gradients)):
                    response_gradient = gradient_trace(p,r,tangent,height)
                    for row in range(wp.static(len(gradients))):
                        slot = wp.static(gradients[row][0])
                        term = response_gradient[wp.static(gradients[row][1])]-residual[slot]
                        updated = total[slot]+term
                        residual[slot] = (updated-total[slot])-term
                        total[slot] = updated
        occupied = coverage(q[i],facets,cut,status)
        for c in range(wp.static(count)):
            correction = total[wp.static(c)]
            if wp.static(needs_mass[c]):
                correction += total[wp.static(mass_slot)]
            value = occupied*real(wp.static(full[c]))+correction
            if wp.static(outside):
                value = (real(1)-occupied)*real(wp.static(full[c]))-correction
            out[i,wp.static(columns[c])] = value*power(h[i],wp.static(scales[c]))

    if not indexed:
        return accumulate

    @wp.kernel(module='unique',enable_backward=False,module_options={'fuse_fp':False})
    def fill_empty(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                   offsets:wp.array(dtype=int),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                   cut:wp.array(dtype=vec)):
        i = wp.tid()
        if status[0] != 0 or offsets[i] != offsets[i+1]:
            return
        occupied = coverage(q[i],facets,cut,status)
        if wp.static(outside):
            occupied = real(1)-occupied
        for c in range(wp.static(count)):
            out[i,wp.static(columns[c])] = occupied*real(wp.static(full[c]))*power(h[i],wp.static(scales[c]))

    return fill_empty,accumulate
