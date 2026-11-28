"""Contract one physical polynomial after domain-wide polygon winding."""
from copy import copy
from math import comb
from types import SimpleNamespace

import warp as wp

from .contract import Request
from ._device_differential import initialize_results, transpose_inputs, transpose_kernels
from ._device_lifetime import result_status
from ._device_polygon import full_moment, kernels
from .device_buffers import reject_output_overlap, require_array
from .evaluate import Batch, _join_status
from ._scratch import ScratchEvaluator


def reduction(owner, transpose=False, transpose_api=None, load_slots=None, accumulate=False):
    ev = owner.evaluator
    api = ev.api
    real, vec = api.real, api.vec
    Plan, power, multiply_add = api.Plan, api.power, api.multiply_add
    direct_edge, raw_vector = api.direct_edge, api.direct_values
    polygon = kernels(ev.precision)
    winding,periodic_winding = polygon.winding,polygon.periodic_winding
    periodic = ev.device_search.periodic_images
    spanning = ev.device_search.spanning_polygon
    affine = owner.field.degree == 1
    image_affine = affine and periodic and not spanning
    higher = owner.field.degree > 1
    image_higher = higher and periodic and not spanning
    alphas = len(owner.alphas)
    request_count = len(ev.requests)
    higher_trace = ev.polygon_polynomial_trace
    moment_vector = wp.types.vector(length=request_count,dtype=real) if higher_trace else raw_vector
    jets = len(owner.derivatives)
    load_slots = tuple(range(jets)) if load_slots is None else load_slots
    jet_vector = wp.types.vector(length=jets,dtype=real)
    differential, with_hessian = owner.differential, owner.hessian
    vector = owner.field.shape == (2,) and 2 in load_slots
    outside = ev.geometry.solid == 'outside'
    full = tuple(full_moment(request, ev.kernel) for request in ev.requests)
    scales = tuple(r.scale for r in ev.requests)
    boundary_trace = ev.polygon_hessian_trace
    ordinary_count = sum(len(r.derivative) < 2 for r in ev.requests) if boundary_trace else request_count
    trace_slots = tuple(3*sum(r.derivative)+i % alphas for i, r in enumerate(ev.requests))
    if boundary_trace:
        from ._polygon_boundary_hessian import trace_function
        trace = trace_function(ev.precision, ev.kernel,
                               interval_outer=image_affine and ev.kernel == 'cubic')
    # Coefficients of the exact translation F(q+r) = Σβ Fqβ r^β
    # for each requested monomial.
    powers = owner.alphas
    coefficient_terms = tuple(tuple((i, ax-bx, ay-by, comb(ax,bx)*comb(ay,by))
                                    for i,(ax,ay) in enumerate(powers) if ax >= bx and ay >= by)
                              for bx,by in powers)
    weight_terms = tuple(tuple((i, ax-bx, ay-by, comb(ax,bx)*comb(ay,by))
                               for i,(bx,by) in enumerate(powers) if ax >= bx and ay >= by)
                         for ax,ay in powers)

    if higher_trace:
        from ._polygon_c6_derivatives import functions
        higher_api = functions(owner.alphas, any(len(r.derivative)==2 for r in ev.requests), ev.kernel)
        boundary_vector, edge_trace = higher_api.output_type, higher_api.edge
        if image_affine:
            from ._polygon_c6_power5 import scalar_edge
            from ._polygon_first_moment import first_edge
            value_mass = scalar_edge(ev.precision, ev.kernel, power=1)
            value_first = first_edge(ev.precision, ev.kernel)

    coefficient_x = tuple(a[0] for a in owner.alphas)
    coefficient_y = tuple(a[1] for a in owner.alphas)
    index_x = tuple(owner.alphas.index((a-1,b)) if a else 0 for a,b in owner.alphas)
    index_y = tuple(owner.alphas.index((a,b-1)) if b else 0 for a,b in owner.alphas)
    interior_value = tuple(full_moment(Request(a),ev.kernel) for a in owner.alphas)
    traces_count = alphas*(5 if any(len(r.derivative)==2 for r in ev.requests) else 2)
    orders = tuple(len(r.derivative) for r in ev.requests)
    has_derivatives = any(orders)
    ax_first = tuple(r.derivative[0] if r.derivative else 0 for r in ev.requests)
    ax_last = tuple(r.derivative[-1] if r.derivative else 0 for r in ev.requests)

    @wp.func
    def occupancy(q:vec,facets:wp.array2d(dtype=vec),cut:wp.array(dtype=vec)):
        if wp.static(spanning):
            return periodic_winding(q,facets,cut)
        return winding(q,facets)

    @wp.func
    def project_edge(query:vec,radius:real,a:vec,b:vec):
        p,r=(a-query)/radius,(b-query)/radius
        tangent=wp.normalize(b-a)
        endpoint=p
        if wp.dot(r,r)<wp.dot(p,p):
            endpoint=r
        height=multiply_add(tangent[1],endpoint[0],-tangent[0]*endpoint[1])
        return p,r,tangent,height

    @wp.func
    def translate_values(local: raw_vector, x: real, y: real):
        translated = raw_vector()
        for a in range(wp.static(alphas)):
            total, error = real(0), real(0)
            for m in range(wp.static(len(weight_terms[a]))):
                source = wp.static(weight_terms[a][m][0])
                dx, dy = wp.static(weight_terms[a][m][1]), wp.static(weight_terms[a][m][2])
                scale = real(wp.static(weight_terms[a][m][3]))*power(x, dx)*power(y, dy)
                term = scale*local[source]-error
                updated = total+term
                error = (updated-total)-term
                total = updated
            translated[wp.static(a)] = total
        return translated

    @wp.func
    def higher_weights(i: int,q:wp.array(dtype=vec),h:wp.array(dtype=real),
                       facets:wp.array2d(dtype=vec),offsets:wp.array(dtype=int),
                       elements:wp.array(dtype=int),shifts:wp.array(dtype=vec),cut:wp.array(dtype=vec),
                       plan:Plan,status:wp.array(dtype=int),origin:wp.array(dtype=real)):
        physical = moment_vector()
        if status[0] != 0:
            return physical
        inside = occupancy(q[i],facets,cut)
        if inside < real(0) or inside > real(1):
            wp.atomic_max(status,0,4)
        values, values_residual = raw_vector(), raw_vector()
        boundary, boundary_residual = boundary_vector(), boundary_vector()
        for row in range(offsets[i],offsets[i+1]):
            side = elements[row]
            a,b = facets[side,0],facets[side,1]
            query=q[i]
            if wp.static(periodic):
                query -= shifts[row]
            p,r,tangent,height=project_edge(query,h[i],a,b)
            if wp.static(image_higher):
                traces = edge_trace(p, r, tangent, height)
                local, _ = direct_edge(p, r, tangent, plan, real(0), raw_vector(), raw_vector(),
                                       wp.static(alphas), height)
                sx, sy = (query[0]-origin[0])/h[i], (query[1]-origin[1])/h[i]
                local = translate_values(local, sx, sy)
                for a in range(wp.static(alphas)):
                    term = local[wp.static(a)]-values_residual[wp.static(a)]
                    updated = values[wp.static(a)]+term
                    values_residual[wp.static(a)] = (updated-values[wp.static(a)])-term
                    values[wp.static(a)] = updated
                for column in range(wp.static(traces_count)):
                    a = wp.static(column//2 if column < 2*alphas else (column-2*alphas)//3)
                    base = wp.static(column % 2 if column < 2*alphas else 2*alphas+(column-2*alphas)%3)
                    stride = wp.static(2 if column < 2*alphas else 3)
                    total, error = real(0), real(0)
                    for m in range(wp.static(len(weight_terms[a]))):
                        column_from = wp.static(base+stride*weight_terms[a][m][0])
                        cx = wp.static(weight_terms[a][m][1])
                        cy = wp.static(weight_terms[a][m][2])
                        coefficient = real(wp.static(weight_terms[a][m][3]))
                        term = coefficient*power(sx, cx)*power(sy, cy)*traces[column_from]-error
                        updated = total+term
                        error = (updated-total)-term
                        total = updated
                    term = total-boundary_residual[wp.static(column)]
                    updated = boundary[wp.static(column)]+term
                    boundary_residual[wp.static(column)] = (updated-boundary[wp.static(column)])-term
                    boundary[wp.static(column)] = updated
                continue
            if wp.static(image_affine):
                mass = value_mass(query, h[i], a, b, real(1))
                first_moment = value_first(query, h[i], a, b)
                sx, sy = (query[0]-origin[0])/h[i], (query[1]-origin[1])/h[i]
                local = raw_vector()
                local[0] = mass
                local[1] = multiply_add(sx, mass, first_moment[0])
                local[2] = multiply_add(sy, mass, first_moment[1])
                for column in range(3):
                    term = local[column]-values_residual[column]
                    updated = values[column]+term
                    values_residual[column] = (updated-values[column])-term
                    values[column] = updated
            else:
                values,values_residual=direct_edge(p,r,tangent,plan,real(0),values,values_residual,wp.static(alphas),height)
            if wp.static(not has_derivatives):
                continue
            traces=edge_trace(p,r,tangent,height)
            if wp.static(image_affine):
                for axis in range(2):
                    traces[2+axis] = multiply_add(sx, traces[axis], traces[2+axis])
                    traces[4+axis] = multiply_add(sy, traces[axis], traces[4+axis])
                if wp.static(traces_count>2*alphas):
                    for axis in range(3):
                        traces[9+axis] = multiply_add(sx, traces[6+axis], traces[9+axis])
                        traces[12+axis] = multiply_add(sy, traces[6+axis], traces[12+axis])
            for column in range(wp.static(traces_count)):
                term = traces[wp.static(column)]-boundary_residual[wp.static(column)]
                updated = boundary[wp.static(column)]+term
                boundary_residual[wp.static(column)] = (updated-boundary[wp.static(column)])-term
                boundary[wp.static(column)] = updated
        if wp.static(image_higher):
            full_values = raw_vector()
            for a in range(wp.static(alphas)):
                full_values[wp.static(a)] = real(wp.static(interior_value[a]))
            full_values = translate_values(full_values, (q[i][0]-origin[0])/h[i], (q[i][1]-origin[1])/h[i])
            values += inside*full_values
        else:
            for a in range(wp.static(alphas)):
                values[wp.static(a)] += inside*real(wp.static(interior_value[a]))
        if wp.static(image_affine):
            values[1] = multiply_add(inside, (q[i][0]-origin[0])/h[i], values[1])
            values[2] = multiply_add(inside, (q[i][1]-origin[1])/h[i], values[2])
        for a in range(wp.static(alphas)):
            boundary[wp.static(2*a)] += real(wp.static(coefficient_x[a]))*values[wp.static(index_x[a])]
            boundary[wp.static(2*a+1)] += real(wp.static(coefficient_y[a]))*values[wp.static(index_y[a])]
        for column in range(wp.static(request_count)):
            a = wp.static(column % alphas)
            d = wp.static(orders[column])
            first = wp.static(ax_first[column])
            last = wp.static(ax_last[column])
            value = values[wp.static(a)]
            if wp.static(d==1):
                value = boundary[wp.static(2*a+first)]
            if wp.static(d==2):
                value = boundary[wp.static(2*alphas+3*a+first+last)]
                if wp.static(first+last==0):
                    value += real(wp.static(coefficient_x[a]))*boundary[wp.static(2*index_x[a])]
                elif wp.static(first+last==2):
                    value += real(wp.static(coefficient_y[a]))*boundary[wp.static(2*index_y[a]+1)]
                else:
                    value += real(.5)*(real(wp.static(coefficient_x[a]))*boundary[wp.static(2*index_x[a]+1)]
                                        +real(wp.static(coefficient_y[a]))*boundary[wp.static(2*index_y[a])])
            if wp.static(outside):
                value = real(wp.static(full[column]))-value
            physical[wp.static(column)] = value*power(h[i],wp.static(scales[column]))
        return physical

    @wp.func
    def edge_weights(p:vec,r:vec,tangent:vec,height:real,plan:Plan,
                     weight:moment_vector,residual:moment_vector):
        if wp.static(ordinary_count>0):
            weight,residual=direct_edge(p,r,tangent,plan,real(0),weight,residual,wp.static(ordinary_count),height)
        if wp.static(boundary_trace):
            hessian_flux=trace(p,r,tangent,height)
            for col in range(wp.static(ordinary_count),wp.static(request_count)):
                term=hessian_flux[wp.static(trace_slots[col])]-residual[wp.static(col)]
                updated=weight[wp.static(col)]+term
                residual[wp.static(col)]=(updated-weight[wp.static(col)])-term
                weight[wp.static(col)]=updated
        return weight,residual

    @wp.func
    def image_basis(values: moment_vector, sx: real, sy: real):
        translated = moment_vector()
        for jet in range(wp.static(jets)):
            for a in range(wp.static(alphas)):
                value, residual = real(0), real(0)
                for k in range(wp.static(len(weight_terms[a]))):
                    base = wp.static(weight_terms[a][k][0])
                    factor = real(wp.static(weight_terms[a][k][3]))
                    factor *= power(sx, wp.static(weight_terms[a][k][1]))
                    factor *= power(sy, wp.static(weight_terms[a][k][2]))
                    term = factor*values[wp.static(jet*alphas+base)]-residual
                    updated = value+term
                    residual = (updated-value)-term
                    value = updated
                translated[wp.static(jet*alphas+a)] = value
        return translated

    @wp.func
    def weights_at(i: int, q: wp.array(dtype=vec), h: wp.array(dtype=real),
                   facets: wp.array2d(dtype=vec), offsets: wp.array(dtype=int),
                   elements: wp.array(dtype=int), shifts:wp.array(dtype=vec),cut:wp.array(dtype=vec),
                   plan: Plan, status: wp.array(dtype=int), origin:wp.array(dtype=real)):
        weights = moment_vector()
        if status[0] == 0:
            inside = occupancy(q[i],facets,cut)
            if inside < real(0) or inside > real(1):
                wp.atomic_max(status, 0, 4)
            correction = moment_vector()
            for row in range(offsets[i], offsets[i+1]):
                side = elements[row]
                a, b = facets[side, 0], facets[side, 1]
                query=q[i]
                if wp.static(periodic):
                    query -= shifts[row]
                p,r,tangent,height=project_edge(query,h[i],a,b)
                if wp.static(image_affine or image_higher):
                    local, _ = edge_weights(p, r, tangent, height, plan, moment_vector(), moment_vector())
                    sx, sy = (query[0]-origin[0])/h[i], (query[1]-origin[1])/h[i]
                    if wp.static(image_affine):
                        for jet in range(wp.static(jets)):
                            first = wp.static(3*jet)
                            local[wp.static(first+1)] = multiply_add(sx, local[first], local[wp.static(first+1)])
                            local[wp.static(first+2)] = multiply_add(sy, local[first], local[wp.static(first+2)])
                    else:
                        local = image_basis(local, sx, sy)
                    for col in range(wp.static(request_count)):
                        term=local[wp.static(col)]-correction[wp.static(col)]
                        updated=weights[wp.static(col)]+term
                        correction[wp.static(col)]=(updated-weights[wp.static(col)])-term
                        weights[wp.static(col)]=updated
                    continue
                weights,correction=edge_weights(p,r,tangent,height,plan,weights,correction)
            whole_basis = moment_vector()
            if wp.static(image_higher):
                for col in range(wp.static(request_count)):
                    whole_basis[wp.static(col)] = real(wp.static(full[col]))
                whole_basis = image_basis(whole_basis, (q[i][0]-origin[0])/h[i], (q[i][1]-origin[1])/h[i])
            for col in range(wp.static(request_count)):
                edge = weights[wp.static(col)]
                whole = real(wp.static(full[col]))
                if wp.static(image_higher):
                    whole = whole_basis[wp.static(col)]
                component = edge + inside*whole
                if wp.static(image_affine and orders[col]==0 and col%3!=0):
                    axis=wp.static(col%3-1)
                    component=multiply_add(inside,(q[i][axis]-origin[axis])/h[i],component)
                if wp.static(outside):
                    component = (real(1)-inside)*whole - edge
                weights[wp.static(col)] = component*power(h[i], wp.static(scales[col]))
        return weights

    physical_weights = higher_weights if higher_trace else weights_at

    @wp.kernel(module='unique', enable_backward=False)
    def contract(q: wp.array(dtype=vec), h: wp.array(dtype=real),
                 facets: wp.array2d(dtype=vec), offsets: wp.array(dtype=int),
                 elements: wp.array(dtype=int), shifts:wp.array(dtype=vec),cut:wp.array(dtype=vec),
                 plan: Plan, status: wp.array(dtype=int),
                 origin: wp.array(dtype=real), coefficients: wp.array3d(dtype=real),
                 out: wp.array2d(dtype=real), gradient: wp.array3d(dtype=real),
                 hessian: wp.array4d(dtype=real), laplacian: wp.array2d(dtype=real),
                 divergence: wp.array(dtype=real), curl: wp.array(dtype=real)):
        i = wp.tid()
        weights = physical_weights(i,q,h,facets,offsets,elements,shifts,cut,plan,status,origin)
        for c in range(out.shape[1]):
            field_at_query = coefficients[0, 0, c]
            dx, dy = real(0), real(0)
            if wp.static(affine):
                dx = coefficients[0, 1, c]
                dy = coefficients[0, 2, c]
                if wp.static(not image_affine):
                    field_at_query += (q[i][0] - origin[0]) * dx
                    field_at_query += (q[i][1] - origin[1]) * dy
            shifted_actions = jet_vector()
            if wp.static(higher):
                residual = jet_vector()
                shift_x, shift_y = q[i][0]-origin[0], q[i][1]-origin[1]
                for a in range(wp.static(alphas)):
                    shifted = real(0)
                    if wp.static(image_higher):
                        shifted = coefficients[0, wp.static(a), c]
                    else:
                        for k in range(wp.static(len(coefficient_terms[a]))):
                            slot = wp.static(coefficient_terms[a][k][0])
                            factor = real(wp.static(coefficient_terms[a][k][3]))
                            factor *= power(shift_x,wp.static(coefficient_terms[a][k][1]))
                            factor *= power(shift_y,wp.static(coefficient_terms[a][k][2]))
                            shifted += factor*coefficients[0,slot,c]
                    for jet in range(wp.static(jets)):
                        term = weights[wp.static(jet*alphas+a)]*shifted-residual[wp.static(jet)]
                        updated = shifted_actions[wp.static(jet)]+term
                        residual[wp.static(jet)] = (updated-shifted_actions[wp.static(jet)])-term
                        shifted_actions[wp.static(jet)] = updated
            for jet in range(wp.static(jets)):
                # A common zeroth derivative moment multiplies the value at
                # the query. Moving the origin after this step loses wall signals.
                weight = weights[wp.static(jet*alphas)]
                value = weight*field_at_query
                if wp.static(affine):
                    value += weights[wp.static(jet*alphas+1)]*dx + weights[wp.static(jet*alphas+2)]*dy
                if wp.static(higher):
                    value = shifted_actions[wp.static(jet)]
                slot = wp.static(load_slots[jet])
                if wp.static(slot == 0):
                    out[i, c] = value
                if wp.static(differential and slot in (1, 2)):
                    gradient[i, c, wp.static(slot-1)] = value
                if wp.static(with_hessian):
                    if wp.static(slot == 3):
                        hessian[i, c, 0, 0] = value
                    if wp.static(slot == 4):
                        hessian[i, c, 0, 1] = value
                        hessian[i, c, 1, 0] = value
                    if wp.static(slot == 5):
                        hessian[i, c, 1, 1] = value
                        laplacian[i, c] = hessian[i, c, 0, 0]+value
        if wp.static(vector):
            divergence[i] = gradient[i, 0, 0]+gradient[i, 1, 1]
            curl[i] = gradient[i, 1, 0]-gradient[i, 0, 1]

    automatic_ptx = (ev.device.is_cuda and wp.config.optimization_level is None
                     and ev.device.get_cuda_output_format() == 'ptx')
    cubic_periodic_fp64 = image_affine and ev.kernel == 'cubic' and ev.precision == 'float64'
    quadratic_periodic_fp64 = image_higher and owner.field.degree == 2 and ev.precision == 'float64'
    cubic_field_periodic = image_higher and owner.field.degree == 3
    contract_options = {'fuse_fp': False}
    if automatic_ptx and (cubic_periodic_fp64 or quadratic_periodic_fp64 or cubic_field_periodic):
        contract_options['optimization_level'] = 2
    wp.set_module_options(contract_options, module=contract.module)
    if not transpose:
        return SimpleNamespace(contract=contract)

    tiled = ev.device.is_cuda
    Coefficients = wp.types.vector(length=alphas,dtype=real)
    LoadType = transpose_api.Loads if differential else wp.array2d(dtype=real)
    if differential:
        jet_load = transpose_api.load

    @wp.kernel(module='unique', enable_backward=False)
    def partials(q: wp.array(dtype=vec), h: wp.array(dtype=real),
                 facets: wp.array2d(dtype=vec), offsets: wp.array(dtype=int),
                 elements: wp.array(dtype=int), shifts:wp.array(dtype=vec),cut:wp.array(dtype=vec),
                 plan: Plan, status: wp.array(dtype=int),
                 origin: wp.array(dtype=real), loads: LoadType, volumes: wp.array(dtype=real),
                 work: wp.array3d(dtype=real)):
        group, component, lane = wp.tid()
        width = wp.block_dim() if wp.static(tiled) else 1
        total, residual = Coefficients(), Coefficients()
        for i in range(group*width+lane, q.shape[0], work.shape[0]*width):
            coefficients = Coefficients()
            active = bool(False)
            scale = volumes[i]
            if status[0] == 0 and scale != real(0):
                if wp.static(differential):
                    jet_values = jet_vector()
                    for j in range(wp.static(jets)):
                        value = jet_load(loads,i,component,wp.static(load_slots[j]))
                        jet_values[wp.static(j)] = value
                        active = active or value != real(0)
                    if active:
                        weights = physical_weights(i,q,h,facets,offsets,elements,shifts,cut,plan,status,origin)
                        correction = Coefficients()
                        for j in range(wp.static(jets)):
                            for a in range(wp.static(alphas)):
                                term = jet_values[wp.static(j)]*weights[wp.static(j*alphas+a)]-correction[wp.static(a)]
                                updated = coefficients[wp.static(a)]+term
                                correction[wp.static(a)] = (updated-coefficients[wp.static(a)])-term
                                coefficients[wp.static(a)] = updated
                else:
                    scale *= loads[i,component]
                    active = scale != real(0)
                    if active:
                        weights = physical_weights(i,q,h,facets,offsets,elements,shifts,cut,plan,status,origin)
                        for a in range(wp.static(alphas)):
                            coefficients[wp.static(a)] = weights[wp.static(a)]
            if active:
                if wp.static(affine and not image_affine):
                    coefficients[1] += (q[i][0]-origin[0])*coefficients[0]
                    coefficients[2] += (q[i][1]-origin[1])*coefficients[0]
                if wp.static(higher and not image_higher):
                    shift_x, shift_y = q[i][0]-origin[0], q[i][1]-origin[1]
                    for a in range(wp.static(alphas-1), -1, -1):
                        shifted = real(0)
                        for k in range(wp.static(len(weight_terms[a]))):
                            slot = wp.static(weight_terms[a][k][0])
                            factor = real(wp.static(weight_terms[a][k][3]))
                            factor *= power(shift_x,wp.static(weight_terms[a][k][1]))
                            factor *= power(shift_y,wp.static(weight_terms[a][k][2]))
                            shifted += factor*coefficients[slot]
                        coefficients[wp.static(a)] = shifted
                for a in range(wp.static(alphas)):
                    term = scale*coefficients[wp.static(a)]-residual[wp.static(a)]
                    updated = total[wp.static(a)]+term
                    residual[wp.static(a)] = (updated-total[wp.static(a)])-term
                    total[wp.static(a)] = updated
        for a in range(wp.static(alphas)):
            value = total[wp.static(a)]
            if wp.static(tiled):
                value = wp.tile_sum(wp.tile(value))[0]
            if lane == 0:
                if wp.static(accumulate):
                    value += work[group,wp.static(a),component]
                work[group, wp.static(a), component] = value

    @wp.kernel(module='unique', enable_backward=False)
    def finish(work: wp.array3d(dtype=real), out: wp.array3d(dtype=real), status: wp.array(dtype=int)):
        a, c = wp.tid()
        total, residual = real(0), real(0)
        if status[0] == 0:
            for group in range(work.shape[0]):
                term = work[group, a, c]-residual
                updated = total+term
                residual = (updated-total)-term
                total = updated
        out[0, a, c] = total
        if not wp.isfinite(total):
            wp.atomic_max(status, 0, 6)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(out: wp.array3d(dtype=real), status: wp.array(dtype=int)):
        a, c = wp.tid()
        if status[0] != 0:
            out[0, a, c] = real(wp.nan)

    options = {'fuse_fp': False}
    if automatic_ptx and (cubic_periodic_fp64 or owner.field.degree in (2, 3) and owner.derivatives != ((),)):
        options['optimization_level'] = 2
    wp.set_module_options(options, module=partials.module)
    return SimpleNamespace(contract=contract, partials=partials, finish=finish, gate=gate)


def split_field_reductions(owner, transpose, transpose_api, slot_groups=((0, 1, 2), (3, 4, 5))):
    """Build derivative groups that share output and coefficient workspace."""
    ev = owner.evaluator
    stages = []
    plan_bytes = 0
    for slots in slot_groups:
        local_owner = copy(owner)
        local_owner.derivatives = tuple(owner.derivatives[j] for j in slots)
        local_owner.hessian = len(local_owner.derivatives[0]) == 2
        local_owner.evaluator = ScratchEvaluator(
            ev.geometry, tuple(Request(a, ds) for ds in local_owner.derivatives for a in owner.alphas),
            kernel=ev.kernel, precision=ev.precision, device=ev.device, compact=ev.compact,
            search=ev.device_search, _polygon_field=True)
        local = local_owner.evaluator
        local._require_staged()
        api = reduction(local_owner, transpose, transpose_api, load_slots=slots, accumulate=bool(slots[0]))
        stages.append((api, local.plan))
        plan_bytes += sum(getattr(local.plan, name).capacity for name in local.plan._cls.vars
                          if isinstance(getattr(local.plan, name), wp.array))
    return tuple(stages), plan_bytes


def split_coefficient_partials(owner, transpose_api):
    stages, plan_bytes = split_field_reductions(owner, True, transpose_api)
    return tuple((api.partials, plan) for api, plan in stages), plan_bytes


@wp.kernel(enable_backward=False)
def save_result(query: wp.array(dtype=wp.int64), coefficients: wp.array(dtype=wp.int64),
                status: wp.array(dtype=int), saved_query: wp.array(dtype=wp.int64),
                saved_coefficients: wp.array(dtype=wp.int64), saved_status: wp.array(dtype=int)):
    saved_query[0] = query[0]
    saved_coefficients[0] = coefficients[0]
    saved_status[0] = status[0]


class PolygonFieldBatch(Batch):
    def __init__(self, owner, neighbors, *, transpose=False):
        super().__init__(owner.evaluator, neighbors, value_columns=owner.components,
                         retain_pairs=False)
        self.contracted = False
        self.owner = owner
        ev = self.evaluator
        self.differential_transpose = transpose and owner.differential
        self.transpose_api = None
        if self.differential_transpose:
            self.transpose_api = transpose_kernels(ev.precision,owner.components,len(owner.derivatives),
                                                   owner.field.shape==(2,),owner.field.degree)
            self.empty_loads = wp.empty(0,dtype=ev.api.real,device=ev.device)
        split_forward = (owner.hessian and ev.device.is_cuda and ev.device_search.periodic_images
                         and (owner.field.degree >= 2 or owner.field.degree == 1 and ev.precision == 'float64'))
        split_transpose = self.differential_transpose and owner.field.degree == 3 and owner.hessian and ev.device.is_cuda
        self.partial_actions = ()
        if split_forward:
            if not hasattr(owner, '_polygon_fp64_periodic_stages'):
                owner._polygon_fp64_periodic_stages = {}
            cached = owner._polygon_fp64_periodic_stages
            if transpose not in cached:
                groups = ((0, 1, 2), (3, 4, 5))
                if owner.field.degree == 3 and ev.precision == 'float64':
                    groups = ((0,), (1, 2), (3,), (4, 5))
                stages, plan_bytes = split_field_reductions(owner, transpose, self.transpose_api, groups)
                if cached.setdefault(transpose, stages) is stages:
                    owner.static_bytes += plan_bytes
            stages = cached[transpose]
            self.field_api = stages[0][0]
            self.forward_actions = tuple((api.contract, plan) for api, plan in stages)
            if transpose:
                self.partial_actions = tuple((api.partials, plan) for api, plan in stages)
        else:
            self.field_api = reduction(owner, transpose, self.transpose_api)
            self.forward_actions = ((self.field_api.contract, ev.plan),)
            if split_transpose:
                if not hasattr(owner, '_polygon_transpose_stages'):
                    stages, plan_bytes = split_coefficient_partials(owner, self.transpose_api)
                    if vars(owner).setdefault('_polygon_transpose_stages', stages) is stages:
                        owner.static_bytes += plan_bytes
                self.partial_actions = owner._polygon_transpose_stages
            elif transpose:
                self.partial_actions = ((self.field_api.partials, ev.plan),)
        self.contract_polygon = self.field_api.contract
        if owner.differential:
            initialize_results(self)
        self.result_status = wp.empty(1, dtype=int, device=ev.device)
        self.saved_query = wp.empty(1, dtype=wp.int64, device=ev.device)
        self.saved_coefficients = wp.empty(1, dtype=wp.int64, device=ev.device)
        self.transpose_prepared = transpose
        self.transpose_launched = False
        if transpose:
            from ._device_actions import kernels as actions
            self.transpose_guard = (self.transpose_api.guard if self.differential_transpose
                                    else actions(ev.precision).transpose)
            tile_width = 128 if ev.device.is_cuda else 1024
            self.transpose_lanes = tile_width if ev.device.is_cuda else 1
            block_budget = 4*ev.device.sm_count if ev.device.is_cuda else 64
            blocks = min((self.query_count+tile_width-1)//tile_width, block_budget)
            self.coefficient_partials = wp.empty((blocks, len(owner.alphas), owner.components),
                                                 dtype=ev.api.real, device=ev.device)
            self.transpose_status = wp.empty(1, dtype=int, device=ev.device)
            self.transpose_query = wp.empty(1, dtype=wp.int64, device=ev.device)

    @property
    def bytes(self):
        outputs = sum(getattr(self, name).capacity for name in ('gradient', 'hessian', 'laplacian', 'divergence', 'curl')) if self.owner.differential else 0
        if self.transpose_prepared:
            outputs += self.coefficient_partials.capacity+self.transpose_status.capacity+self.transpose_query.capacity
        return (super().bytes + self.saved_query.capacity + self.saved_coefficients.capacity
                + self.result_status.capacity + outputs)

    def reduce_into(self):
        raise RuntimeError('polygon field results require a complete launch')

    def launch(self, *, loads=None, volumes=None, coefficient_loads=None):
        joint = loads is not None or volumes is not None or coefficient_loads is not None
        if joint:
            if not self.owner.differential or loads is None or volumes is None or coefficient_loads is None:
                raise ValueError('joint differential launch requires loads, volumes and coefficient_loads')
            # Validate load metadata before checking aliasing with forward outputs.
            arguments = transpose_inputs(self,loads,volumes,coefficient_loads)
            for value in self.results.values():
                reject_output_overlap(value,(),(volumes,*loads.values(),coefficient_loads))
            self._transpose(arguments,volumes,coefficient_loads)
        self.refresh_status()
        ev = self.evaluator
        if joint:
            wp.launch(_join_status,1,inputs=[self.transpose_status,self.status],device=ev.device)
        if self.query_count:
            for kernel, plan in self.forward_actions:
                wp.launch(kernel, self.query_count, inputs=[
                    self.q, self.h, ev.facets, self.offsets, self.pe, self.shifts,
                    getattr(ev.geometry,'cut_chart',None), plan, self.status,
                    self.owner.origins, self.owner.coefficients, self.values,
                    *[getattr(self, name, None) for name in ('gradient', 'hessian', 'laplacian', 'divergence', 'curl')]],
                    device=ev.device)
        self.output_contract.run(self.status)
        wp.launch(save_result, 1, inputs=[
            self.query_generation, self.owner.coefficient_generation, self.status,
            self.saved_query, self.saved_coefficients, self.result_status], device=ev.device)
        self.contracted = True
        return self.results if self.owner.differential else self.values

    def check(self):
        super().check()
        if self.transpose_launched:
            if int(self.transpose_status.numpy()[0]):
                raise ValueError('invalid polygon coefficient loads')
            if self.transpose_query.numpy()[0] != self.query_generation.numpy()[0]:
                raise ValueError('stale polygon coefficient loads: relaunch after query updates')
        if not self.contracted:
            return self
        wp.launch(result_status, 1, inputs=[
            self.result_status, self.query_generation, self.saved_query,
            self.owner.coefficient_generation, self.saved_coefficients, self.status],
            device=self.evaluator.device)
        code = int(self.status.numpy()[0])
        if code == 7:
            raise ValueError('stale polygon field result: relaunch after query or coefficient updates')
        if code:
            raise ValueError('invalid polygon field result')
        return self

    def transpose_device(self, loads, volumes, out):
        """Recompute physical weights and reduce their volume-weighted loads."""
        if not self.transpose_prepared:
            raise ValueError('prepare polygon fields with transpose=True before coefficient assembly')
        if self.owner.differential:
            return self._transpose(transpose_inputs(self,loads,volumes,out),volumes,out)
        ev, owner = self.evaluator, self.owner
        for name,array,shape in (('loads',loads,(self.query_count,owner.components)),
                                 ('volumes',volumes,(self.query_count,)),
                                 ('coefficient loads',out,owner.coefficients.shape)):
            require_array(array,shape,ev.api.real,ev.device,name)
        reject_output_overlap(out,(self,owner,owner.field,ev,ev.plan,self.neighbors,ev.geometry,ev.device_search),(loads,volumes))
        return self._transpose(loads,volumes,out)

    def _transpose(self, loads, volumes, out):
        ev, owner = self.evaluator, self.owner
        if len(self.partial_actions)>1:
            reject_output_overlap(out,tuple(plan for _,plan in self.partial_actions))
        self.refresh_status()
        wp.copy(self.transpose_status,self.status)
        if self.query_count:
            wp.launch(self.transpose_guard,self.query_count,inputs=[loads,volumes,self.transpose_status],device=ev.device)
            for action,plan in self.partial_actions:
                wp.launch(action,(self.coefficient_partials.shape[0],owner.components,self.transpose_lanes),
                          block_dim=self.transpose_lanes,device=ev.device,inputs=[
                              self.q,self.h,ev.facets,self.offsets,self.pe,self.shifts,
                              getattr(ev.geometry,'cut_chart',None),plan,self.transpose_status,
                              owner.origins,loads,volumes,self.coefficient_partials])
        wp.launch(self.field_api.finish,out.shape[1:],inputs=[self.coefficient_partials,out,self.transpose_status],device=ev.device)
        wp.launch(self.field_api.gate,out.shape[1:],inputs=[out,self.transpose_status],device=ev.device)
        wp.copy(self.transpose_query,self.query_generation)
        self.transpose_launched = True
        return out
