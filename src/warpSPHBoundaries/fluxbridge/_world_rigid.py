"""Rigid-body contractions on a body set's world geometry.

For every query and body: the integrated kernel gradient G (1/L) with its
torque about the body centre, and the affine pressure moment A (units of the
direction) with its torque; and the Morris moments at the contact's selected
image. Pair contributions use the source-image query q - shift; the torque
lever is q - shift - c. Polygon whole-support terms use the winding number of
that body's own edges, summed over the neighbouring whole-period images.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from .contract import RIGID_GRADIENT_REQUESTS, RIGID_MORRIS_REQUESTS
from ._disc_evaluate import terms as _disc_evaluate_terms
from .wp_func import functions

RIGID_KERNELS = ('w2',)


def _disc_terms(precision, kernel, periodic, requests, outside):
    channels = tuple((r.profile,r.alpha,r.derivative) for r in requests)
    action = _disc_evaluate_terms(precision,channels,kernel,periodic,outside=outside)
    return action.contribution, action.columns


@wp.struct
class EmptyPlan:
    unused: int


@lru_cache(None)
def _plan_types(precision, kernel, requests):
    """Device-free exact symbolic rows of one polygon edge action."""
    from .triangle_func import functions as plan_functions
    from .triangle_plan import compile_plan
    _, arrays = compile_plan(requests, kernel, False, boundary_edges=True)
    routes = tuple((arrays['terms'][i][0], column, arrays['terms'][i][1], i, 0)
                   for column in range(len(requests))
                   for i in range(arrays['offsets'][column], arrays['offsets'][column+1]))
    api = plan_functions(precision, kernel=kernel, boundary_edges=True, local_outputs=len(requests),
                         local_routes=routes, local_requests=requests)
    return api, arrays


def _apis(precision, kind, kernel):
    if kind != 'edges':
        return None, None
    return (_plan_types(precision, kernel, RIGID_GRADIENT_REQUESTS)[0],
            _plan_types(precision, kernel, RIGID_MORRIS_REQUESTS[1:])[0])


def plans(kind, precision, kernel, device, actions):
    """Bind only the polygon action plans this evaluator uses."""
    if kind != 'edges':
        return EmptyPlan(), EmptyPlan()
    from .triangle_func import bind_plan
    def bind(requests):
        api, arrays = _plan_types(precision, kernel, requests)
        return bind_plan(api, arrays, device)

    gradient = bind(RIGID_GRADIENT_REQUESTS) if 'rigid_gradient' in actions or 'rigid_moments' in actions else None
    morris = bind(RIGID_MORRIS_REQUESTS[1:]) if 'rigid_morris' in actions else None
    return gradient, morris


@lru_cache(None)
def _pairs(precision, kind, kernel, outside, periodic):
    grad_api, morris_api = _apis(precision, kind, kernel)
    api = functions(precision)
    real, vec = api.real, api.vec
    v2 = wp.vec2 if precision == 'float32' else wp.vec2d
    v4 = wp.vec4 if precision == 'float32' else wp.vec4d
    GradPlan = EmptyPlan if kind != 'edges' else grad_api.Plan
    MorrisPlan = EmptyPlan if kind != 'edges' else morris_api.Plan

    if kind == 'triangles':
        from ._triangle_direct import primitives
        from ._triangle_morris_local import functions as morris_functions
        tri, _, radial, norm = primitives(precision, kernel)
        contractions = morris_functions(precision, 4).contractions

        @wp.func
        def gradient(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                     starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                     plan: GradPlan, direction: vec, status: wp.array(dtype=int)):
            u = v2(vertices[e, 0, 0], vertices[e, 0, 1])
            v = v2(vertices[e, 1, 0], vertices[e, 1, 1])
            w = v2(vertices[e, 2, 0], vertices[e, 2, 1])
            p = v2(x[0], x[1])
            value, moment = tri.pressure_terms(u, v, w, p, h, v2(direction[0], direction[1]), radial, norm)
            return v2(value[0], value[1]), v2(moment[0], moment[1])

        @wp.func
        def morris(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                   starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                   plan: MorrisPlan, normal: vec, status: wp.array(dtype=int)):
            u = v2(vertices[e, 0, 0], vertices[e, 0, 1])
            v = v2(vertices[e, 1, 0], vertices[e, 1, 1])
            w = v2(vertices[e, 2, 0], vertices[e, 2, 1])
            p = v2(x[0], x[1])
            overlap = wp.max(real(0.), tri.integral(u, v, w, p, h, radial, norm))
            value = contractions(u, v, w, p, h, v2(normal[0], normal[1]), norm)
            return v4(overlap, value[0], value[1], value[2])

    elif kind == 'discs':
        grad_terms, grad_slots = _disc_terms(precision, kernel, periodic, RIGID_GRADIENT_REQUESTS, outside)
        morris_terms, morris_slots = _disc_terms(precision, kernel, periodic, RIGID_MORRIS_REQUESTS, outside)

        @wp.func
        def gradient(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                     starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                     plan: GradPlan, direction: vec, status: wp.array(dtype=int)):
            value = grad_terms(x, centers[e], radii[e], h, status)
            g = v2(value[wp.static(grad_slots[0])], value[wp.static(grad_slots[1])])
            a = v2(direction[0]*value[wp.static(grad_slots[2])] + direction[1]*value[wp.static(grad_slots[4])],
                   direction[0]*value[wp.static(grad_slots[3])] + direction[1]*value[wp.static(grad_slots[5])])
            return g, a

        @wp.func
        def morris(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                   starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                   plan: MorrisPlan, normal: vec, status: wp.array(dtype=int)):
            value = morris_terms(x, centers[e], radii[e], h, status)
            second = (normal[0]*normal[0]*value[wp.static(morris_slots[3])]
                      + real(2.)*normal[0]*normal[1]*value[wp.static(morris_slots[4])]
                      + normal[1]*normal[1]*value[wp.static(morris_slots[5])])
            return v4(value[wp.static(morris_slots[0])], value[wp.static(morris_slots[1])],
                      value[wp.static(morris_slots[2])], second)

    else:
        from ._polygon_power5 import ordinary_edge_coordinates
        from ._polygon_c6_power5 import scalar_edge
        coordinates = ordinary_edge_coordinates(real, vec, grad_api.multiply_add)
        grad_edge, GradValues = grad_api.direct_edge, grad_api.direct_values
        morris_edge, MorrisValues = morris_api.direct_edge, morris_api.direct_values
        occupancy_edge = scalar_edge(precision, kernel, power=1)
        requested = len(RIGID_GRADIENT_REQUESTS)

        @wp.func
        def gradient(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                     starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                     plan: GradPlan, direction: vec, status: wp.array(dtype=int)):
            g, a = v2(real(0.)), v2(real(0.))
            for side in range(starts[e], starts[e+1]):
                p, r, tangent, height = coordinates(x, h, facets[side, 0], facets[side, 1])
                value, _ = grad_edge(p, r, tangent, plan, real(0.), GradValues(), GradValues(), wp.static(requested), height)
                g += v2(value[0]/h, value[1]/h)
                a += v2(direction[0]*value[2] + direction[1]*value[4], direction[0]*value[3] + direction[1]*value[5])
            return g, a

        @wp.func
        def morris(x: vec, h: real, e: int, vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec),
                   starts: wp.array(dtype=int), centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                   plan: MorrisPlan, normal: vec, status: wp.array(dtype=int)):
            total = v4()
            for side in range(starts[e], starts[e+1]):
                a, b = facets[side, 0], facets[side, 1]
                p, r, tangent, height = coordinates(x, h, a, b)
                value, _ = morris_edge(p, r, tangent, plan, real(0.), MorrisValues(), MorrisValues(), int(5), height)
                second = (normal[0]*normal[0]*value[2] + real(2.)*normal[0]*normal[1]*value[3]
                          + normal[1]*normal[1]*value[4])
                total += v4(occupancy_edge(x, h, a, b, real(1.)), value[0]/h, value[1]/h, second)
            return total

    return gradient, morris


@lru_cache(None)
def kernels(precision, kind, kernel, outside, periodic):
    from ._device_polygon import full_moment
    api = functions(precision)
    real, vec = api.real, api.vec
    v2 = wp.vec2 if precision == 'float32' else wp.vec2d
    v4 = wp.vec4 if precision == 'float32' else wp.vec4d
    gradient, morris = _pairs(precision, kind, kernel, outside, periodic)
    grad_api, morris_api = _apis(precision, kind, kernel)
    GradPlan = EmptyPlan if kind != 'edges' else grad_api.Plan
    MorrisPlan = EmptyPlan if kind != 'edges' else morris_api.Plan
    cavity = kind == 'discs' and outside
    full_xx = float(full_moment(RIGID_MORRIS_REQUESTS[3], kernel))
    full_yy = float(full_moment(RIGID_MORRIS_REQUESTS[5], kernel))

    from ._periodic_images import image_iterator
    next_image = image_iterator(precision)

    @wp.func
    def winding(x: vec, facets: wp.array2d(dtype=vec), first: int, last: int):
        # Winding number of one body's directed edges, with the limiting
        # angular occupancy on an edge or vertex.
        count = int(0)
        boundary = bool(False)
        for f in range(first, last):
            a = facets[f, 0]-x
            b = facets[f, 1]-x
            d = b-a
            cross = d[0]*(-a[1])-d[1]*(-a[0])
            if a[1] <= real(0) and b[1] > real(0) and cross > real(0):
                count += 1
            if b[1] <= real(0) and a[1] > real(0) and cross < real(0):
                count -= 1
            if cross == real(0) and wp.dot(a, b) <= real(0):
                boundary = True
        value = real(count)
        if boundary:
            angle, residual = real(0), real(0)
            for f in range(first, last):
                a = facets[f, 0]-x
                b = facets[f, 1]-x
                cross = a[0]*b[1]-a[1]*b[0]
                if cross != real(0):
                    term = wp.atan2(cross, wp.dot(a, b))-residual
                    updated = angle+term
                    residual = (updated-angle)-term
                    angle = updated
            value = angle/real(wp.static(2.*3.141592653589793))
        return value

    @wp.func
    def body_range(i: int, body: int, offsets: wp.array(dtype=int), elements: wp.array(dtype=int),
                   owner: wp.array(dtype=int)):
        first, last = int(offsets[i]), int(offsets[i+1])
        lo, hi = int(first), int(last)
        while lo < hi:
            mid = lo+(hi-lo)//2
            if owner[elements[mid]] < body:
                lo = mid+1
            else:
                hi = mid
        end = int(lo)
        while end < last and owner[elements[end]] == body:
            end += 1
        return lo, end

    @wp.func
    def torque(value: v2, lever: vec):
        return vec(value[0], value[1], lever[0]*value[1]-lever[1]*value[0])

    @wp.func
    def body_gradient(i: int, body: int, q: wp.array(dtype=vec), h: wp.array(dtype=real), offsets: wp.array(dtype=int),
                      elements: wp.array(dtype=int), shifts: wp.array(dtype=vec), owner: wp.array(dtype=int),
                      vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                      centers: wp.array(dtype=vec), radii: wp.array(dtype=real), ranges: wp.array2d(dtype=int),
                      periods: wp.array(dtype=vec), plan: GradPlan, centres: wp.array2d(dtype=real),
                      direction: vec, status: wp.array(dtype=int)):
        c = vec(centres[body, 0], centres[body, 1], real(0.))
        G, A = vec(real(0.)), vec(real(0.))
        if wp.static(cavity):
            g, a = gradient(q[i], h[i], 0, vertices, facets, starts, centers, radii, plan, direction, status)
            return torque(g, q[i]-c), torque(a, q[i]-c)
        lo, hi = body_range(i, body, offsets, elements, owner)
        for slot in range(lo, hi):
            x = q[i]-shifts[slot]
            g, a = gradient(x, h[i], elements[slot], vertices, facets, starts, centers, radii, plan, direction, status)
            G += torque(g, x-c)
            A += torque(a, x-c)
        if wp.static(kind == 'edges'):
            # The image containing the query point adds the whole-support
            # identity first-gradient tensor, weighted by its winding number.
            first, last = starts[ranges[body, 0]], starts[ranges[body, 1]]
            valid, index, shift = next_image(q[i], periods, wp.vec2i(0), True)
            while valid:
                x = q[i]-shift
                inside = winding(x, facets, first, last)
                if inside < real(0.) or inside > real(1.):
                    wp.atomic_max(status, 0, 4)
                A += inside*torque(v2(direction[0], direction[1]), x-c)
                valid, index, shift = next_image(q[i], periods, index, False)
            if wp.static(outside):
                G = -G
                A = torque(v2(direction[0], direction[1]), q[i]-c) - A
        return G, A

    @wp.kernel(module='unique', enable_backward=False)
    def coefficients(q: wp.array(dtype=vec), h: wp.array(dtype=real), offsets: wp.array(dtype=int),
                     elements: wp.array(dtype=int), shifts: wp.array(dtype=vec), owner: wp.array(dtype=int),
                     vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                     centers: wp.array(dtype=vec), radii: wp.array(dtype=real), plan: GradPlan,
                     centres: wp.array2d(dtype=real), row_offsets: wp.array(dtype=wp.int64),
                     status: wp.array(dtype=int), out: wp.array(dtype=vec)):
        i = wp.tid()
        if status[0] != 0:
            return
        slot = offsets[i]
        row = int(row_offsets[i])
        while slot < offsets[i+1]:
            body = owner[elements[slot]]
            c = vec(centres[body, 0], centres[body, 1], real(0))
            G = vec(real(0))
            while slot < offsets[i+1]:
                e = elements[slot]
                if owner[e] != body:
                    break
                x = q[i]-shifts[slot]
                g, _ = gradient(x, h[i], e, vertices, facets, starts, centers, radii, plan, vec(real(0)), status)
                G += torque(g, x-c)
                slot += 1
            if wp.static(kind == 'edges' and outside):
                G = -G
            if not wp.isfinite(G):
                wp.atomic_max(status, 0, 6)
            out[row] = G
            row += 1

    @wp.kernel(module='unique', enable_backward=False)
    def moments(q: wp.array(dtype=vec), h: wp.array(dtype=real), offsets: wp.array(dtype=int),
                elements: wp.array(dtype=int), shifts: wp.array(dtype=vec), owner: wp.array(dtype=int),
                vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                centers: wp.array(dtype=vec), radii: wp.array(dtype=real), ranges: wp.array2d(dtype=int),
                periods: wp.array(dtype=vec), plan: GradPlan, centres: wp.array2d(dtype=real),
                body: int, direction: wp.array(dtype=real), packing: real, status: wp.array(dtype=int),
                out: wp.array2d(dtype=real)):
        i = wp.tid()
        d = vec(direction[0], direction[1], real(0.))
        if not wp.isfinite(d[0]) or not wp.isfinite(d[1]):
            wp.atomic_max(status, 0, 5)
        G, A = body_gradient(i, body, q, h, offsets, elements, shifts, owner, vertices, facets, starts, centers,
                             radii, ranges, periods, plan, centres, d, status)
        for j in range(3):
            out[i, j] = packing*G[j]
            out[i, j+3] = packing*A[j]

    @wp.kernel(module='unique', enable_backward=False)
    def selected_morris(q: wp.array(dtype=vec), h: wp.array(dtype=real), offsets: wp.array(dtype=int),
                        elements: wp.array(dtype=int), shifts: wp.array(dtype=vec), owner: wp.array(dtype=int),
                        vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                        centers: wp.array(dtype=vec), radii: wp.array(dtype=real), ranges: wp.array2d(dtype=int),
                        plan: MorrisPlan, body: int, selected: wp.array(dtype=int), normals: wp.array(dtype=vec),
                        images: wp.array(dtype=vec), occupancy: wp.array(dtype=real), packing: real,
                        include_selected: bool, status: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        # Row: packed total occupancy, [selected image occupancy], the two first
        # Morris moments (1/L) and the second moment along the contact normal.
        i = wp.tid()
        for j in range(out.shape[1]):
            out[i, j] = real(0.)
        if selected[i] != body:
            return
        image, normal = images[i], normals[i]
        total = v4()
        if wp.static(cavity):
            total = morris(q[i], h[i], 0, vertices, facets, starts, centers, radii, plan, normal, status)
        else:
            lo, hi = body_range(i, body, offsets, elements, owner)
            for slot in range(lo, hi):
                if shifts[slot] == image:
                    total += morris(q[i]-image, h[i], elements[slot], vertices, facets, starts, centers, radii,
                                    plan, normal, status)
            if wp.static(kind == 'edges'):
                inside = winding(q[i]-image, facets, starts[ranges[body, 0]], starts[ranges[body, 1]])
                if inside < real(0.) or inside > real(1.):
                    wp.atomic_max(status, 0, 4)
                total[0] += inside
                total[3] += inside*(normal[0]*normal[0]*real(wp.static(full_xx))
                                    + normal[1]*normal[1]*real(wp.static(full_yy)))
                if wp.static(outside):
                    full = v4(real(1), real(0), real(0), normal[0]*normal[0]*real(wp.static(full_xx))
                              + normal[1]*normal[1]*real(wp.static(full_yy)))
                    total = full-total
        column = int(0)
        out[i, 0] = packing*occupancy[i]
        if include_selected:
            out[i, 1] = total[0]
            column = 1
        out[i, column+1] = total[1]
        out[i, column+2] = total[2]
        out[i, column+3] = total[3]

    return SimpleNamespace(coefficients=coefficients, moments=moments, morris=selected_morris)


@lru_cache(None)
def contractions(precision, lanes):
    api = functions(precision)
    real, vec = api.real, api.vec

    @wp.kernel(module='unique', enable_backward=False)
    def forward(offsets: wp.array(dtype=wp.int64), owners: wp.array(dtype=int), coefficients: wp.array(dtype=vec),
                controls: wp.array2d(dtype=real), packing: real, quadratic: bool, status: wp.array(dtype=int),
                out: wp.array(dtype=real)):
        i = wp.tid()
        total = out[i]
        if status[0] == 0:
            for row in range(int(offsets[i]), int(offsets[i+1])):
                b = owners[row]
                g = packing*coefficients[row]
                value = vec(controls[b, 0], controls[b, 1], controls[b, 2])
                if quadratic:
                    value = wp.cw_mul(value, g)
                total += wp.dot(g, value)
        out[i] = total

    @wp.func
    def lower_bound(keys: wp.array(dtype=wp.int64), body: int):
        key = wp.int64(body)*wp.int64(keys.shape[0])
        lo, hi = int(0), keys.shape[0]
        while lo < hi:
            mid = lo+(hi-lo)//2
            if keys[mid] < key:
                lo = mid+1
            else:
                hi = mid
        return lo

    @wp.kernel(module='unique', enable_backward=False)
    def transpose(members: wp.array(dtype=int), keys: wp.array(dtype=wp.int64), reverse: wp.array(dtype=int),
                  queries: wp.array(dtype=int), coefficients: wp.array(dtype=vec), weights: wp.array(dtype=real),
                  packing: real, status: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        member, lane = wp.tid()
        body = members[member]
        begin, end = lower_bound(keys, body), lower_bound(keys, body+1)
        total, error = vec(real(0.)), vec(real(0.))
        for k in range(begin+lane, end, wp.static(lanes)):
            row = reverse[k]
            value = (packing*coefficients[row])*weights[queries[row]]
            updated = total+value
            for j in range(3):
                if wp.abs(total[j]) >= wp.abs(value[j]):
                    error[j] += (total[j]-updated[j])+value[j]
                else:
                    error[j] += (value[j]-updated[j])+total[j]
            total = updated
        total += error
        for axis in range(wp.static(3)):
            if wp.static(lanes == 1):
                out[body, axis] = total[axis]
            else:
                reduced = wp.tile_sum(wp.tile(total[axis]))[0]
                if lane == 0:
                    out[body, axis] = reduced

    return SimpleNamespace(forward=forward, transpose=transpose)


@wp.kernel(enable_backward=False)
def count_rows(pair_offsets: wp.array(dtype=int), elements: wp.array(dtype=int), owner: wp.array(dtype=int),
               counts: wp.array(dtype=wp.int64)):
    query = wp.tid()
    previous = int(-1)
    count = int(0)
    for slot in range(pair_offsets[query], pair_offsets[query+1]):
        body = owner[elements[slot]]
        if body != previous:
            count += 1
            previous = body
    counts[query] = wp.int64(count)


@wp.kernel(enable_backward=False)
def fill_rows(pair_offsets: wp.array(dtype=int), elements: wp.array(dtype=int), owner: wp.array(dtype=int),
              offsets: wp.array(dtype=wp.int64), queries: wp.array(dtype=int), bodies: wp.array(dtype=int)):
    query = wp.tid()
    row = int(offsets[query])
    previous = int(-1)
    for slot in range(pair_offsets[query], pair_offsets[query+1]):
        body = owner[elements[slot]]
        if body != previous:
            queries[row] = query
            bodies[row] = body
            previous = body
            row += 1


class ProjectionRows:
    """Query CSR over distinct bodies in the sorted query-element adjacency."""
    def __init__(self, item, n, vec):
        from warpSPHCore.radiusSearch.compactHash._warp_integer import Scan64
        self.device = item.search.device
        self.policy = item.search.capacity_policy
        self.vec = vec
        self.counts = wp.zeros(n+1, dtype=wp.int64, device=self.device)
        self.scan = Scan64(n+1, self.device)
        self.offsets = self.scan.output
        self.capacity = None

    def update(self, item):
        from warpSPHCore.radiusSearch.compactHash._warp_integer import StablePairs
        from ._resident_search import fit_capacity, _reverse_keys
        batch = item.batch
        n = batch.query_count
        inputs = [batch.offsets, batch.pe, item.group.owner]
        if n:
            wp.launch(count_rows, n, [*inputs, self.counts], device=self.device)
        self.scan.run(self.counts)
        capacity = fit_capacity(self.policy, self.offsets, self.capacity)
        if self.capacity != capacity:
            self.queries = wp.empty(capacity, dtype=int, device=self.device)
            self.bodies = wp.empty_like(self.queries)
            self.coefficients = wp.empty(capacity, dtype=self.vec, device=self.device)
            self.reverse = StablePairs(capacity, self.device)
            self.capacity = capacity
        if n:
            wp.launch(fill_rows, n, [*inputs, self.offsets, self.queries, self.bodies], device=self.device)
        if capacity:
            wp.launch(_reverse_keys, capacity, [self.bodies, self.offsets[n:], batch.neighbors.status,
                      self.reverse.keys[0], self.reverse.values[0]], device=self.device)
            self.reverse.run()
