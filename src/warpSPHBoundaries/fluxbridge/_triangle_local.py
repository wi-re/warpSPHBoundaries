"""Shared local analytic functions and typed guards; no fluid scheme policy."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._triangle_direct_jets import functions

@lru_cache(None)
def kernels(precision,power):
    if power == 3:
        from ._triangle_cubic_material import functions as cubic_functions
        api = cubic_functions(precision)
    else:
        api = functions(precision, power)
    real, vec = api.real, api.vec
    vec3 = wp.vec3 if precision == 'float32' else wp.vec3d
    radial, norm = {
        3: ((1., -3., 3., -1.), 3.6378272706718934),
        4: ((1., 4., 0., 0.), 2.2281692032865346),
        6: ((1., 6., 35./3., 0.), 2.864788975654116),
        8: ((1., 8., 25., 32.), 3.5468815889050967),
    }[power]
    coefficients = api.polynomial(*radial)
    normalization = real(norm)
    from ._triangle_sector import functions as geometry_functions
    geometry_api=geometry_functions(precision)

    @wp.func
    def pair(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3),
             shifts: wp.array(dtype=vec3), qi: int, e: int, p: int):
        a = vec(vertices[e, 0, 0], vertices[e, 0, 1])
        b = vec(vertices[e, 1, 0], vertices[e, 1, 1])
        c = vec(vertices[e, 2, 0], vertices[e, 2, 1])
        q = vec(positions[qi][0]-shifts[p][0], positions[qi][1]-shifts[p][1])
        return a, b, c, q

    @wp.kernel(module='unique', enable_backward=False)
    def guard(positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
              offsets: wp.array(dtype=int), elements: wp.array(dtype=int), queries: wp.array(dtype=int),
              shifts: wp.array(dtype=vec3), live: wp.array(dtype=wp.int64), count: int,
              geometry_status: wp.array(dtype=int), search_status: wp.array(dtype=int),
              generation: wp.array(dtype=wp.int64), saved_generation: wp.array(dtype=wp.int64),
              search_generation: wp.array(dtype=wp.int64), saved_search: wp.array(dtype=wp.int64),
              status: wp.array(dtype=int)):
        i = wp.tid()
        if i == 0:
            wp.atomic_max(status, 0, geometry_status[0])
            wp.atomic_max(status, 0, search_status[0])
            if generation[0] != saved_generation[0] or search_generation[0] != saved_search[0]:
                wp.atomic_max(status, 0, 7)
            if live[0] < wp.int64(0) or live[0] > wp.int64(elements.shape[0]):
                wp.atomic_max(status, 0, 2)
            if offsets[0] != 0 or wp.int64(offsets[positions.shape[0]]) != live[0]:
                wp.atomic_max(status, 0, 2)
        if i < positions.shape[0]:
            valid = wp.isfinite(positions[i][0]) and wp.isfinite(positions[i][1]) and positions[i][2] == real(0.)
            valid = valid and wp.isfinite(supports[i]) and supports[i] > real(0.)
            valid = valid and offsets[i] >= 0 and offsets[i+1] >= offsets[i] and wp.int64(offsets[i+1]) <= live[0]
            if not valid: wp.atomic_max(status, 0, 5)
        if wp.int64(i) < live[0] and i < elements.shape[0]:
            valid = elements[i] >= 0 and elements[i] < count
            qi=queries[i]
            valid=valid and qi>=0 and qi<positions.shape[0]
            if qi>=0 and qi<positions.shape[0]:valid=valid and offsets[qi]<=i and i<offsets[qi+1]
            valid = valid and wp.isfinite(shifts[i][0]) and wp.isfinite(shifts[i][1]) and shifts[i][2] == real(0.)
            if not valid: wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def finite(values: wp.array(dtype=real), status: wp.array(dtype=int), positive: bool, nonnegative: bool):
        value = values[wp.tid()]
        if not wp.isfinite(value) or (positive and value <= real(0.)) or (nonnegative and value < real(0.)):
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def result_finite(values: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0]==0 and not wp.isfinite(values[wp.tid()]):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(values: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] != 0: values[wp.tid()] = real(wp.nan)

    @wp.kernel(module='unique', enable_backward=False)
    def body_guard(owners: wp.array(dtype=int), bodies: int, status: wp.array(dtype=int)):
        e = wp.tid()
        if owners[e] < 0 or owners[e] >= bodies: wp.atomic_max(status, 0, 5)

    return SimpleNamespace(**locals())


def validate_batch(batch,status):
    """Validate live shared adjacency on device before local indexing."""
    ev=batch.evaluator;n=batch.neighbors;g=ev.geometry;s=n.search
    s.validate_bindings()
    k=kernels(ev.precision,{'cubic':3,'w2':4,'w4':6,'w6':8}[ev.kernel])
    wp.launch(k.guard,max(1,batch.query_count,batch.count),inputs=[batch.q,batch.h,batch.offsets,batch.pe,batch.pq,
        batch.shifts,n.live_count,g.element_count,g.status,s.status,g.generation,n.geometry_generation,
        s.generation,n.search_generation,status],device=ev.device)
