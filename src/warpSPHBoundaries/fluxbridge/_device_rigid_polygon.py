"""Source-image contractions for one compact body-local directed polygon."""
from functools import lru_cache

import warp as wp

from ._device_polygon import full_moment, kernels
from ._polygon_c6_power5 import scalar_edge
from ._polygon_power5 import ordinary_edge_coordinates
from .contract import RIGID_GRADIENT_REQUESTS as GRADIENT_REQUESTS, RIGID_MORRIS_REQUESTS as MORRIS_REQUESTS


def polygon_plan(precision, kernel, device, requests):
    """Prepare only the exact symbolic rows for this local edge action."""
    from .triangle_func import bind_plan, functions
    from .triangle_plan import compile_plan

    _, arrays = compile_plan(requests,kernel,False,boundary_edges=True)
    routes = tuple((arrays['terms'][i][0],column,arrays['terms'][i][1],i,0)
                   for column in range(len(requests))
                   for i in range(arrays['offsets'][column],arrays['offsets'][column+1]))
    api = functions(precision,kernel=kernel,boundary_edges=True,local_outputs=len(requests),
                    local_routes=routes,local_requests=requests)
    return api, bind_plan(api,arrays,device)


def gradient_function(precision, kernel, api, affine):
    return _gradient(precision,kernel,api.real,api.vec,api.Plan,api.direct_values,
                     api.direct_edge,api.multiply_add,affine)


def morris_function(precision, kernel, api, include_occupancy=True):
    return _morris(precision,kernel,api.real,api.vec,api.Plan,api.direct_values,
                   api.direct_edge,api.multiply_add,include_occupancy)


@lru_cache(None)
def _gradient(precision, kernel, real, vec, Plan, Values, edge, fma, affine):
    coordinates = ordinary_edge_coordinates(real,vec,fma)
    winding = kernels(precision).winding
    requested = len(GRADIENT_REQUESTS) if affine else 2

    @wp.func
    def with_torque(x: real, y: real, lever: vec):
        return vec(x,y,lever[0]*y-lever[1]*x)

    @wp.func
    def gradient(q: vec, h: real, first: int, last: int, facets: wp.array2d(dtype=vec),
                 starts: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                 plan: Plan, direction: vec, status: wp.array(dtype=int)):
        G, A = vec(real(0.)), vec(real(0.))
        G_error, A_error = vec(real(0.)), vec(real(0.))
        for slot in range(first,last):
            e = elements[slot]
            lever = q-shifts[slot]
            for side in range(starts[e],starts[e+1]):
                p,r,tangent,height = coordinates(lever,h,facets[side,0],facets[side,1])
                value,_ = edge(p,r,tangent,plan,real(0.),Values(),Values(),wp.static(requested),height)
                gradient_term = with_torque(value[0]/h,value[1]/h,lever)
                next_G = G+gradient_term
                for i in range(wp.static(3)):
                    if wp.abs(G[i]) >= wp.abs(gradient_term[i]):
                        G_error[i] += (G[i]-next_G[i])+gradient_term[i]
                    else:
                        G_error[i] += (gradient_term[i]-next_G[i])+G[i]
                G = next_G
                if wp.static(affine):
                    x = direction[0]*value[2]+direction[1]*value[4]
                    y = direction[0]*value[3]+direction[1]*value[5]
                    affine_term = with_torque(x,y,lever)
                    next_A = A+affine_term
                    for i in range(wp.static(3)):
                        if wp.abs(A[i]) >= wp.abs(affine_term[i]):
                            A_error[i] += (A[i]-next_A[i])+affine_term[i]
                        else:
                            A_error[i] += (affine_term[i]-next_A[i])+A[i]
                    A = next_A
        if wp.static(affine):
            # Compact image bounds place the query centre in at most the
            # nearest-centre image. That image contributes the whole-support
            # identity first-gradient tensor weighted by its winding.
            inside = winding(q,facets)
            if inside < real(0.) or inside > real(1.):
                wp.atomic_max(status,0,4)
            A += inside*with_torque(direction[0],direction[1],q)
        return G+G_error, A+A_error

    return gradient


@lru_cache(None)
def _morris(precision, kernel, real, vec, Plan, Values, edge, fma, include_occupancy):
    coordinates = ordinary_edge_coordinates(real,vec,fma)
    winding = kernels(precision).winding
    occupancy = scalar_edge(precision,kernel,power=1) if include_occupancy else None
    result = wp.vec4 if precision == 'float32' else wp.vec4d
    full_xx = full_moment(MORRIS_REQUESTS[3],kernel)
    full_yy = full_moment(MORRIS_REQUESTS[5],kernel)

    @wp.func
    def morris(q: vec, h: real, first: int, last: int, facets: wp.array2d(dtype=vec),
               starts: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
               plan: Plan, selected: bool, selected_shift: vec, normal: vec, status: wp.array(dtype=int)):
        total, correction = result(), result()
        if not selected:
            return total
        for slot in range(first,last):
            e = elements[slot]
            shift = shifts[slot]
            if not shift == selected_shift:
                continue
            for side in range(starts[e],starts[e+1]):
                point = q-shift
                a,b = facets[side,0],facets[side,1]
                p,r,tangent,height = coordinates(point,h,a,b)
                value,_ = edge(p,r,tangent,plan,real(0.),Values(),Values(),int(5),height)
                normal_second = (normal[0]*normal[0]*value[2]+real(2.)*normal[0]*normal[1]*value[3]
                                 +normal[1]*normal[1]*value[4])
                mass = real(0.)
                if wp.static(include_occupancy):
                    # The support-tail flux preserves the small occupancy of a
                    # clipped image before the signed polygon sum.
                    mass = occupancy(point,h,a,b,real(1.))
                item = result(mass,value[0]/h,value[1]/h,normal_second)
                updated = total+item
                for i in range(wp.static(4)):
                    if wp.abs(total[i]) >= wp.abs(item[i]):
                        correction[i] += (total[i]-updated[i])+item[i]
                    else:
                        correction[i] += (item[i]-updated[i])+total[i]
                total = updated
        if selected_shift == vec(real(0.)):
            inside = winding(q,facets)
            if inside < real(0.) or inside > real(1.):
                wp.atomic_max(status,0,4)
            if wp.static(include_occupancy):
                total[0] += inside
            total[3] += inside*(normal[0]*normal[0]*real(wp.static(full_xx))
                                +normal[1]*normal[1]*real(wp.static(full_yy)))
        return total+correction

    return morris
