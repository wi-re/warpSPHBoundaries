"""Elementary research evaluator for the W and -W_r/r traces of one 3D face.

Coordinates use the query origin and unit support. Both profiles use the
same knot intersections and elementary endpoint terms. See polyhedral-moments.md.
"""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers

from .edge import edge_moments, vec2, vec3


@wp.func
def edge_layer(a: scalar_t, w: scalar_t, lo: scalar_t, hi: scalar_t,
               layers: KernelLayers, layer: int) -> vec2:
    values = edge_moments(a,w,lo,hi,layers,layer,False)
    return vec2(values[0],values[1])


@wp.func
def face_traces(p0: vec3, p1: vec3, p2: vec3, q: vec3, kernel: int) -> vec2:
    normal = wp.normalize(wp.cross(p1-p0, p2-p0))
    a = wp.abs(wp.dot(p0-q, normal))
    if a >= scalar_t(1):
        return vec2(scalar_t(0))
    layers = kernel_layers(kernel)
    result = vec2(scalar_t(0))
    exterior = bool(False)
    min_dist2 = scalar_t(1)
    p = p0
    for side in range(3):
        end = p1
        if side == 1:
            end = p2
        elif side == 2:
            end = p0
        tangent = wp.normalize(end-p)
        w = wp.dot(p-q, wp.cross(tangent, normal))
        lo = wp.dot(p-q, tangent)
        hi = wp.dot(end-q, tangent)
        exterior = exterior or w < scalar_t(0)
        t = wp.clamp(scalar_t(0), lo, hi)
        min_dist2 = wp.min(min_dist2, a*a+w*w+t*t)
        for layer in range(layers.count):
            result += edge_layer(a,w,lo,hi,layers,layer)
        p = end
    if exterior and min_dist2 >= scalar_t(1):
        return vec2(scalar_t(0))
    return result * eval_C_d(3,kernel)


@wp.kernel(enable_backward=False)
def face_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
              kernel: int, values: wp.array(dtype=vec2)):
    i = wp.tid()
    values[i] = face_traces(points[0],points[1],points[2],queries[i],kernel)
