"""Analytic terms of triangle area elements."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..math.segments import segment_kernel_integral
from ..types.geometry import vec2
from .search import cross


@wp.func
def _outward_flux(query: vec2, p: vec2, q: vec2, orientation: scalar_t, support: scalar_t,
                  kernel: wp.int32) -> vec2:
    edge = q - p
    length = wp.length(edge)
    if length == scalar_t(0):
        return vec2(scalar_t(0), scalar_t(0))
    normal = vec2(edge[1], -edge[0]) * (orientation / length)
    return normal * segment_kernel_integral(query, p, q, support, kernel)


@wp.func
def triangle_kernel_gradient(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                             element: int, kernel: wp.int32) -> vec2:
    """Integral of the kernel gradient over the triangle, for the query.

    G = integral of grad_x W(x - y, h) dy over the triangle within the
    support. W vanishes on the support boundary, so G is minus the boundary
    integral of W times the outward normal over the triangle's edges.
    """
    a = points[element, 0]
    b = points[element, 1]
    c = points[element, 2]
    signed_area = cross(b - a, c - a)
    if signed_area == scalar_t(0):
        return vec2(scalar_t(0), scalar_t(0))
    orientation = wp.sign(signed_area)
    flux = (_outward_flux(query, a, b, orientation, support, kernel)
            + _outward_flux(query, b, c, orientation, support, kernel)
            + _outward_flux(query, c, a, orientation, support, kernel))
    scale = eval_C_d(2, kernel) / support
    return -flux * scale
