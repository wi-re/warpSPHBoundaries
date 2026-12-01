"""Analytic terms of directed polygon boundary edges.

The solid lies on the left of each directed edge, so closed solid bodies
run counter-clockwise and the outward normal is the edge's right normal.
"""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..edges.kernel_trace import segment_kernel_flux
from ..types.geometry import vec2


@wp.func
def edge_kernel_gradient(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                         element: int, kernel: wp.int32) -> vec2:
    """This edge's share of the integral of the kernel gradient over the solid.

    By the divergence theorem the solid's G is minus the sum over its
    boundary edges of W times the outward normal. W vanishes on the support
    boundary, so each edge contributes on its own.
    """
    flux = segment_kernel_flux(query, points[element, 0], points[element, 1], support, kernel)
    return -flux * (eval_C_d(2, kernel) / support)
