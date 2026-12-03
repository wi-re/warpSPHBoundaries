"""Analytic terms of triangle area elements."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..edges.affine_trace import segment_affine_trace
from ..edges.kernel_trace import segment_kernel_flux
from ..edges.laplacian import segment_laplacian_flux
from ..types.geometry import mat22, vec2
from ..types.terms import Term
from .search import cross


# Requests this discretization evaluates for every supported kernel and support.
TERMS = frozenset({Term.kernel_gradient, Term.kernel_laplacian, Term.affine_gradient_trace})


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
    flux = (segment_kernel_flux(query, a, b, support, kernel)
            + segment_kernel_flux(query, b, c, support, kernel)
            + segment_kernel_flux(query, c, a, support, kernel))
    return -flux * (wp.sign(signed_area) * eval_C_d(2, kernel) / support)


@wp.func
def triangle_kernel_laplacian(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                              element: int, kernel: wp.int32) -> scalar_t:
    """Integral of the kernel Laplacian over the triangle, for the query.

    L_0 = integral of Delta_x W(x - y, h) dy over the triangle within the
    support. W and W_r vanish on the support boundary, so L_0 is the sum
    over the edges of d_e times the line integral of W_r / r, with d_e the
    edge's height along its outward normal. Units are 1/length^2.
    """
    a = points[element, 0]
    b = points[element, 1]
    c = points[element, 2]
    signed_area = cross(b - a, c - a)
    if signed_area == scalar_t(0):
        return scalar_t(0)
    flux = (segment_laplacian_flux(query, a, b, support, kernel)
            + segment_laplacian_flux(query, b, c, support, kernel)
            + segment_laplacian_flux(query, c, a, support, kernel))
    return flux * (wp.sign(signed_area) * eval_C_d(2, kernel) / (support * support))


@wp.func
def triangle_affine_trace(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                          element: int, kernel: wp.int32) -> mat22:
    """C - λI of the triangle for the query: minus the boundary integral of y W n^T.

    C_jk = integral of y_j y_k K_1 over the triangle within the support and
    λ the integral of W; K_1 y_k = -d_k W gives C_jk = δ_jk λ - the
    boundary integral of y_j W n_k. Dimensionless and symmetric.
    """
    a = points[element, 0]
    b = points[element, 1]
    c = points[element, 2]
    signed_area = cross(b - a, c - a)
    if signed_area == scalar_t(0):
        return mat22(scalar_t(0))
    trace = (segment_affine_trace(query, a, b, support, kernel)
             + segment_affine_trace(query, b, c, support, kernel)
             + segment_affine_trace(query, c, a, support, kernel))
    return trace * (wp.sign(signed_area) * eval_C_d(2, kernel))
