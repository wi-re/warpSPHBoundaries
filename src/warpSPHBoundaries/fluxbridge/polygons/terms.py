"""Analytic terms of directed polygon boundary edges.

The solid lies on the left of each directed edge, so closed solid bodies
run counter-clockwise and the outward normal is the edge's right normal.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..edges.affine_trace import segment_affine_trace
from ..edges.kernel_trace import segment_kernel_flux
from ..edges.laplacian import segment_first_laplacian_flux, segment_laplacian_flux
from ..edges.spatial_moments import segment_first_mass_flux
from ..edges.tensile_trace import tensile_edge_flux
from ..types.geometry import mat22, vec2
from ..types.terms import Term


# Requests this discretization evaluates for every supported kernel and support.
TERMS = frozenset({Term.kernel_gradient, Term.kernel_laplacian, Term.affine_gradient_trace,
                   Term.kernel_first_moment, Term.laplacian_first_moment, Term.kernel_tensile_gradient})
TERM_KERNELS = {Term.kernel_tensile_gradient: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4})}


@wp.func
def edge_tensile_gradient(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                          element: int, kernel: wp.int32) -> vec2:
    c2 = kernel == wp.static(KernelFunctions.Wendland2.value)
    if not c2 and kernel != wp.static(KernelFunctions.Wendland4.value):
        return vec2(scalar_t(wp.nan))
    flux = tensile_edge_flux(query, points[element, 0], points[element, 1], support, c2)
    return -flux * (eval_C_d(2, kernel) / (scalar_t(5)*support))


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


@wp.func
def edge_kernel_laplacian(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                          element: int, kernel: wp.int32) -> scalar_t:
    """This edge's share of the integral of the kernel Laplacian over the solid.

    W and W_r vanish on the support boundary, so each edge contributes its
    height along the outward normal times the line integral of W_r / r.
    Units are 1/length^2.
    """
    flux = segment_laplacian_flux(query, points[element, 0], points[element, 1], support, kernel)
    return flux * (eval_C_d(2, kernel) / (support * support))


@wp.func
def edge_affine_trace(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                      element: int, kernel: wp.int32) -> mat22:
    """This edge's share of C - λI of the solid: minus its integral of y W n^T.

    Summed over the solid's boundary edges within the support the shares
    give C - λI. One edge's share is not symmetric. Dimensionless.
    """
    return segment_affine_trace(query, points[element, 0], points[element, 1], support,
                                kernel) * eval_C_d(2, kernel)


@wp.func
def edge_kernel_first_moment(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                             element: int, kernel: wp.int32) -> vec2:
    flux = segment_first_mass_flux(query, points[element, 0], points[element, 1], support, kernel)
    return flux * (eval_C_d(2, kernel) * support)


@wp.func
def edge_laplacian_first_moment(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                                element: int, kernel: wp.int32) -> vec2:
    flux = segment_first_laplacian_flux(query, points[element, 0], points[element, 1], support, kernel)
    return flux * (eval_C_d(2, kernel) / support)
