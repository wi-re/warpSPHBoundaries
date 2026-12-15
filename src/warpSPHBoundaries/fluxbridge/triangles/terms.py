"""Analytic terms of triangle area elements."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..edges.affine_trace import segment_affine_trace
from ..edges.angular_moments import projected_affine_edge, projected_affine_origin
from ..edges.kernel_trace import segment_kernel_flux
from ..edges.laplacian import segment_first_laplacian_flux, segment_laplacian_flux
from ..edges.coverage import area_share, cone_trace, sector_edge
from ..edges.occupancy import (LocalContour, directed_edge_chart, observe_contact_edge, occupied_angle,
                               occupancy_interval, signed_chord_angle)
from ..edges.spatial_moments import segment_first_mass_flux
from ..edges.tensile_trace import tensile_edge_flux
from ..types.geometry import mat22, vec2
from ..types.terms import Term
from .search import cross


# Requests this discretization evaluates for every supported kernel and support.
TERMS = frozenset({Term.cover_vector, Term.sector_area, Term.kernel_gradient, Term.kernel_laplacian, Term.affine_gradient_trace,
                   Term.kernel_first_moment, Term.laplacian_first_moment, Term.projected_affine, Term.kernel_occupancy,
                   Term.kernel_tensile_gradient})
TERM_KERNELS = {Term.kernel_occupancy: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4}),
                Term.kernel_tensile_gradient: frozenset({KernelFunctions.Wendland4})}


@wp.func
def triangle_tensile_gradient(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                              element: int, kernel: wp.int32) -> vec2:
    if kernel != wp.static(KernelFunctions.Wendland4.value):
        return vec2(scalar_t(wp.nan))
    a, b, c = points[element, 0], points[element, 1], points[element, 2]
    orientation = wp.sign(cross(b-a, c-a))
    if orientation == scalar_t(0):
        return vec2(scalar_t(0))
    flux = (tensile_edge_flux(query, a, b, support, False) + tensile_edge_flux(query, b, c, support, False)
            + tensile_edge_flux(query, c, a, support, False))
    return -flux * (orientation * eval_C_d(2, kernel) / (scalar_t(5)*support))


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
def triangle_projected_affine(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                              element: int, kernel: wp.int32, value: vec2, gradient: mat22) -> vec2:
    """Contract P2 and P3 over a triangle, with y measured from the query."""
    a, b, c = vec2(points[element, 0]), vec2(points[element, 1]), vec2(points[element, 2])
    area = cross(b-a, c-a)
    if area == scalar_t(0):
        return vec2(scalar_t(0))
    if area < scalar_t(0):
        b, c = c, b
    grad_unit = support * gradient
    result = (projected_affine_edge(query, a, b, support, kernel, value, grad_unit)
              + projected_affine_edge(query, b, c, support, kernel, value, grad_unit)
              + projected_affine_edge(query, c, a, support, kernel, value, grad_unit))
    # Strictly exterior queries need no angular moment, including those
    # arbitrarily close to a face. The signed compact edge shares suffice.
    d0, d1, d2 = cross(a-query,b-query), cross(b-query,c-query), cross(c-query,a-query)
    if d0 >= scalar_t(0) and d1 >= scalar_t(0) and d2 >= scalar_t(0):
        contour = LocalContour()
        angle = scalar_t(2) * wp.atan2(scalar_t(0), scalar_t(-1))
        if d0 == scalar_t(0) or d1 == scalar_t(0) or d2 == scalar_t(0):
            contour = observe_contact_edge(contour, query, a, b, support)
            contour = observe_contact_edge(contour, query, b, c, support)
            contour = observe_contact_edge(contour, query, c, a, support)
            angle = occupied_angle(contour, True)
        result += projected_affine_origin(contour, angle, kernel, value, grad_unit)
    return -eval_C_d(2, kernel) * result / (support * support)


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


@wp.func
def triangle_kernel_first_moment(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                                 element: int, kernel: wp.int32) -> vec2:
    a, b, c = points[element, 0], points[element, 1], points[element, 2]
    orientation = cross(b - a, c - a)
    if orientation == scalar_t(0):
        return vec2(scalar_t(0))
    flux = (segment_first_mass_flux(query, a, b, support, kernel)
            + segment_first_mass_flux(query, b, c, support, kernel)
            + segment_first_mass_flux(query, c, a, support, kernel))
    return flux * (wp.sign(orientation) * eval_C_d(2, kernel) * support)


@wp.func
def triangle_laplacian_first_moment(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                                    element: int, kernel: wp.int32) -> vec2:
    a, b, c = points[element, 0], points[element, 1], points[element, 2]
    orientation = cross(b - a, c - a)
    if orientation == scalar_t(0):
        return vec2(scalar_t(0))
    flux = (segment_first_laplacian_flux(query, a, b, support, kernel)
            + segment_first_laplacian_flux(query, b, c, support, kernel)
            + segment_first_laplacian_flux(query, c, a, support, kernel))
    return flux * (wp.sign(orientation) * eval_C_d(2, kernel) / support)


@wp.func
def triangle_support(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                     element: int, kernel: wp.int32, complete: bool):
    """Occupied angle fraction minus compact radial tail flux."""
    a, b, c = points[element, 0], points[element, 1], points[element, 2]
    area = cross(b - a, c - a)
    zero = scalar_t(0)
    if area == zero:
        return zero, vec2(zero), zero
    orientation = wp.sign(area)
    da, a0, a1, ta = directed_edge_chart(query, a, b, support)
    db, b0, b1, tb = directed_edge_chart(query, b, c, support)
    dc, c0, c1, tc = directed_edge_chart(query, c, a, support)
    inside = wp.min(orientation * da, wp.min(orientation * db, orientation * dc))
    base = zero
    if inside > zero:
        base = scalar_t(1)
    elif inside == zero:
        angle = (signed_chord_angle(da, a0, a1) + signed_chord_angle(db, b0, b1)
                 + signed_chord_angle(dc, c0, c1))
        base = orientation * angle / (scalar_t(2) * wp.atan2(zero, scalar_t(-1)))
    flux = (occupancy_interval(da, a0, a1, kernel) + occupancy_interval(db, b0, b1, kernel)
            + occupancy_interval(dc, c0, c1, kernel))
    cover = vec2(zero)
    occupied = zero
    if complete:
        tangent = ta * cone_trace(da, a0, a1) + tb * cone_trace(db, b0, b1) + tc * cone_trace(dc, c0, c1)
        cover = vec2(tangent[1], -tangent[0]) * (orientation * support * support)
        correction = area_share(da, a0, a1) + area_share(db, b0, b1) + area_share(dc, c0, c1)
        occupied = (base * wp.atan2(zero, scalar_t(-1)) + orientation * correction) * support * support
    return base - orientation * flux, cover, occupied


@wp.func
def triangle_kernel_occupancy(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
                              element: int, kernel: wp.int32) -> scalar_t:
    mass, direction, area = triangle_support(query, support, points, element, kernel, False)
    return mass


@wp.func
def triangle_cover_vector(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2), element: int) -> vec2:
    """Integral of unit(query-y) dA, using the compact flux (h-r) on the contour."""
    sign = wp.sign(cross(points[element, 1] - points[element, 0], points[element, 2] - points[element, 0]))
    value = vec2(scalar_t(0))
    for i in range(3):
        d, lo, hi, tangent = directed_edge_chart(query, points[element, i], points[element, (i + 1) % 3], support)
        value += vec2(tangent[1], -tangent[0]) * cone_trace(d, lo, hi)
    return value * (sign * support * support)


@wp.func
def triangle_sector_area(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2), element: int,
                        axis: vec2, sine: scalar_t, cosine: scalar_t) -> scalar_t:
    sign = wp.sign(cross(points[element, 1] - points[element, 0], points[element, 2] - points[element, 0]))
    area = scalar_t(0)
    for i in range(3):
        d, lo, hi, tangent = directed_edge_chart(query, points[element, i], points[element, (i + 1) % 3], support)
        area += sector_edge(d, lo, hi, tangent, axis, sine, cosine, True)
    return area * (sign * support * support)
