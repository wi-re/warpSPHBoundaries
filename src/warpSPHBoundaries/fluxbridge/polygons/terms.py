"""Analytic terms of directed polygon boundary edges.

The solid lies on the left of each directed edge, so closed solid bodies
run counter-clockwise and the outward normal is the edge's right normal.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..contact import body_contour
from ..edges.affine_trace import segment_affine_trace
from ..edges.coverage import area_share, cone_trace, sector_edge
from ..edges.kernel_trace import segment_kernel_flux
from ..edges.laplacian import segment_first_laplacian_flux, segment_laplacian_flux
from ..edges.occupancy import directed_edge_chart, occupied_angle, occupancy_interval
from ..edges.spatial_moments import segment_first_mass_flux
from ..edges.tensile_trace import tensile_edge_flux
from ..interactions import element_interaction
from ..triangles.search import cross
from ..types.geometry import mat22, vec2
from ..types.interactions import ElementInteraction, InteractionRows
from ..types.terms import Term


# Requests this discretization evaluates for every supported kernel and support.
TERMS = frozenset({Term.cover_vector, Term.sector_area, Term.kernel_occupancy, Term.reflected_image,
                   Term.kernel_gradient, Term.kernel_laplacian, Term.affine_gradient_trace,
                   Term.kernel_first_moment, Term.laplacian_first_moment, Term.kernel_tensile_gradient})
TERM_KERNELS = {term: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4})
                for term in (Term.kernel_tensile_gradient, Term.kernel_occupancy)}


@wp.func
def _origin_angle(rows: InteractionRows, particle: int, hit: ElementInteraction,
                  axis: vec2, sine: scalar_t, cosine: scalar_t) -> scalar_t:
    """Assign the local solid angle to the first active edge of each body."""
    zero = scalar_t(0)
    previous = hit.candidate - 1
    while previous >= 0:
        other = element_interaction(rows, particle, previous)
        if other.body != hit.body:
            break
        if other.active:
            return zero
        previous -= 1
    contour, end = body_contour(rows, particle, hit)
    angle = occupied_angle(contour, False)
    if angle == zero or wp.dot(axis, axis) == zero:
        return angle
    half = wp.atan2(sine, cosine)
    if not contour.on_contour:
        return scalar_t(2) * half
    start = wp.atan2(cross(axis, contour.outgoing), wp.dot(axis, contour.outgoing))
    turn = scalar_t(2) * wp.atan2(zero, scalar_t(-1))
    low = wp.max(-half, start)
    high = wp.min(half, start + angle)
    wrapped = wp.min(half, start + angle - turn)
    return wp.max(zero, high - low) + wp.max(zero, wrapped + half)


@wp.func
def edge_support(rows: InteractionRows, particle: int, hit: ElementInteraction,
                 kernel: wp.int32, complete: bool):
    zero = scalar_t(0)
    angle = _origin_angle(rows, particle, hit, vec2(zero), zero, scalar_t(1))
    edge = int(hit.element)
    support = rows.supports[particle]
    d, lo, hi, tangent = directed_edge_chart(hit.query, rows.points[edge, 0], rows.points[edge, 1], support)
    mass = angle / (scalar_t(2) * wp.atan2(zero, scalar_t(-1))) - occupancy_interval(d, lo, hi, kernel)
    cover = vec2(zero)
    occupied = zero
    if complete:
        cover = vec2(tangent[1], -tangent[0]) * (support * support * cone_trace(d, lo, hi))
        occupied = support * support * (angle / scalar_t(2) + area_share(d, lo, hi))
    return mass, cover, occupied


@wp.func
def edge_kernel_occupancy(rows: InteractionRows, particle: int, hit: ElementInteraction,
                          kernel: wp.int32) -> scalar_t:
    mass, direction, area = edge_support(rows, particle, hit, kernel, False)
    return mass


@wp.func
def edge_cover_vector(query: vec2, support: scalar_t, a: vec2, b: vec2) -> vec2:
    d, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    return vec2(tangent[1], -tangent[0]) * (support * support * cone_trace(d, lo, hi))


@wp.func
def edge_sector_area(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     axis: vec2, sine: scalar_t, cosine: scalar_t) -> scalar_t:
    support = rows.supports[particle]
    edge = int(hit.element)
    d, lo, hi, tangent = directed_edge_chart(hit.query, rows.points[edge, 0], rows.points[edge, 1], support)
    angle = _origin_angle(rows, particle, hit, axis, sine, cosine)
    share = sector_edge(d, lo, hi, tangent, axis, sine, cosine, False)
    return support * support * (angle / scalar_t(2) + share)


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
