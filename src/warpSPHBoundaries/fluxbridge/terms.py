"""Shared entry points for analytic terms over live element interactions."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from .discs import terms as disc_terms
from .discs.coverage import disc_sector_area
from .discs.terms import (disc_affine_trace, disc_kernel_first_moment, disc_kernel_gradient,
                         disc_kernel_laplacian, disc_kernel_occupancy, disc_laplacian_first_moment)
from .edges.laplacian import segment_affine_laplacian_flux
from .intervals import terms as interval_terms
from .math.kernel_layers import LAYERED_KERNELS
from .polygons import terms as edge_terms
from .polygons.terms import (edge_affine_trace, edge_kernel_first_moment, edge_kernel_gradient,
                             edge_kernel_laplacian, edge_laplacian_first_moment, edge_tensile_gradient)
from .triangles import terms as triangle_terms
from .triangles.search import cross
from .triangles.terms import (triangle_affine_trace, triangle_kernel_first_moment,
                              triangle_kernel_gradient, triangle_kernel_laplacian,
                              triangle_kernel_occupancy, triangle_laplacian_first_moment,
                              triangle_projected_affine, triangle_tensile_gradient)
from .types.elements import _ELEMENT_LAYOUTS
from .types.geometry import mat22, vec2
from .types.interactions import ElementInteraction, ElementInteraction1D, InteractionRows, InteractionRows1D
from .types.terms import Term

# Each discretization's evaluated requests.
_TERMS = {"intervals": interval_terms.TERMS, "triangles": triangle_terms.TERMS, "polygons": edge_terms.TERMS,
          "discs": disc_terms.TERMS}
_TERM_KERNELS = {"intervals": interval_terms.TERM_KERNELS, "triangles": triangle_terms.TERM_KERNELS,
                 "polygons": edge_terms.TERM_KERNELS, "discs": disc_terms.TERM_KERNELS}


def _requested(terms):
    terms = frozenset(terms)
    if not all(isinstance(term, Term) for term in terms):
        raise TypeError("Term requests must be fluxbridge.Term members.")
    return terms


def require_terms(bodies, terms, kernel, domain):
    """Reject requested terms, a kernel or a dimension the roster cannot evaluate.

    Call before the first boundary search. `bodies` is the rigid-body
    roster, `terms` the operation's `Term` requests, `kernel` the case's
    Core `KernelFunctions` and `domain` the Core domain the terms are
    evaluated in. Decided on the host from the roster's discretizations.
    """
    terms = _requested(terms)
    descriptors = [body.discretization for body in bodies
                   if body.discretization is not None and body.discretization.points.shape[0]]
    kinds = {descriptor.kind for descriptor in descriptors}
    if not terms or not kinds:
        return
    kernel = KernelFunctions(kernel)
    if kernel not in LAYERED_KERNELS:
        raise NotImplementedError(f"No analytic boundary terms for the {kernel.name} kernel.")
    for kind in sorted(kinds):
        dimension = _ELEMENT_LAYOUTS[kind][1]
        if dimension != domain.dim:
            raise NotImplementedError(f"{kind} are {dimension}D elements; the domain is {domain.dim}D.")
        missing = sorted(term.value for term in terms - _TERMS[kind])
        if missing:
            raise NotImplementedError(f"No {', '.join(missing)} operation for {kind}.")
        for term, supported in _TERM_KERNELS.get(kind, {}).items():
            if term in terms and kernel not in supported:
                raise NotImplementedError(f"No {term.value} integral for {kind} with {kernel.name}.")
    if Term.reflected_image in terms:
        discs = [d.points.shape[0] for d in descriptors if d.kind == "discs"]
        edges = [d.points.shape[0] for d in descriptors if d.kind == "polygons"]
        # Placement and winding are checked on the device by validate_reflection.
        if (discs and discs != [1]) or (edges and edges != [4] and
                (len(edges) != 2 or edges[0] != 4 or edges[1] < 3 or discs)):
            raise NotImplementedError("Reflected walls admit a rectangular container and one "
                                      "disc or one convex polygon inside the container.")


@wp.func
def _interval_limits(rows: InteractionRows1D, hit: ElementInteraction1D, support: scalar_t):
    element = int(hit.element)
    return interval_terms.interval_limits(hit.query[0], rows.points[element, 0][0],
                                          rows.points[element, 1][0], support)


@wp.func
def interval_occupancy(rows: InteractionRows1D, hit: ElementInteraction1D, support: scalar_t) -> scalar_t:
    """B7 occupancy at the supplied query or source support."""
    return interval_terms.occupancy(_interval_limits(rows, hit, support))


@wp.func
def interval_support_integrals(rows: InteractionRows1D, hit: ElementInteraction1D, support: scalar_t):
    """B7 occupancy and integrated absolute gradient at the supplied support."""
    return interval_terms.support_integrals(_interval_limits(rows, hit, support), support)


@wp.func
def interval_moments(rows: InteractionRows1D, hit: ElementInteraction1D, support: scalar_t):
    """B7 CRK moments and total spatial derivatives at the supplied support.

    Use every CSR candidate whenever support can exceed the query's support.
    The caller supplies a conservative build radius and this term clips at the
    requested support, holding the world endpoints and support fixed for Dk.
    """
    return interval_terms.moments(_interval_limits(rows, hit, support), support)


@wp.func
def kernel_gradient(rows: InteractionRows, particle: int, hit: ElementInteraction,
                    kernel: wp.int32) -> vec2:
    """Integral of grad_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length. Callers
    resolve support with require_terms.
    """
    if rows.points.shape[1] == 3:
        return triangle_kernel_gradient(hit.query, rows.supports[particle], rows.points,
                                        int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_kernel_gradient(hit.query, rows.supports[particle], rows.points,
                                    int(hit.element), kernel)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_kernel_gradient(hit.query, rows.supports[particle], rows.points[element, 0],
                                    rows.radii[element], kernel)
    nan = wp.nan
    return vec2(scalar_t(nan), scalar_t(nan))


@wp.func
def kernel_tensile_gradient(rows: InteractionRows, particle: int, hit: ElementInteraction,
                           kernel: wp.int32) -> vec2:
    """Integral of (W/W(0,h))^4 grad_x W over the solid, in inverse length."""
    if rows.points.shape[1] == 3:
        return triangle_tensile_gradient(hit.query, rows.supports[particle], rows.points, int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_tensile_gradient(hit.query, rows.supports[particle], rows.points, int(hit.element), kernel)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_terms.disc_tensile_gradient(hit.query, rows.supports[particle], rows.points[element, 0],
                                                rows.radii[element], kernel)
    return vec2(scalar_t(wp.nan))


@wp.func
def morris_weight(rows: InteractionRows, particle: int, hit: ElementInteraction,
                  kernel: wp.int32) -> scalar_t:
    """Positive continuum Morris weight; require_terms checks discretization support."""
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_terms.disc_morris_weight(hit.query, rows.supports[particle],
                                             rows.points[element, 0], rows.radii[element], kernel)
    return scalar_t(wp.nan)


@wp.func
def kernel_laplacian(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     kernel: wp.int32) -> scalar_t:
    """Integral of Delta_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length^2. Callers
    resolve support with require_terms.
    """
    if rows.points.shape[1] == 3:
        return triangle_kernel_laplacian(hit.query, rows.supports[particle], rows.points,
                                         int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_kernel_laplacian(hit.query, rows.supports[particle], rows.points,
                                     int(hit.element), kernel)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_kernel_laplacian(hit.query, rows.supports[particle], rows.points[element, 0],
                                     rows.radii[element], kernel)
    return scalar_t(wp.nan)


@wp.func
def kernel_affine_trace(rows: InteractionRows, particle: int, hit: ElementInteraction,
                        kernel: wp.int32) -> mat22:
    """C - λI of the element's solid within the support: minus the boundary integral of y W n^T.

    C_jk = integral of y_j y_k K_1 and λ = integral of W over the solid, with
    y = s - x and K_1 = -W_r/r; dimensionless. For a filled element the result
    is symmetric; a directed edge gives its share. Callers resolve support
    with require_terms.
    """
    if rows.points.shape[1] == 3:
        return triangle_affine_trace(hit.query, rows.supports[particle], rows.points,
                                     int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_affine_trace(hit.query, rows.supports[particle], rows.points,
                                 int(hit.element), kernel)
    element = int(hit.element)
    return disc_affine_trace(hit.query, rows.supports[particle], rows.points[element, 0],
                             rows.radii[element], kernel)


@wp.func
def kernel_first_moment(rows: InteractionRows, particle: int, hit: ElementInteraction,
                        kernel: wp.int32) -> vec2:
    """Integral of (y - x_i) W over the live solid, in length units."""
    element = int(hit.element)
    support = rows.supports[particle]
    if rows.points.shape[1] == 3:
        return triangle_kernel_first_moment(hit.query, support, rows.points, element, kernel)
    if rows.points.shape[1] == 2:
        return edge_kernel_first_moment(hit.query, support, rows.points, element, kernel)
    if rows.points.shape[1] == 1:
        return disc_kernel_first_moment(hit.query, support, rows.points[element, 0],
                                        rows.radii[element], kernel)
    return vec2(scalar_t(wp.nan))


@wp.func
def laplacian_first_moment(rows: InteractionRows, particle: int, hit: ElementInteraction,
                           kernel: wp.int32) -> vec2:
    """Integral of (y - x_i) ΔW over the live solid, in inverse length units."""
    element = int(hit.element)
    support = rows.supports[particle]
    if rows.points.shape[1] == 3:
        return triangle_laplacian_first_moment(hit.query, support, rows.points, element, kernel)
    if rows.points.shape[1] == 2:
        return edge_laplacian_first_moment(hit.query, support, rows.points, element, kernel)
    if rows.points.shape[1] == 1:
        return disc_laplacian_first_moment(hit.query, support, rows.points[element, 0],
                                           rows.radii[element], kernel)
    return vec2(scalar_t(wp.nan))


@wp.func
def affine_laplacian(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     kernel: wp.int32, value_at_query: vec2, jacobian: mat22) -> vec2:
    """Integrate a vector affine field against ΔW for a straight-sided element."""
    element = int(hit.element)
    vertices = rows.points.shape[1]
    if vertices != 2 and vertices != 3:
        return vec2(scalar_t(wp.nan))
    support = rows.supports[particle]
    a, b = rows.points[element, 0], rows.points[element, 1]
    if vertices == 2:
        flux, first = segment_affine_laplacian_flux(hit.query, a, b, support, kernel)
    else:
        c = rows.points[element, 2]
        orientation = wp.sign(cross(b - a, c - a))
        if orientation == scalar_t(0):
            return vec2(scalar_t(0))
        ab, first_ab = segment_affine_laplacian_flux(hit.query, a, b, support, kernel)
        bc, first_bc = segment_affine_laplacian_flux(hit.query, b, c, support, kernel)
        ca, first_ca = segment_affine_laplacian_flux(hit.query, c, a, support, kernel)
        flux = orientation * (ab + bc + ca)
        first = orientation * (first_ab + first_bc + first_ca)
    return (eval_C_d(2, kernel) / (support * support)) * (
        flux * value_at_query + support * (jacobian * first))


@wp.func
def projected_affine(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     kernel: wp.int32, difference: vec2, jacobian: mat22) -> vec2:
    """Integrate −(W_r/r³) y (y·(difference + J y)) over the supported solid."""
    if rows.points.shape[1] == 3:
        return triangle_projected_affine(hit.query, rows.supports[particle], rows.points,
                                         int(hit.element), kernel, difference, jacobian)
    return vec2(scalar_t(wp.nan))


@wp.func
def kernel_occupancy(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     kernel: wp.int32) -> scalar_t:
    """Integral of W over the solid inside the live support, dimensionless."""
    if kernel != wp.static(KernelFunctions.Wendland2.value) and kernel != wp.static(KernelFunctions.Wendland4.value):
        return scalar_t(wp.nan)
    if rows.points.shape[1] == 3:
        return triangle_kernel_occupancy(hit.query, rows.supports[particle], rows.points, int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_terms.edge_kernel_occupancy(rows, particle, hit, kernel)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_kernel_occupancy(hit.query, rows.supports[particle], rows.points[element, 0],
                                     rows.radii[element], kernel)
    return scalar_t(wp.nan)


@wp.func
def cover_vector(rows: InteractionRows, particle: int, hit: ElementInteraction) -> vec2:
    """Integral of unit(query − source) over the occupied support, in area units."""
    if rows.points.shape[1] == 3:
        return triangle_terms.triangle_cover_vector(hit.query, rows.supports[particle], rows.points, int(hit.element))
    if rows.points.shape[1] == 2:
        element = int(hit.element)
        return edge_terms.edge_cover_vector(hit.query, rows.supports[particle], rows.points[element, 0],
                                            rows.points[element, 1])
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_terms.disc_cover_vector(hit.query, rows.supports[particle], rows.points[element, 0],
                                            rows.radii[element])
    return vec2(scalar_t(wp.nan))


@wp.func
def sector_area(rows: InteractionRows, particle: int, hit: ElementInteraction, axis: vec2,
                sine: scalar_t, cosine: scalar_t) -> scalar_t:
    """Solid area in the sector about axis with the supplied half-angle sine and cosine.

    Axis points from query to source. A zero axis requests the entire support disk.
    """
    if rows.points.shape[1] == 3:
        return triangle_terms.triangle_sector_area(hit.query, rows.supports[particle], rows.points,
                                                  int(hit.element), axis, sine, cosine)
    if rows.points.shape[1] == 2:
        return edge_terms.edge_sector_area(rows, particle, hit, axis, sine, cosine)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_sector_area(hit.query, rows.supports[particle], rows.points[element, 0],
                                rows.radii[element], axis, sine, cosine)
    return scalar_t(wp.nan)


@wp.func
def support_integrals(rows: InteractionRows, particle: int, hit: ElementInteraction, kernel: wp.int32):
    """Occupancy, unit-vector integral, area and affine trace for surface detection."""
    if kernel != wp.static(KernelFunctions.Wendland2.value) and kernel != wp.static(KernelFunctions.Wendland4.value):
        return scalar_t(wp.nan), vec2(scalar_t(wp.nan)), scalar_t(wp.nan), mat22(scalar_t(wp.nan))
    element = int(hit.element)
    support = rows.supports[particle]
    if rows.points.shape[1] == 1:
        mass, cover, trace = disc_terms.disc_support(hit.query, support, rows.points[element, 0],
                                                     rows.radii[element], kernel)
        area = disc_sector_area(hit.query, support, rows.points[element, 0], rows.radii[element],
                                vec2(scalar_t(0)), scalar_t(0), scalar_t(1))
        return mass, cover, area, trace
    if rows.points.shape[1] == 3:
        mass, cover, area = triangle_terms.triangle_support(hit.query, support, rows.points, element, kernel, True)
    elif rows.points.shape[1] == 2:
        mass, cover, area = edge_terms.edge_support(rows, particle, hit, kernel, True)
    else:
        return scalar_t(wp.nan), vec2(scalar_t(wp.nan)), scalar_t(wp.nan), mat22(scalar_t(wp.nan))
    return mass, cover, area, kernel_affine_trace(rows, particle, hit, kernel)
