"""Per-body contact geometry over live element interactions.

Each particle's CSR row lists its candidates in ascending element order
(the bounds tree is walked left first over leaves in element order), and
each group stores a body's elements contiguously in roster order. A body's
candidates in a row therefore form one run, which `body_contact` scans.
"""

import warp as wp
from warpSPHCore.wp_type_config import index_t, scalar_t

from .discs.contact import disc_contact_offset, disc_surface_contact
from .edges.occupancy import LocalContour, contour_contact, observe_contact_edge
from .interactions import element_interaction, interaction_count
from .polygons.contact import edge_contact_offset
from .triangles.contact import observe_triangle_surface, triangle_contact_offset
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows


@wp.struct
class BodyContact:
    """The closest point of one body to a particle.

    `body` is the roster row and `end` the candidate index after the body's
    run in the particle's row. `offset` points from the query to the body's
    closest point, `x^c - x_i`; it does not depend on the periodic chart.
    `active` records whether the body overlaps the live support.
    """

    body: index_t
    end: wp.int32
    offset: vec2
    active: bool


@wp.func
def element_contact_offset(rows: InteractionRows, hit: ElementInteraction) -> vec2:
    """Offset from the query to the element's closest point, in the element's chart."""
    element = int(hit.element)
    if rows.points.shape[1] == 3:
        return triangle_contact_offset(hit.query, rows.points, element)
    if rows.points.shape[1] == 2:
        return edge_contact_offset(hit.query, rows.points, element)
    return disc_contact_offset(hit.query, rows.points[element, 0], rows.radii[element])


@wp.func
def body_contact(rows: InteractionRows, particle: int, first: int) -> BodyContact:
    """The closest point of the body owning candidate `first` over its run.

    Every candidate of the run counts, active or not, each in its own
    element's chart. When the body overlaps the support, its closest point
    lies in the support and its element is a candidate, so the result is the
    body's closest point. On a tie the earlier candidate is kept.
    """
    result = BodyContact()
    if rows.points.shape[1] == 2:
        # A directed edge describes a solid side. Use the same local contour
        # reduction as the signed contact, then project onto the occupied solid.
        surface = body_surface_contact(rows, particle, first)
        result.body = surface.body
        result.end = surface.end
        result.active = surface.active
        if surface.gap > scalar_t(0):
            result.offset = -surface.gap * surface.normal
        return result
    hit = element_interaction(rows, particle, first)
    result.body = hit.body
    result.offset = element_contact_offset(rows, hit)
    result.active = hit.active
    best = wp.dot(result.offset, result.offset)
    count = interaction_count(rows, particle)
    candidate = first + 1
    while candidate < count:
        hit = element_interaction(rows, particle, candidate)
        if hit.body != result.body:
            break
        result.active = result.active or hit.active
        offset = element_contact_offset(rows, hit)
        distance_sq = wp.dot(offset, offset)
        if distance_sq < best:
            best = distance_sq
            result.offset = offset
        candidate += 1
    result.end = wp.int32(candidate)
    return result


def require_surface_contact(bodies):
    """Check the authored geometry before requesting local signed contact."""
    for body in bodies:
        descriptor = body.discretization
        if descriptor is None or not descriptor.points.shape[0]:
            continue
        if descriptor.kind == "triangles" and descriptor.exposed_edges is None:
            raise NotImplementedError("Signed triangle contact requires authored exposed edges.")
        if descriptor.kind == "discs" and descriptor.points.shape[0] != 1:
            raise NotImplementedError("Signed disc contact requires one disc per body.")


@wp.struct
class SurfaceContact:
    """Local signed gap, outward normal and centre-to-contact lever."""

    body: index_t
    end: wp.int32
    gap: scalar_t
    normal: vec2
    lever: vec2
    active: bool


@wp.func
def body_surface_contact(rows: InteractionRows, particle: int, first: int) -> SurfaceContact:
    """Find the nearest exposed surface within the live particle support."""
    result = SurfaceContact()
    hit = element_interaction(rows, particle, first)
    result.body = hit.body
    support = rows.supports[particle]
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        gap, normal = disc_surface_contact(hit.query, rows.points[element, 0], rows.radii[element])
        result.end = wp.int32(first + 1)
        result.gap = gap
        result.normal = normal
        result.lever = hit.query - hit.centre - gap * normal
        result.active = wp.abs(gap) < support and wp.dot(normal, normal) > scalar_t(0)
        return result

    contour, end = body_contour(rows, particle, hit)
    result.end = end
    if contour.found and contour.distance_sq < scalar_t(1):
        gap, normal = contour_contact(contour, support)
        result.gap = gap
        result.normal = normal
        result.lever = contour.nearest_query - hit.centre - gap * normal
        result.active = wp.dot(normal, normal) > scalar_t(0)
    return result


@wp.func
def body_contour(rows: InteractionRows, particle: int, hit: ElementInteraction):
    """Local oriented boundary of one body's candidate run."""
    body = hit.body
    support = rows.supports[particle]
    contour = LocalContour()
    count = interaction_count(rows, particle)
    candidate = hit.candidate
    while candidate < count:
        if hit.body != body:
            break
        if hit.active:
            element = int(hit.element)
            if rows.points.shape[1] == 3:
                contour = observe_triangle_surface(contour, hit.query, rows.points,
                                                   element, int(rows.exposed_edges[element]), support)
            else:
                contour = observe_contact_edge(contour, hit.query, rows.points[element, 0],
                                               rows.points[element, 1], support)
        candidate += 1
        if candidate < count:
            hit = element_interaction(rows, particle, candidate)
    return contour, wp.int32(candidate)
