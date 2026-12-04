"""Per-body contact geometry over live element interactions.

Each particle's CSR row lists its candidates in ascending element order
(the bounds tree is walked left first over leaves in element order), and
each group stores a body's elements contiguously in roster order. A body's
candidates in a row therefore form one run, which `body_contact` scans.
"""

import warp as wp
from warpSPHCore.wp_type_config import index_t, scalar_t

from .discs.contact import disc_contact_offset
from .interactions import element_interaction, interaction_count
from .polygons.contact import edge_contact_offset
from .triangles.contact import triangle_contact_offset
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
