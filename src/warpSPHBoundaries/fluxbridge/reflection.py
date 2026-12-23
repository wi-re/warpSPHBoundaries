"""Gas images of a positive disc and a rectangular directed-edge container."""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.math.wp_distance import minimumImageDistance
from warpSPHCore.math.wp_eps import get_epsilon
from warpSPHCore.wp_type_config import index_t, scalar_t

from .adjacency.wp_validity import INVALID
from .discs.contact import disc_image, disc_image_reach, disc_surface_contact
from .edges.kernel_trace import segment_outward_normal
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows


@wp.struct
class ImageGeometry:
    query: vec2
    body: index_t
    origin: vec2
    radius: scalar_t
    normal: vec2
    second_normal: vec2
    distance: scalar_t
    active: bool


@wp.struct
class ReflectedImage:
    position: vec2
    normal: vec2
    second_normal: vec2
    jacobian: scalar_t
    active: bool


@wp.func
def _edge_normal(points: wp.array2d(dtype=vec2), edge: int) -> vec2:
    normal, unused = segment_outward_normal(points[edge, 0], points[edge, 1])
    return normal


@wp.func
def image_count(rows: InteractionRows) -> int:
    """Each edge owns its planar reflection and the corner at its endpoint."""
    return 1 if rows.points.shape[1] == 1 else 2


@wp.func
def image_geometry(rows: InteractionRows, hit: ElementInteraction, image: int) -> ImageGeometry:
    """Prepare one map and a lower bound on the distance to any of its images.

    The candidate need not overlap the query's own support. In particular,
    scatter operations can clip an image at the live donor support instead.
    """
    result = ImageGeometry()
    result.query = hit.query
    result.body = hit.body
    if image < 0 or image >= image_count(rows):
        return result
    element = int(hit.element)
    if rows.points.shape[1] == 1:
        result.origin = rows.points[element, 0]
        result.radius = rows.radii[element]
        gap, unused = disc_surface_contact(hit.query, result.origin, result.radius)
        result.distance = gap
        result.active = result.radius > scalar_t(0) and result.distance >= scalar_t(0)
        return result

    result.origin = rows.points[element, 1]
    result.normal = _edge_normal(rows.points, element)
    relative = hit.query - result.origin
    gap = wp.dot(relative, result.normal)
    result.distance = gap
    result.active = gap >= scalar_t(0)
    if image == 1:
        result.second_normal = _edge_normal(rows.points, (element + 1) % 4)
        second_gap = wp.dot(relative, result.second_normal)
        result.active = result.active and second_gap >= scalar_t(0)
        result.distance = wp.length(vec2(gap, second_gap))
    return result


@wp.func
def reflect_image(geometry: ImageGeometry, donor: vec2, domain: domainData) -> ReflectedImage:
    """Map a donor to the query chart and return the physical area multiplier.

    Normals point into the gas. Inactive or out-of-chart images carry no
    measure. Clip the position at the gather or scatter support in the caller.
    """
    result = ReflectedImage()
    if not geometry.active:
        return result
    if geometry.radius > scalar_t(0):
        radial = minimumImageDistance(donor, geometry.origin, domain, 2)
        normal, jacobian = disc_image(radial, geometry.radius)
        if jacobian == scalar_t(0):
            return result
        result.normal = normal
        result.position = geometry.origin + jacobian * radial
        result.jacobian = jacobian
    else:
        relative = donor - geometry.origin
        gap = wp.dot(relative, geometry.normal)
        second_gap = wp.dot(relative, geometry.second_normal)
        if gap < scalar_t(0) or second_gap < scalar_t(0):
            return result
        result.normal = geometry.normal
        result.second_normal = geometry.second_normal
        result.position = donor - scalar_t(2) * (gap * result.normal + second_gap * result.second_normal)
        result.jacobian = scalar_t(1)
    result.active = True
    return result


@wp.func
def _disc_gap(rows: InteractionRows, i: int) -> scalar_t:
    radial = minimumImageDistance(rows.positions[i], rows.points[0, 0], rows.domain, 2)
    gap, unused = disc_surface_contact(radial, vec2(scalar_t(0)), rows.radii[0])
    return gap


@wp.kernel(enable_backward=False)
def validate_reflection(rows: InteractionRows):
    """Check the active geometry and containment even on rows with no candidates."""
    i = wp.tid()
    if rows.status[0] != 0:
        return
    if rows.points.shape[1] == 1:
        radius = rows.radii[0]
        support = rows.supports[i]
        if not (radius > scalar_t(0) and support < radius and _disc_gap(rows, i) >= scalar_t(0)):
            wp.atomic_or(rows.status, 0, wp.static(INVALID))
        return

    if rows.domain.periodicity[0] or rows.domain.periodicity[1]:
        wp.atomic_or(rows.status, 0, wp.static(INVALID))
        return
    for edge in range(4):
        end = rows.points[edge, 1]
        normal = _edge_normal(rows.points, edge)
        if not (wp.dot(rows.positions[i] - end, normal) >= scalar_t(0)):
            wp.atomic_or(rows.status, 0, wp.static(INVALID))
            return
        if i == 0:
            following = (edge + 1) % 4
            next_start = rows.points[following, 0]
            next_normal = _edge_normal(rows.points, following)
            # Adjacent directions make a clockwise quarter turn. Allow
            # roundoff in the unit normals of a placed rectangle.
            quarter_turn = normal[0] * next_normal[1] - normal[1] * next_normal[0]
            tolerance = scalar_t(8) * get_epsilon(quarter_turn)
            if (end[0] != next_start[0] or end[1] != next_start[1] or quarter_turn >= scalar_t(0)
                    or wp.abs(wp.dot(normal, next_normal)) > tolerance):
                wp.atomic_or(rows.status, 0, wp.static(INVALID))
                return


@wp.kernel(enable_backward=False)
def reflection_search_support(rows: InteractionRows, search_supports: wp.array(dtype=scalar_t)):
    """Bound the real-pair reach needed to cover the images of a disc.

    Use these radii only in the ordinary Core search and its validity check.
    The physical kernel supports used to evaluate every term stay unchanged.
    """
    i = wp.tid()
    h = rows.supports[i]
    search_supports[i] = h
    if rows.status[0] != 0:
        return
    radius = rows.radii[0]
    gap = _disc_gap(rows, i)
    if not (radius > scalar_t(0) and h < radius and gap >= scalar_t(0)):
        wp.atomic_or(rows.status, 0, wp.static(INVALID))
    elif gap < h:
        search_supports[i] = disc_image_reach(h, radius)
