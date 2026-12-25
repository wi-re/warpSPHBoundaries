"""Gas images of a positive disc and a rectangular directed-edge container."""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.math.wp_distance import minimumImageDistance
from warpSPHCore.math.wp_eps import get_epsilon
from warpSPHCore.wp_type_config import index_t, scalar_t

from .adjacency.wp_validity import INVALID, valid_query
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
    """Prepare a signed map. Subtract the maximum donor penetration from
    distance for a lower bound on the distance to any of its images.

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
        result.distance = wp.max(gap, scalar_t(0))
        result.active = result.radius > scalar_t(0)
        return result

    result.origin = rows.points[element, 1]
    result.normal = _edge_normal(rows.points, element)
    relative = hit.query - result.origin
    gap = wp.dot(relative, result.normal)
    result.distance = wp.max(gap, scalar_t(0))
    result.active = True
    if image == 1:
        result.second_normal = _edge_normal(rows.points, (element + 1) % 4)
        second_gap = wp.dot(relative, result.second_normal)
        result.distance = wp.length(vec2(result.distance, wp.max(second_gap, scalar_t(0))))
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
def validate_reflection(rows: InteractionRows, depth: wp.array(dtype=scalar_t)):
    """Check the chart and accumulate maximum penetration before candidate search."""
    i = wp.tid()
    if rows.status[0] != 0:
        return
    if rows.points.shape[1] == 1:
        radius = rows.radii[0]
        support = rows.supports[i]
        radial = minimumImageDistance(rows.positions[i], rows.points[0, 0], rows.domain, 2)
        distance = wp.length(radial)
        if not (radius > scalar_t(0) and valid_query(rows.positions[i], support)
                and distance > scalar_t(0) and wp.isfinite(distance)):
            wp.atomic_or(rows.status, 0, wp.static(INVALID))
        elif distance < radius:
            wp.atomic_max(depth, 0, radius - distance)
        return

    if rows.domain.periodicity[0] or rows.domain.periodicity[1]:
        wp.atomic_or(rows.status, 0, wp.static(INVALID))
        return
    depth2 = scalar_t(0)
    for edge in range(4):
        end = rows.points[edge, 1]
        normal = _edge_normal(rows.points, edge)
        gap = wp.dot(rows.positions[i] - end, normal)
        if gap < scalar_t(0):
            depth2 += gap * gap
        if not wp.isfinite(gap):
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
    if depth2 > scalar_t(0):
        wp.atomic_max(depth, 0, wp.sqrt(depth2))


@wp.kernel(enable_backward=False)
def reflection_search_support(rows: InteractionRows, depth: wp.array(dtype=scalar_t),
                              search_supports: wp.array(dtype=scalar_t)):
    """Accumulate real-pair reach into the caller's copy of physical supports.

    Core takes the larger endpoint reach. Each endpoint covers images seen
    within its own H, whether it supplies the gather or the scatter radius.
    """
    i = wp.tid()
    if rows.status[0] != 0:
        return
    h = rows.supports[i]
    p = depth[0]
    reach = h
    if rows.points.shape[1] == 1:
        radius = rows.radii[0]
        if not (radius > scalar_t(0) and valid_query(rows.positions[i], h)):
            wp.atomic_or(rows.status, 0, wp.static(INVALID))
            return
        if _disc_gap(rows, i) < h + p:
            # Project an interior query to R before applying the exterior bound.
            # For H + P >= R use the chart diameter bound on image displacement.
            reach = h + scalar_t(2) * radius
            if h + p < radius:
                reach = wp.min(reach, disc_image_reach(h + p, radius) + p)
    elif p > scalar_t(0):
        for edge in range(4):
            normal = _edge_normal(rows.points, edge)
            if wp.dot(rows.positions[i] - rows.points[edge, 1], normal) < h + p:
                reach = h + scalar_t(2) * wp.sqrt(scalar_t(2)) * p
                break
    search_supports[i] = wp.max(search_supports[i], reach)
