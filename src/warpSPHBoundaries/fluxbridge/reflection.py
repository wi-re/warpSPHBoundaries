"""Gas images in a rectangle with a disc or a convex polygon obstacle."""

import warp as wp
from warpSPHCore.math.wp_distance import minimumImageDistance
from warpSPHCore.math.wp_eps import get_epsilon
from warpSPHCore.wp_type_config import index_t, scalar_t

from .adjacency.wp_validity import INVALID, valid_query
from .discs.contact import disc_image, disc_image_reach, disc_surface_contact
from .edges.kernel_trace import segment_outward_normal
from .math.bounds import segment_distance_sq
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows


@wp.struct
class ImageGeometry:
    query: vec2
    body: index_t
    element: int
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
    """The second slot is for a container corner only."""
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
    result.element = element
    if element >= 4:
        # A contributing image is within 2(H+P) of its finite edge, so
        # its query lies within 3H+2P. The caller compares against H+P.
        distance_sq = segment_distance_sq(hit.query, rows.points[element, 0], result.origin)
        result.distance = wp.sqrt(distance_sq) / scalar_t(3)
        result.active = image == 0
        return result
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
def _polygon_share(rows: InteractionRows, owner: int, inside: vec2, depth: scalar_t) -> scalar_t:
    """Partition an interior point across the finite edges in its local diameter.

    The owner's supporting-line depth is known before reflection. Reuse it
    to preserve the signed contact limit on an oblique side.
    """
    m = depth
    for e in range(4, rows.points.shape[0]):
        if e != owner:
            d = wp.dot(rows.points[e, 1] - inside, _edge_normal(rows.points, e))
            m = wp.min(m, d)
            if m < scalar_t(0) or scalar_t(2) * m < depth:
                return scalar_t(0)
    total = scalar_t(0)
    own = scalar_t(0)
    for e in range(4, rows.points.shape[0]):
        a = rows.points[e, 0]
        b = rows.points[e, 1]
        if m == scalar_t(0):
            # At the boundary only incident faces can contribute.
            d = depth
            if e != owner:
                d = wp.dot(b - inside, _edge_normal(rows.points, e))
            share = scalar_t(1) if d == scalar_t(0) else scalar_t(0)
        elif e == owner and depth == m:
            # The nearest plane touches the inscribed ball on the finite
            # segment. Keep the known depth even at sub-ulp contact.
            share = m
        else:
            share = wp.max(scalar_t(0), scalar_t(2) * m - wp.sqrt(segment_distance_sq(inside, a, b)))
        if e == owner:
            own = share
        total += share
    if own == scalar_t(0):
        return scalar_t(0)
    return own / total


@wp.func
def reflect_image(geometry: ImageGeometry, donor: vec2, rows: InteractionRows,
                  support: scalar_t) -> ReflectedImage:
    """Map a donor to the query chart and return the physical area multiplier.

    Normals point into the gas. Inactive or out-of-chart images carry no
    measure. The caller supplies its live gather or scatter support.
    """
    result = ReflectedImage()
    if not geometry.active:
        return result
    gap = scalar_t(0)
    if geometry.radius > scalar_t(0):
        radial = minimumImageDistance(donor, geometry.origin, rows.domain, 2)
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
    # The supporting-plane mirror fixes the image position independently
    # of its area share. Only in-support images need the finite-edge sum.
    offset = geometry.query - result.position
    if not (wp.dot(offset, offset) < support * support):
        return result
    if geometry.element >= 4:
        inside = result.position if gap >= scalar_t(0) else donor
        result.jacobian = _polygon_share(rows, geometry.element, inside, wp.abs(gap))
        if result.jacobian == scalar_t(0):
            return result
    result.active = True
    return result


@wp.func
def _disc_gap(rows: InteractionRows, i: int) -> scalar_t:
    radial = minimumImageDistance(rows.positions[i], rows.points[0, 0], rows.domain, 2)
    gap, unused = disc_surface_contact(radial, vec2(scalar_t(0)), rows.radii[0])
    return gap


@wp.func
def _polygon_gap(rows: InteractionRows, x: vec2) -> scalar_t:
    """Largest outward plane gap. Negative inside, with magnitude equal to depth."""
    gap = wp.dot(x - rows.points[4, 1], _edge_normal(rows.points, 4))
    for e in range(5, rows.points.shape[0]):
        gap = wp.max(gap, wp.dot(x - rows.points[e, 1], _edge_normal(rows.points, e)))
    return gap


@wp.func
def _convex_obstacle(rows: InteractionRows) -> bool:
    """One strict CCW loop inside the clockwise box. Reject star traversals too."""
    end = rows.points.shape[0]
    for e in range(4, end):
        a = rows.points[e, 0]
        b = rows.points[e, 1]
        following = e + 1 if e + 1 < end else 4
        start = rows.points[following, 0]
        if (b[0] != start[0] or b[1] != start[1] or rows.body_rows[e] != rows.body_rows[4]
                or rows.body_rows[e] == rows.body_rows[0]):
            return False
        for face in range(4):
            if not (wp.dot(a - rows.points[face, 1], _edge_normal(rows.points, face)) > scalar_t(0)):
                return False
        normal = _edge_normal(rows.points, e)
        for vertex in range(4, end):
            if vertex != e and vertex != following:
                if not (wp.dot(rows.points[vertex, 0] - a, normal) < scalar_t(0)):
                    return False
    return True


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
    if rows.points.shape[0] > 4:
        if i == 0 and not _convex_obstacle(rows):
            wp.atomic_or(rows.status, 0, wp.static(INVALID))
            return
        gap = _polygon_gap(rows, rows.positions[i])
        if gap < scalar_t(0):
            wp.atomic_max(depth, 0, -gap)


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
    if rows.points.shape[1] == 2 and rows.points.shape[0] > 4:
        # Either endpoint may supply H. For an exterior donor its own
        # reflecting gap is at most g. For a query the interior image
        # depth is at most H-g. A crossed donor has depth at most P.
        g = _polygon_gap(rows, rows.positions[i])
        if g <= scalar_t(2) * (h + p):
            displacement = scalar_t(2) * wp.max(g, scalar_t(2) * wp.max(h - g, p))
            reach = wp.max(reach, h + displacement)
    search_supports[i] = wp.max(search_supports[i], reach)
