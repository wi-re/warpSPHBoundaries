"""Elementary compact occupancy flux for straight edges.

The forward moments lose the small signal on grazing intervals. See the
grazing analysis in docs/derivations/triangle-polygon-moments.md.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers
from ..triangles.search import cross
from ..types.geometry import vec2
from .line_moments import signed_chord_angle, tail_moments


@wp.func
def wendland6_bernstein_deficit(height: scalar_t, v9: scalar_t, u9: scalar_t,
                                t9: scalar_t, t10: scalar_t, t11: scalar_t) -> scalar_t:
    """Contract the exact positive radial tail using the existing line moments."""
    rt9 = t9 - t10
    rr_t9 = rt9 - (t10 - t11)
    return (scalar_t(7) * v9 + height * (scalar_t(63) * u9 + scalar_t(237) * t9
            + scalar_t(453) * rt9 + scalar_t(384) * rr_t9)) / scalar_t(156)


@wp.func
def occupancy_interval(height: scalar_t, lower: scalar_t, upper: scalar_t, kernel: wp.int32) -> scalar_t:
    """Signed integral of the normalized radial tail on an edge in support units.

    Subtract this from the occupied-angle fraction for a contour directed with
    the solid on the left and height measured along the outward normal.
    """
    distance = wp.abs(height)
    one = scalar_t(1)
    if distance == scalar_t(0) or distance >= one or lower >= upper:
        return scalar_t(0)
    normalization = eval_C_d(2, kernel)
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 5)
        return normalization * (angle + height * (scalar_t(5) * inverse + scalar_t(8) * trace)) / scalar_t(14)
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 7)
        polynomial = scalar_t(7) * inverse + scalar_t(19) * trace + scalar_t(21) * (trace - t1)
        return normalization * (angle + height * polynomial) / scalar_t(18)
    if kernel == wp.static(KernelFunctions.Wendland6.value):
        angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, one, 9)
        return normalization * wendland6_bernstein_deficit(height, angle, inverse, trace, t1, t2)

    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    total = scalar_t(0)
    order = layers.degree + 1
    for layer in range(layers.count):
        radius = layers.radii[layer]
        if distance < radius:
            angle, inverse, trace, t1, t2 = tail_moments(height, lower, upper, radius, order)
            total += layers.coefficients[layer, layers.degree] * (radius * angle + scalar_t(order) * height * inverse)
    return normalization * total / scalar_t(order * (order + 1))


@wp.func
def directed_edge_chart(query: vec2, a: vec2, b: vec2, support: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t, vec2]:
    edge = b - a
    length = wp.length(edge)
    zero = scalar_t(0)
    if length == zero:
        return zero, zero, zero, vec2(zero)
    offset_a = a - query
    offset_b = b - query
    # Form the signed height before normalizing the direction. At an exact
    # endpoint one query-relative vector is identically zero.
    height = (cross(offset_a, offset_b) / length) / support
    tangent = edge / length
    lower = wp.dot(offset_a, tangent) / support
    upper = wp.dot(offset_b, tangent) / support
    return height, lower, upper, tangent


@wp.func
def occupancy_edge_chart(query: vec2, a: vec2, b: vec2, support: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    height, lower, upper, tangent = directed_edge_chart(query, a, b, support)
    return height, lower, upper


@wp.struct
class LocalContour:
    distance_sq: scalar_t
    height: scalar_t
    nearest_start: vec2
    nearest_end: vec2
    nearest_query: vec2
    incoming: vec2
    outgoing: vec2
    found: bool
    on_contour: bool
    nearest_is_side: bool


@wp.func
def same_endpoint(a: vec2, b: vec2) -> bool:
    return a[0] == b[0] and a[1] == b[1]


@wp.func
def observe_local_edge(contour: LocalContour, a: vec2, b: vec2, d: scalar_t,
                       lo: scalar_t, hi: scalar_t, tangent: vec2, query: vec2) -> LocalContour:
    """Reduce one support candidate. Endpoint offsets a,b are in support units."""
    zero = scalar_t(0)
    if hi <= lo:
        return contour
    distance_sq = d*d
    endpoint = a
    on_side = lo < zero and hi > zero
    if lo >= zero:
        distance_sq = wp.dot(a, a)
    elif hi <= zero:
        endpoint = b
        distance_sq = wp.dot(b, b)

    # When the minimum lies on a vertex, both incident segments see its
    # same squared distance. A tangent continuation can give one zero
    # height there, so keep the better-resolved signed height on a tie.
    use_edge = not contour.found or distance_sq < contour.distance_sq or (
        distance_sq == contour.distance_sq and wp.abs(d) > wp.abs(contour.height)
    )
    if contour.found and on_side != contour.nearest_is_side:
        # An interior foot is strictly closer than either endpoint of its
        # edge by Pythagoras, even when the two rounded distances coincide.
        if on_side and (same_endpoint(contour.nearest_start, a) or same_endpoint(contour.nearest_start, b)):
            use_edge = True
        elif not on_side and (
            same_endpoint(endpoint, contour.nearest_start) or same_endpoint(endpoint, contour.nearest_end)
        ):
            use_edge = False
    if use_edge:
        contour.distance_sq = distance_sq
        contour.height = d
        contour.nearest_is_side = on_side
        contour.nearest_start = endpoint
        contour.nearest_query = query
        if on_side:
            contour.nearest_end = b
        contour.found = True
    if d == zero and lo <= zero and hi >= zero:
        contour.on_contour = True
        if lo < zero:
            contour.incoming = -tangent
        if hi > zero:
            contour.outgoing = tangent
    return contour


@wp.func
def occupied_angle(contour: LocalContour, contained_without_edges: bool) -> scalar_t:
    """Solid angle in radians from one body's oriented support candidates."""
    zero = scalar_t(0)
    pi = wp.atan2(zero, scalar_t(-1))
    full = scalar_t(2)*pi
    if contour.on_contour:
        angle = wp.atan2(cross(contour.outgoing, contour.incoming),
                         wp.dot(contour.outgoing, contour.incoming))
        if angle < zero:
            angle += full
        return angle
    if (contour.found and contour.height > zero) or (not contour.found and contained_without_edges):
        return full
    return zero


@wp.func
def observe_contact_edge(contour: LocalContour, query: vec2, a: vec2, b: vec2,
                         support: scalar_t) -> LocalContour:
    height, lo, hi, tangent = directed_edge_chart(query, a, b, support)
    return observe_local_edge(contour, (a - query) / support, (b - query) / support,
                              height, lo, hi, tangent, query)


@wp.func
def contour_contact(contour: LocalContour, support: scalar_t) -> tuple[scalar_t, vec2]:
    """Signed gap and outward normal at the nearest oriented contour point."""
    zero = scalar_t(0)
    if contour.on_contour:
        tangent = contour.outgoing - contour.incoming
        return zero, wp.normalize(vec2(tangent[1], -tangent[0]))
    if contour.nearest_is_side:
        tangent = contour.nearest_end - contour.nearest_start
        return -contour.height * support, wp.normalize(vec2(tangent[1], -tangent[0]))
    gap = wp.sqrt(contour.distance_sq) * support
    toward = wp.normalize(contour.nearest_start)
    if contour.height > zero:
        return -gap, toward
    return gap, -toward


@wp.func
def segment_occupancy_flux(query: vec2, a: vec2, b: vec2, support: scalar_t, kernel: wp.int32) -> scalar_t:
    height, lower, upper = occupancy_edge_chart(query, a, b, support)
    return occupancy_interval(height, lower, upper, kernel)
