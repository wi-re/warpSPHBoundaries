"""Build and traverse the temporary bounds tree for one element group.

The tree uses heap indexing. The root is at 1 and node i has children
2*i and 2*i+1. The leaves start at first_leaf, a power of two, and follow
authored element order. Empty leaves use inverted bounds so their parents
can combine children with componentwise min and max.

Disc nodes bound the centres and carry the largest reach below them.
Exterior solids contribute infinite reach. The leaf test decides whether
the support lies wholly inside the cavity.
"""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.wp_type_config import index_t, offset_t, scalar_t

from ..math.bounds import bounds_distance_sq, point_bounds, query_in_element_image, radius_at, valid_domain
from ..types.geometry import point_t
from ..discs.search import overlaps_disc
from ..polygons.search import overlaps_edge
from ..triangles.search import overlaps_triangle
from .wp_validity import INVALID, checked_element_bounds, valid_query


@wp.kernel(enable_backward=False)
def write_leaf_bounds(
    points: wp.array2d(dtype=point_t),
    radii: wp.array(dtype=scalar_t),
    domain: domainData,
    first_leaf: int,
    lower: wp.array(dtype=point_t),
    upper: wp.array(dtype=point_t),
    max_radius: wp.array(dtype=scalar_t),
    status: wp.array(dtype=wp.int32),
):
    element = wp.tid()
    leaf_lower = type(points).dtype(scalar_t(wp.inf))
    leaf_upper = type(points).dtype(scalar_t(-wp.inf))
    radius = scalar_t(0)
    if valid_domain(domain):
        if element < points.shape[0]:
            radius = radius_at(radii, element)
            leaf_lower, leaf_upper = checked_element_bounds(points, radius, element, domain, status)
    elif element == 0:
        wp.atomic_or(status, 0, INVALID)
    leaf = first_leaf + element
    lower[leaf] = leaf_lower
    upper[leaf] = leaf_upper
    if max_radius.shape[0] != 0:
        if leaf_lower[0] <= leaf_upper[0]:
            max_radius[leaf] = scalar_t(wp.inf) if radius < scalar_t(0) else radius
        else:
            max_radius[leaf] = scalar_t(0)


@wp.kernel(enable_backward=False)
def write_parent_bounds(first_node: int, lower: wp.array(dtype=point_t), upper: wp.array(dtype=point_t),
                        max_radius: wp.array(dtype=scalar_t)):
    node = first_node + wp.tid()
    left = 2 * node
    lower[node] = wp.min(lower[left], lower[left + 1])
    upper[node] = wp.max(upper[left], upper[left + 1])
    if max_radius.shape[0] != 0:
        max_radius[node] = wp.max(max_radius[left], max_radius[left + 1])


@wp.func
def overlaps_element(query: point_t, support: scalar_t, points: wp.array2d(dtype=point_t),
                     radii: wp.array(dtype=scalar_t), element: int) -> bool:
    """Narrow phase for the registered discretizations."""
    if wp.static(len(query) == 1):
        lower, upper = point_bounds(points, element)
        return bounds_distance_sq(query, lower, upper) <= support * support
    else:
        if radii.shape[0] != 0:
            return overlaps_disc(query, support, points[element, 0], radii[element])
        if points.shape[1] == 2:
            return overlaps_edge(query, support, points, element)
        return overlaps_triangle(query, support, points, element)


@wp.kernel(enable_backward=False)
def inflate_supports(supports: wp.array(dtype=scalar_t), scale: scalar_t,
                     inflated: wp.array(dtype=scalar_t)):
    row = wp.tid()
    inflated[row] = supports[row] * scale


@wp.func
def next_subtree(node: int) -> int:
    """Continue after a visited or pruned subtree. Zero ends the walk."""
    # Odd indices are right children. Climb until a left child has an
    # unvisited right sibling, or the root has been completely traversed.
    while node > 1 and node % 2 == 1:
        node = node // 2
    if node == 1:
        return 0
    return node + 1


@wp.kernel(enable_backward=False)
def search_rows(
    positions: wp.array(dtype=point_t),
    supports: wp.array(dtype=scalar_t),
    domain: domainData,
    points: wp.array2d(dtype=point_t),
    radii: wp.array(dtype=scalar_t),
    lower: wp.array(dtype=point_t),
    upper: wp.array(dtype=point_t),
    max_radius: wp.array(dtype=scalar_t),
    first_leaf: int,
    collect: bool,
    offsets: wp.array(dtype=offset_t),
    columns: wp.array(dtype=index_t),
    counts: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
):
    """Count candidates or write their element rows using the same walk."""
    row = wp.tid()
    if collect and counts[row] == 0:
        return
    position = positions[row]
    support = supports[row]
    if not valid_query(position, support):
        wp.atomic_or(status, 0, INVALID)
        counts[row] = 0
        return

    num_overlaps = int(0)
    node_index = int(1)
    while node_index != 0:
        node_lower = lower[node_index]
        node_upper = upper[node_index]
        has_elements = node_lower[0] <= node_upper[0]
        if has_elements:
            # Each box chooses its own periodic image. At a leaf, that
            # image also determines the coordinates for the exact test.
            query_in_node_image = query_in_element_image(position, node_lower, node_upper, domain)
            # Adding the radius to support avoids shrinking a disc's bounds
            # through rounding at a tangent contact.
            node_reach = support + radius_at(max_radius, node_index)
            distance_sq = bounds_distance_sq(query_in_node_image, node_lower, node_upper)
            if distance_sq <= node_reach * node_reach:
                if node_index < first_leaf:
                    node_index = 2 * node_index  # Visit the left child first.
                    continue
                element = node_index - first_leaf
                if overlaps_element(query_in_node_image, support, points, radii, element):
                    if collect:
                        columns[offsets[row] + offset_t(num_overlaps)] = index_t(element)
                    num_overlaps += 1
        node_index = next_subtree(node_index)

    if not collect:
        counts[row] = num_overlaps
