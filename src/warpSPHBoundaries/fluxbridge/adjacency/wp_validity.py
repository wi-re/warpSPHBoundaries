"""Device checks for build inputs and the live Verlet margin."""

import warp as wp
from warpSPHCore.wp_type_config import index_t, scalar_t

from ..bounds import SearchDomain, minimum_delta, point_bounds, radius_at, valid_bounds, valid_domain, vec2
from ..elements.wp_placement import mat33, place_point


# A stale list can be rebuilt. Invalid input requires correcting the input.
STALE = 1
INVALID = 2


@wp.func
def checked_element_bounds(points: wp.array2d(dtype=vec2), radius: scalar_t, element: int,
                           domain: SearchDomain, status: wp.array(dtype=wp.int32)):
    """Flag bad geometry and give it an empty box in the search tree."""
    lower, upper = point_bounds(points, element)
    valid = valid_bounds(lower, upper, radius, domain) and wp.isfinite(radius) and radius >= scalar_t(0)
    for vertex in range(points.shape[1]):
        position = points[element, vertex]
        valid = valid and wp.isfinite(position[0]) and wp.isfinite(position[1])
    if not valid:
        wp.atomic_or(status, 0, INVALID)
        return vec2(scalar_t(wp.inf)), vec2(scalar_t(-wp.inf))
    return lower, upper


@wp.func
def valid_query(position: vec2, support: scalar_t) -> bool:
    return (wp.isfinite(position[0]) and wp.isfinite(position[1])
            and wp.isfinite(support) and support >= scalar_t(0))


@wp.kernel(enable_backward=False)
def check_domain(current: SearchDomain, built: SearchDomain, flag: wp.array(dtype=wp.int32)):
    if not valid_domain(current):
        wp.atomic_or(flag, 0, INVALID)
        return
    for axis in range(2):
        if (current.lower[axis] != built.lower[axis] or current.upper[axis] != built.upper[axis]
                or current.periodic[axis] != built.periodic[axis]):
            wp.atomic_or(flag, 0, STALE)


@wp.kernel(enable_backward=False)
def bound_element_motion(
    rest: wp.array2d(dtype=vec2),
    world: wp.array2d(dtype=vec2),
    radii: wp.array(dtype=scalar_t),
    body_rows: wp.array(dtype=index_t),
    poses: wp.array(dtype=mat33),
    built_poses: wp.array(dtype=mat33),
    domain: SearchDomain,
    motion_sq: wp.array(dtype=scalar_t),
    flag: wp.array(dtype=wp.int32),
):
    """Reduce the largest squared vertex displacement in the group."""
    element = wp.tid()
    if not valid_domain(domain):
        return
    checked_element_bounds(world, radius_at(radii, element), element, domain, flag)
    body = body_rows[element]
    pose = poses[body]
    built = built_poses[body]
    centre = vec2(pose[0, 2], pose[1, 2])
    built_centre = vec2(built[0, 2], built[1, 2])
    # Use one periodic translation for the whole body. Choosing an image
    # independently for each vertex could underestimate rotation.
    shift = minimum_delta(centre, built_centre, domain) - (centre - built_centre)
    largest_sq = scalar_t(0)
    for vertex in range(rest.shape[1]):
        previous = place_point(built, rest[element, vertex], scalar_t(1))
        delta = (world[element, vertex] - previous) + shift
        largest_sq = wp.max(largest_sq, wp.dot(delta, delta))
    wp.atomic_max(motion_sq, 0, largest_sq)


@wp.kernel(enable_backward=False)
def check_particle_margin(
    positions: wp.array(dtype=vec2),
    supports: wp.array(dtype=scalar_t),
    built_positions: wp.array(dtype=vec2),
    built_supports: wp.array(dtype=scalar_t),
    motion_sq: wp.array(dtype=scalar_t),
    domain: SearchDomain,
    flag: wp.array(dtype=wp.int32),
):
    """Check that the build radius covers current support and both motions."""
    row = wp.tid()
    position = positions[row]
    support = supports[row]
    if not valid_query(position, support):
        wp.atomic_or(flag, 0, INVALID)
    elif valid_domain(domain):
        displacement = minimum_delta(position, built_positions[row], domain)
        remaining = built_supports[row] - support
        if wp.length(displacement) + wp.sqrt(motion_sq[0]) > remaining:
            wp.atomic_or(flag, 0, STALE)
