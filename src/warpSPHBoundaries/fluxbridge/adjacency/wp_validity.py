"""Device checks for build inputs and the live Verlet margin."""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.math.wp_distance import minimumImageDistance
from warpSPHCore.wp_type_config import index_t, scalar_t

from ..math.bounds import point_bounds, radius_at, valid_bounds, valid_domain
from ..math.transforms import place_point, pose_translation
from ..types.geometry import point_t, transform_t


# A stale list can be rebuilt. Invalid input requires correcting the input.
STALE = 1
INVALID = 2


@wp.func
def checked_element_bounds(points: wp.array2d(dtype=point_t), radius: scalar_t, element: int,
                           domain: domainData, status: wp.array(dtype=wp.int32)):
    """Flag bad geometry and give it an empty box in the search tree."""
    lower, upper = point_bounds(points, element)
    valid = valid_bounds(lower, upper, wp.abs(radius), domain) and wp.isfinite(radius)
    if radius < scalar_t(0):
        # A single minimum-image chart cannot describe a support that overlaps
        # several copies of the cavity cut out of the solid.
        for axis in range(domain.dim):
            valid = valid and not domain.periodicity[axis]
    for vertex in range(points.shape[1]):
        valid = valid and wp.isfinite(points[element, vertex])
    if not valid:
        wp.atomic_or(status, 0, INVALID)
        return type(lower)(scalar_t(wp.inf)), type(upper)(scalar_t(-wp.inf))
    return lower, upper


@wp.func
def valid_query(position: point_t, support: scalar_t) -> bool:
    return wp.isfinite(position) and wp.isfinite(support) and support >= scalar_t(0)


@wp.kernel(enable_backward=False)
def check_domain(current: domainData, built: domainData, flag: wp.array(dtype=wp.int32)):
    if not valid_domain(current):
        wp.atomic_or(flag, 0, INVALID)
        return
    for axis in range(current.dim):
        if (current.domainMin[axis] != built.domainMin[axis] or current.domainMax[axis] != built.domainMax[axis]
                or current.periodicity[axis] != built.periodicity[axis]):
            wp.atomic_or(flag, 0, STALE)


@wp.kernel(enable_backward=False)
def bound_element_motion(
    rest: wp.array2d(dtype=point_t),
    world: wp.array2d(dtype=point_t),
    radii: wp.array(dtype=scalar_t),
    body_rows: wp.array(dtype=index_t),
    poses: wp.array(dtype=transform_t),
    built_poses: wp.array(dtype=transform_t),
    domain: domainData,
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
    point = world[element, 0]
    centre = pose_translation(pose, point, domain.dim)
    built_centre = pose_translation(built, point, domain.dim)
    # Use one periodic translation for the whole body. Choosing an image
    # independently for each vertex could underestimate rotation.
    shift = minimumImageDistance(centre, built_centre, domain, domain.dim) - (centre - built_centre)
    largest_sq = scalar_t(0)
    for vertex in range(rest.shape[1]):
        previous = place_point(built, rest[element, vertex], domain.dim)
        delta = (world[element, vertex] - previous) + shift
        largest_sq = wp.max(largest_sq, wp.dot(delta, delta))
    wp.atomic_max(motion_sq, 0, largest_sq)


@wp.kernel(enable_backward=False)
def check_particle_margin(
    positions: wp.array(dtype=point_t),
    supports: wp.array(dtype=scalar_t),
    built_positions: wp.array(dtype=point_t),
    built_supports: wp.array(dtype=scalar_t),
    motion_sq: wp.array(dtype=scalar_t),
    domain: domainData,
    flag: wp.array(dtype=wp.int32),
):
    """Check that the build radius covers current support and both motions."""
    row = wp.tid()
    position = positions[row]
    support = supports[row]
    if not valid_query(position, support):
        wp.atomic_or(flag, 0, INVALID)
    elif valid_domain(domain):
        displacement = minimumImageDistance(position, built_positions[row], domain, domain.dim)
        remaining = built_supports[row] - support
        if wp.length(displacement) + wp.sqrt(motion_sq[0]) > remaining:
            wp.atomic_or(flag, 0, STALE)


# The first step builds a list. Its first reuse can already be inside CUDA
# capture. As in Core's mfm/wp_closure.py, register the signatures together
# so Warp never unloads the module after recording check_domain.
for _dim in (1, 2, 3):
    _point = wp.types.vector(length=_dim, dtype=scalar_t)
    _pose = wp.types.matrix(shape=(_dim + 1, _dim + 1), dtype=scalar_t)
    wp.overload(bound_element_motion, {
        "rest": wp.array2d(dtype=_point), "world": wp.array2d(dtype=_point),
        "poses": wp.array(dtype=_pose), "built_poses": wp.array(dtype=_pose),
    })
    wp.overload(check_particle_margin, {
        "positions": wp.array(dtype=_point), "built_positions": wp.array(dtype=_point),
    })
