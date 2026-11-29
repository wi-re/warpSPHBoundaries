"""Place points with the frontend's homogeneous body transforms."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import point_t, transform_t


@wp.func
def place_point(transform: transform_t, point: point_t, dimension: int) -> point_t:
    homogeneous = wp.vector(scalar_t(1), length=transform[0].length, dtype=scalar_t)
    for axis in range(dimension):
        homogeneous[axis] = point[axis]
    transformed = transform * homogeneous
    result = type(point)(scalar_t(0))
    for axis in range(dimension):
        result[axis] = transformed[axis]
    return result


@wp.func
def pose_translation(transform: transform_t, point: point_t, dimension: int) -> point_t:
    """Read the translation with the same vector type as the world point."""
    result = type(point)(scalar_t(0))
    for axis in range(dimension):
        result[axis] = transform[axis, dimension]
    return result
