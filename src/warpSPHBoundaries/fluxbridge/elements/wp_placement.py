"""Place authored boundary elements using the frontend body transforms."""

import warp as wp
from warpSPHCore.wp_type_config import index_t

from ..math.transforms import place_point
from ..types.geometry import point_t, transform_t


@wp.kernel(enable_backward=False)
def _place_elements(
    rest: wp.array2d(dtype=point_t),
    body_rows: wp.array(dtype=index_t),
    transforms: wp.array(dtype=transform_t),
    dimension: int,
    world: wp.array2d(dtype=point_t),
):
    element = wp.tid()
    transform = transforms[body_rows[element]]
    for point in range(rest.shape[1]):
        world[element, point] = place_point(transform, rest[element, point], dimension)
