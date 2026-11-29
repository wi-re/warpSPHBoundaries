"""Place authored boundary elements using the frontend body transforms."""

import warp as wp
from warpSPHCore.wp_type_config import index_t, scalar_t

from ..bounds import vec2

vec3 = wp.types.vector(length=3, dtype=scalar_t)
mat33 = wp.types.matrix(shape=(3, 3), dtype=scalar_t)


@wp.func
def place_point(transform: mat33, point: vec2, weight: scalar_t) -> vec2:
    transformed = transform * vec3(point[0], point[1], weight)
    return vec2(transformed[0], transformed[1])


@wp.kernel(enable_backward=False)
def _place_elements(
    rest: wp.array2d(dtype=vec2),
    body_rows: wp.array(dtype=index_t),
    transforms: wp.array(dtype=mat33),
    world: wp.array2d(dtype=vec2),
):
    element = wp.tid()
    transform = transforms[body_rows[element]]
    for point in range(rest.shape[1]):
        world[element, point] = place_point(transform, rest[element, point], scalar_t(1))
