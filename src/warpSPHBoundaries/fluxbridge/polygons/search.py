import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.bounds import segment_distance_sq
from ..types.geometry import vec2


@wp.func
def overlaps_edge(query: vec2, radius: scalar_t, points: wp.array2d(dtype=vec2),
                  element: int) -> bool:
    return segment_distance_sq(query, points[element, 0], points[element, 1]) <= radius * radius
