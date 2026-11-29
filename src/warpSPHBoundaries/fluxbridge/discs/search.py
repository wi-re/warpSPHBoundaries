import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2


@wp.func
def overlaps_disc(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t) -> bool:
    delta = query - centre
    reach = support + radius
    return wp.dot(delta, delta) <= reach * reach
