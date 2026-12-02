"""Elementary scalar helpers for the analytic endpoint functions."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t


@wp.func
def log1p(t: scalar_t) -> scalar_t:
    rounded = scalar_t(1) + t
    if rounded == scalar_t(1):
        return t
    return wp.log(rounded) * (t / (rounded - scalar_t(1)))
