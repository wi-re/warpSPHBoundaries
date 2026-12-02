"""Compact Hessian and projected-viscosity shares. Powers include both tensor axes."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .spatial_moments import compact_moment


@wp.func
def projected_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    if t+n < 2:
        return scalar_t(wp.nan)
    return compact_moment(d,lo,hi,kernel,t,n,-4,0,1,0)


@wp.func
def hessian_radial_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int, t: int, n: int) -> scalar_t:
    if t+n < 2:
        return scalar_t(wp.nan)
    return compact_moment(d,lo,hi,kernel,t,n,-4,0,-1,1)
