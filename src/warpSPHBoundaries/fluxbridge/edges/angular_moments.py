"""Compact Hessian and projected-viscosity shares. Powers include both tensor axes."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..types.geometry import vec2
from .laplacian import laplacian_flux
from .surface_moments import cutoff_tangent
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


@wp.func
def hessian_component_flux(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int,
                           tangent: vec2, normal: vec2, j: int, k: int) -> scalar_t:
    """Edge flux of ∂_k w along normal component j, before C₂/h²."""
    normal_derivative = laplacian_flux(d, lo, hi, kernel)
    tangent_derivative = -cutoff_tangent(d, lo, hi, kernel)
    return normal[j]*(normal[k]*normal_derivative + tangent[k]*tangent_derivative)
