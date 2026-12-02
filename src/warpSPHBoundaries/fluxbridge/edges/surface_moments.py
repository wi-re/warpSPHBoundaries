"""Polynomial moments for traction, torque and prescribed flux on a supplied surface span."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.wp_type_config import scalar_t


@wp.func
def surface_moment(d: scalar_t, lo: scalar_t, hi: scalar_t, tangent: int, normal: int) -> scalar_t:
    if lo >= hi:
        return scalar_t(0)
    difference = scalar_t(1)
    power = scalar_t(1)
    for k in range(tangent):
        power *= lo
        difference = hi*difference+power
    return wp.pow(d,scalar_t(normal))*(hi-lo)*difference/scalar_t(tangent+1)


@wp.func
def cutoff_tangent(d: scalar_t, lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """Tangent component of the moving-cutoff line integral of y K1."""
    if lo >= hi:
        return scalar_t(0)
    a = wp.min(scalar_t(1), wp.sqrt(d*d+lo*lo))
    b = wp.min(scalar_t(1), wp.sqrt(d*d+hi*hi))
    return eval_k(a,2,kernel)-eval_k(b,2,kernel)
