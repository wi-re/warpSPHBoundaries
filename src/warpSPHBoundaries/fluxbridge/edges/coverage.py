"""Area and cone edge shares on a supplied interval, including wedge-clipped spans."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import moments_t
from .line_moments import integrate_layer
from .spatial_moments import clipped_line


@wp.func
def area_share(d: scalar_t, lo: scalar_t, hi: scalar_t) -> scalar_t:
    line = clipped_line(d,lo,hi,scalar_t(1))
    if line.hi <= line.lo or d == scalar_t(0):
        return scalar_t(0)
    return d*(line.hi-line.lo-line.signed_angle/d)/scalar_t(2)


@wp.func
def cone_trace(d: scalar_t, lo: scalar_t, hi: scalar_t) -> scalar_t:
    # Multiply by the negative unit normal and 3/(pi*h) for the gradient.
    coeff = moments_t()
    coeff[1] = scalar_t(1)
    return integrate_layer(d*d,lo,hi,scalar_t(1),1,coeff)


@wp.func
def half_plane_span(d: scalar_t, lo: scalar_t, hi: scalar_t, offset: scalar_t,
                    tangent: scalar_t, normal: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Clip to offset + tangent*s + normal*d > 0, in the edge chart."""
    intercept = offset + normal*d
    if tangent > scalar_t(0):
        lo = wp.max(lo,-intercept/tangent)
    elif tangent < scalar_t(0):
        hi = wp.min(hi,-intercept/tangent)
    elif intercept <= scalar_t(0):
        hi = lo
    return lo,hi
