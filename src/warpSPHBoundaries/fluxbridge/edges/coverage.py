"""Area and cone edge shares on a supplied interval, including wedge-clipped spans."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import moments_t
from ..types.geometry import vec2
from .line_moments import integrate_layer, signed_chord_angle
from .spatial_moments import clipped_line


@wp.func
def area_share(d: scalar_t, lo: scalar_t, hi: scalar_t) -> scalar_t:
    line = clipped_line(d,lo,hi,scalar_t(1))
    if line.hi <= line.lo or d == scalar_t(0):
        return scalar_t(0)
    return (d*(line.hi-line.lo)-line.signed_angle)/scalar_t(2)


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


@wp.func
def sector_edge(d: scalar_t, lo: scalar_t, hi: scalar_t, tangent: vec2,
                axis: vec2, sine: scalar_t, cosine: scalar_t, fan: bool) -> scalar_t:
    """Signed area of the origin-to-edge triangle inside a unit circular sector.

    Integrate the unit sector angle first, then replace its area by the
    straight triangle wherever the edge lies inside the circle. The radial
    clipping faces have zero area in this fan. A zero axis selects the disk.
    Directed contours add the occupied angle once per body and need only
    the compact correction (fan=False).
    """
    normal = vec2(tangent[1], -tangent[0])
    wide = cosine < scalar_t(0)
    if wide:
        axis = -axis
        cosine = -cosine
    full = area_share(d, lo, hi)
    if fan:
        full += signed_chord_angle(d, lo, hi) / scalar_t(2)
    if wp.dot(axis, axis) == scalar_t(0):
        return full
    side = vec2(-axis[1], axis[0])
    left = sine * axis + cosine * side
    right = sine * axis - cosine * side
    lo, hi = half_plane_span(d, lo, hi, scalar_t(0), wp.dot(left, tangent), wp.dot(left, normal))
    lo, hi = half_plane_span(d, lo, hi, scalar_t(0), wp.dot(right, tangent), wp.dot(right, normal))
    clipped = area_share(d, lo, hi)
    if fan:
        clipped += signed_chord_angle(d, lo, hi) / scalar_t(2)
    if wide:
        return full - clipped
    return clipped
