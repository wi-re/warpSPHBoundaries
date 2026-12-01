"""Elementary inner-spline part of the direct Laplacian edge trace."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.line_moments import asinh_over


@wp.func
def asinh_interval(lower: scalar_t, upper: scalar_t, r0: scalar_t, r1: scalar_t,
                   distance: scalar_t) -> scalar_t:
    if lower <= scalar_t(0) and upper >= scalar_t(0):
        log_distance = wp.log(distance)
        return asinh_over(upper, r1, log_distance) - asinh_over(lower, r0, log_distance)
    near = wp.min(wp.abs(lower), wp.abs(upper))
    far = wp.max(wp.abs(lower), wp.abs(upper))
    near_sum = wp.min(r0, r1) + near
    ratio = (upper - lower) * (scalar_t(1) + (near + far) / (r0 + r1)) / near_sum
    if not wp.isfinite(ratio):
        return wp.log(wp.max(r0, r1) + far) - wp.log(near_sum)
    rounded = scalar_t(1) + ratio
    if rounded == scalar_t(1):
        return ratio
    return wp.log(rounded) * (ratio / (rounded - scalar_t(1)))


@wp.func
def inner_spline_laplacian_flux(height: scalar_t, lower: scalar_t, upper: scalar_t,
                                kernel: wp.int32) -> scalar_t:
    """Return d times the inner-shell integral of w'(r)/r, before C₂/h².

    The caller supplies endpoints already clipped to the innermost knot.
    """
    if (kernel != wp.static(KernelFunctions.CubicSpline.value)
            and kernel != wp.static(KernelFunctions.QuarticSpline.value)
            and kernel != wp.static(KernelFunctions.QuinticSpline.value)
            and kernel != wp.static(KernelFunctions.B7.value)):
        return scalar_t(wp.nan)
    distance = wp.abs(height)
    if height == scalar_t(0) or lower >= upper:
        return scalar_t(0)

    width = upper - lower
    d2 = height * height
    lower2 = lower * lower
    upper2 = upper * upper
    product = lower * upper
    cube_difference = width * (upper2 + product + lower2)
    r2_moment = d2 * width + cube_difference / scalar_t(3)
    if kernel == wp.static(KernelFunctions.QuarticSpline.value):
        return height * scalar_t(24) * (r2_moment - width / scalar_t(5))
    if kernel == wp.static(KernelFunctions.B7.value):
        fifth_difference = width * (upper2 * upper2 + upper2 * product + product * product
                                    + product * lower2 + lower2 * lower2)
        r4_moment = d2 * d2 * width + scalar_t(2) * d2 * cube_difference / scalar_t(3) + fifth_difference / scalar_t(5)
        return height * (-scalar_t(1320) * width / scalar_t(343)
                         + scalar_t(240) * r2_moment / scalar_t(7) - scalar_t(120) * r4_moment)

    r0 = wp.sqrt(d2 + lower2)
    r1 = wp.sqrt(d2 + upper2)
    dr = width * (upper + lower) / (r0 + r1)
    inverse = asinh_interval(lower, upper, r0, r1, distance)
    r_moment = (width * r0 + upper * dr + d2 * inverse) / scalar_t(2)
    if kernel == wp.static(KernelFunctions.CubicSpline.value):
        return height * (scalar_t(9) * r_moment - scalar_t(6) * width)
    sr3_difference = width * r0 * r0 * r0 + upper * dr * (r1 * r1 + r0 * r1 + r0 * r0)
    r3_moment = (sr3_difference + scalar_t(3) * d2 * r_moment) / scalar_t(4)
    return height * (-scalar_t(50) * r3_moment + scalar_t(40) * r2_moment
                     - scalar_t(40) * width / scalar_t(9))
