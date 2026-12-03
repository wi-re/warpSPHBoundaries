"""Unit-support gradient traces on a horizontal pressure plane."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer
from cylinder_moments.capped_bulk import _cap_first_transverse
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t


@wp.func
def _horizontal_trace_x(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    """Integral of X K1 on a unit-support disk cut, with positive X toward the axis."""
    return _cap_first_transverse(radius,distance,height,kernel,True)


@wp.func
def _horizontal_trace_z(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    """Integral of z K1 on a unit-support disk cut."""
    c = wp.abs(height)
    if radius <= scalar_t(0) or c >= scalar_t(1) or c == scalar_t(0):
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    delta, gap, far_xy, near, far = _cap_geometry(radius,distance,c)
    total = scalar_t(0)
    rf = scalar_t(0)
    moments = moments_t()
    pole = scalar_t(0)
    whole_arc = bool(False)
    for i in range(layers.count):
        knot = layers.radii[i]
        # The compact radial tail of K1 is W(r), including each layer's knot.
        value, rf, moments, pole, whole_arc = _cap_layer(
            radius,distance,c,delta,gap,far_xy,near,far,knot,layers.degree,
            layers.coefficients[i],rf,moments,pole,whole_arc,
        )
        total += value
    return height*eval_C_d(3,kernel)*total


@wp.func
def horizontal_pressure_x(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t,
                          height: scalar_t, kernel: int):
    """Return the X trace on the signed, closed axial interval of a nonempty solid."""
    if upper <= lower or height < lower or height > upper:
        return scalar_t(0)
    return _horizontal_trace_x(radius,distance,height,kernel)


@wp.func
def horizontal_pressure_z(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t,
                          height: scalar_t, kernel: int):
    """Return the z trace on the signed, closed axial interval of a nonempty solid."""
    if upper <= lower or height < lower or height > upper:
        return scalar_t(0)
    return _horizontal_trace_z(radius,distance,height,kernel)


@wp.func
def capped_hessian_xz(radius: scalar_t, distance: scalar_t,
                      lower: scalar_t, upper: scalar_t, kernel: int):
    """Unit-support constant-test Hessian, with X toward the cylinder axis."""
    if upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (_horizontal_trace_x(radius,distance,lower,kernel)
            - _horizontal_trace_x(radius,distance,upper,kernel))


@wp.func
def capped_hessian_zz(radius: scalar_t, distance: scalar_t,
                      lower: scalar_t, upper: scalar_t, kernel: int):
    """Unit-support constant-test Hessian along the cylinder axis."""
    if upper <= lower:
        return scalar_t(0)
    return (_horizontal_trace_z(radius,distance,lower,kernel)
            - _horizontal_trace_z(radius,distance,upper,kernel))
