"""Bulk moments with one axial coordinate on a capped circular cylinder."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer, _cap_rim_interval
from cylinder_moments.capped_axis import CapTail, _tail_coefficients, radial_tail
from disc_moments.factored import integrate, poly, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


_MassTail = wp.types.vector(length=16, dtype=scalar_t)


@wp.func
def _first_axial_cap(radius: scalar_t, distance: scalar_t, height: scalar_t,
                     kernel: int, laplacian: bool, workspace: poly):
    c = wp.abs(height)
    if c >= scalar_t(1):
        return scalar_t(0)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    delta, gap, far_xy, near, far = _cap_geometry(radius,distance,c)
    total = scalar_t(0)
    rf = scalar_t(0)
    moments = type(workspace)()
    pole = scalar_t(0)
    whole_arc = bool(False)
    for i in range(layers.count):
        knot = layers.radii[i]
        if c >= knot:
            continue
        profile = layers.coefficients[i]
        tail = type(workspace)()
        first_tail = _tail_coefficients(knot,layers.degree,profile)
        degree = layers.degree+2
        if laplacian:
            # ∫_q^k s[-sW'(s)-W(s)] ds = q²W(q) + ∫_q^k sW(s) ds.
            for j in range(degree+1):
                tail[j] = first_tail[j]
            for j in range(layers.degree+1):
                tail[j] += knot*knot*profile[j]
                tail[j+1] -= scalar_t(2)*knot*profile[j]
                tail[j+2] += profile[j]
        else:
            tail = radial_tail(knot,degree,first_tail,workspace)
            degree += 2
        value, rf, moments, pole, whole_arc = _cap_layer(
            radius,distance,c,delta,gap,far_xy,near,far,knot,degree,tail,
            rf,moments,pole,whole_arc,
        )
        total += value
    return eval_C_d(3,kernel)*total


@wp.func
def capped_mass_first_axial(radius: scalar_t, distance: scalar_t,
                            lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_z[W] (physical moment divided by h)."""
    if radius <= scalar_t(0) or upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (_first_axial_cap(radius,distance,lower,kernel,False,_MassTail())
            - _first_axial_cap(radius,distance,upper,kernel,False,_MassTail()))


@wp.func
def capped_laplacian_first_axial(radius: scalar_t, distance: scalar_t,
                                 lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_z[ΔW] (physical moment times h)."""
    if radius <= scalar_t(0) or upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (_first_axial_cap(radius,distance,lower,kernel,True,CapTail())
            - _first_axial_cap(radius,distance,upper,kernel,True,CapTail()))


@wp.func
def _cap_first_transverse(radius: scalar_t, distance: scalar_t, height: scalar_t,
                          kernel: int, kernel_derivative: bool):
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    c = wp.abs(height)
    if distance == zero or radius <= zero or c >= one:
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    unused_delta, gap, far_xy, near, far = _cap_geometry(radius,distance,c)
    span = scalar_t(4)*radius*distance
    total = scalar_t(0)
    rf = scalar_t(0)
    moments = _MassTail()
    whole_arc = bool(False)
    for i in range(layers.count):
        knot = layers.radii[i]
        if c >= knot:
            continue
        footprint = wp.sqrt((knot-c)*(knot+c))
        if footprint <= gap:
            # The entire support slice is present or the cap is disjoint.
            continue
        clipped, end, sine2, cosine2, lower, unused_chord = _cap_rim_interval(
            radius,distance,footprint,gap,far_xy,near,far,knot,
        )
        width = (sine2*span)/(end+near)
        if clipped or not whole_arc:
            scale = scalar_t(2)*near/(end+near)
            upper = one + width/(far+near)
            rf, moments = radial_measure(scale,lower,upper,_MassTail())
            whole_arc = not clipped
        radius_middle = near+half*width
        middle = (knot-end)+half*width
        derivative = wp.where(kernel_derivative,int(1),int(0))
        degree = layers.degree-derivative
        profile = _MassTail()
        for j in range(degree,-1,-1):
            if j < degree:
                profile = times_linear(profile,degree-j-1,middle,-half*width)
            multiplier = scalar_t(1)
            if kernel_derivative:
                multiplier = scalar_t(j+1)
            profile[0] += multiplier*layers.coefficients[i,j+derivative]

        # v=(r-near)/(end-near), with 0<=v<=1. Retain the positive factors
        # sin²(t)=sin²(psi) v (r+near)/(end+near) and
        # cos²(t)=cos²(psi)+sin²(psi)(1-v)(r+end)/(end+near).
        inverse = one/(end+near)
        slope = half*width*inverse
        w = times_linear(profile,degree,half,half)
        w = times_linear(w,degree+1,(radius_middle+near)*inverse,slope)
        side = times_linear(w,degree+2,half,-half)
        side = times_linear(side,degree+3,(radius_middle+end)*inverse,slope)
        weighted = cosine2*w + sine2*side
        total += (sine2*wp.sqrt(sine2)*inverse)*integrate(
            weighted,zero,near,width,rf,moments,kernel_derivative,
        )
    return scalar_t(32)*radius*radius*distance*eval_C_d(3,kernel)*total


@wp.func
def cap_mass_first_transverse(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    """Unit-support cap integral of X W, with positive X toward the axis."""
    return _cap_first_transverse(radius,distance,height,kernel,False)


@wp.func
def capped_gradient_mixed_xz(radius: scalar_t, distance: scalar_t,
                             lower: scalar_t, upper: scalar_t, kernel: int):
    """Unit-support I_Xz[K1], in the plane through the query and cylinder axis."""
    if upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (cap_mass_first_transverse(radius,distance,lower,kernel)
            - cap_mass_first_transverse(radius,distance,upper,kernel))
