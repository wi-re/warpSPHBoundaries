"""Bulk moments with one axial coordinate on a capped circular cylinder."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer, _cap_rim_interval
from cylinder_moments.capped_axis import CapTail, _tail_coefficients, radial_tail
from warpSPHBoundaries.fluxbridge.discs.factored import integrate, poly, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


_MassTail = wp.types.vector(length=16, dtype=scalar_t)
_MixedMassTail = wp.types.vector(length=18, dtype=scalar_t)
_ConeTail = wp.types.vector(length=4, dtype=scalar_t)

_W = 0
_K1 = 1
_MASS = 2
_LAPLACIAN = 3
_SECOND_RADIAL = 4
_HESSIAN = 5


@wp.func
def _first_axial_cap(radius: scalar_t, distance: scalar_t, height: scalar_t,
                     kernel: int, term: int, workspace: poly):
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
        if term == wp.static(_LAPLACIAN) or term == wp.static(_SECOND_RADIAL):
            # For -rW' ∓ W the cap tail is r²W+(2 ∓ 1)T_W.
            multiplier = wp.where(term == wp.static(_LAPLACIAN),scalar_t(1),scalar_t(3))
            for j in range(degree+1):
                tail[j] = multiplier*first_tail[j]
            for j in range(layers.degree+1):
                tail[j] += knot*knot*profile[j]
                tail[j+1] -= scalar_t(2)*knot*profile[j]
                tail[j+2] += profile[j]
        elif term == wp.static(_HESSIAN):
            for j in range(degree+1):
                tail[j] = first_tail[j]
            for j in range(layers.degree+1):
                tail[j] += c*c*profile[j]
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
def _first_axial_pair(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t,
                     kernel: int, term: int, workspace: poly):
    if radius <= scalar_t(0) or upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (_first_axial_cap(radius,distance,lower,kernel,term,workspace)
            - _first_axial_cap(radius,distance,upper,kernel,term,workspace))


@wp.func
def capped_mass_first_axial(radius: scalar_t, distance: scalar_t,
                            lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_z[W] (physical moment divided by h)."""
    return _first_axial_pair(radius,distance,lower,upper,kernel,wp.static(_MASS),_MassTail())


@wp.func
def capped_laplacian_first_axial(radius: scalar_t, distance: scalar_t,
                                 lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_z[ΔW] (physical moment times h)."""
    return _first_axial_pair(radius,distance,lower,upper,kernel,wp.static(_LAPLACIAN),CapTail())


@wp.func
def capped_radial_second_first_axial(radius: scalar_t, distance: scalar_t,
                                     lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_z[Wrr]."""
    return _first_axial_pair(radius,distance,lower,upper,kernel,wp.static(_SECOND_RADIAL),CapTail())


@wp.func
def capped_hessian_zz_weighted_z(radius: scalar_t, distance: scalar_t,
                                 lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support axial Hessian with the spatial test z."""
    return _first_axial_pair(radius,distance,lower,upper,kernel,wp.static(_HESSIAN),CapTail())


@wp.func
def _cap_first_transverse(radius: scalar_t, distance: scalar_t, height: scalar_t,
                          kernel: int, term: int, workspace: poly):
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
    moments = type(workspace)()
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
            rf, moments = radial_measure(scale,lower,upper,workspace)
            whole_arc = not clipped
        radius_middle = near+half*width
        middle = (knot-end)+half*width
        degree = layers.degree
        coefficients = type(workspace)()
        layer = layers.coefficients[i]
        divided = term == wp.static(_K1) or term == wp.static(_HESSIAN)
        if term == wp.static(_MASS):
            tail = _tail_coefficients(knot,degree,layer)
            degree += 2
            for j in range(degree+1):
                coefficients[j] = tail[j]
        elif divided:
            degree -= 1
            if term == wp.static(_K1):
                for j in range(degree+1):
                    coefficients[j] = scalar_t(j+1)*layer[j+1]
            else:
                # Integrate (c²[-W']+2rW)/r with the same measure.
                for j in range(degree+1):
                    coefficients[j] += c*c*scalar_t(j+1)*layer[j+1]
                degree += 1
                for j in range(degree+1):
                    coefficients[j] += scalar_t(2)*knot*layer[j]
                    coefficients[j+1] -= scalar_t(2)*layer[j]
                degree += 1
        elif term == wp.static(_LAPLACIAN) or term == wp.static(_SECOND_RADIAL):
            sign = wp.where(term == wp.static(_LAPLACIAN),-one,one)
            for j in range(degree+1):
                coefficients[j] = (sign-scalar_t(j))*layer[j]
            for j in range(degree):
                coefficients[j] += knot*scalar_t(j+1)*layer[j+1]
        else:
            for j in range(degree+1):
                coefficients[j] = layer[j]
        profile = type(workspace)()
        for j in range(degree,-1,-1):
            if j < degree:
                profile = times_linear(profile,degree-j-1,middle,-half*width)
            profile[0] += coefficients[j]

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
            weighted,zero,near,width,rf,moments,divided,
        )
    return scalar_t(32)*radius*radius*distance*eval_C_d(3,kernel)*total


@wp.func
def cap_mass_first_transverse(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    """Unit-support cap integral of X W, with positive X toward the axis."""
    return _cap_first_transverse(radius,distance,height,kernel,wp.static(_W),_MassTail())


@wp.func
def cap_k1_first_transverse(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    return _cap_first_transverse(radius,distance,height,kernel,wp.static(_K1),_MassTail())


@wp.func
def _mixed_axial_pair(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t,
                     kernel: int, term: int, workspace: poly):
    if upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (_cap_first_transverse(radius,distance,lower,kernel,term,workspace)
            - _cap_first_transverse(radius,distance,upper,kernel,term,workspace))


@wp.func
def capped_gradient_mixed_xz(radius: scalar_t, distance: scalar_t,
                             lower: scalar_t, upper: scalar_t, kernel: int):
    """Unit-support I_Xz[K1], in the plane through the query and cylinder axis."""
    return _mixed_axial_pair(radius,distance,lower,upper,kernel,wp.static(_W),_MassTail())


@wp.func
def capped_mass_mixed_xz(radius: scalar_t, distance: scalar_t,
                        lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_Xz[W]."""
    return _mixed_axial_pair(radius,distance,lower,upper,kernel,wp.static(_MASS),_MixedMassTail())


@wp.func
def capped_laplacian_mixed_xz(radius: scalar_t, distance: scalar_t,
                             lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_Xz[ΔW]."""
    return _mixed_axial_pair(radius,distance,lower,upper,kernel,wp.static(_LAPLACIAN),_MassTail())


@wp.func
def capped_radial_second_mixed_xz(radius: scalar_t, distance: scalar_t,
                                 lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support I_Xz[Wrr]."""
    return _mixed_axial_pair(radius,distance,lower,upper,kernel,wp.static(_SECOND_RADIAL),_MassTail())


@wp.func
def capped_hessian_xz_weighted_z2(radius: scalar_t, distance: scalar_t,
                                 lower: scalar_t, upper: scalar_t, kernel: int):
    """Return the unit-support mixed Hessian with the spatial test z²."""
    return _mixed_axial_pair(radius,distance,lower,upper,kernel,wp.static(_HESSIAN),_MixedMassTail())


@wp.func
def _axial_cone_cap(radius: scalar_t, distance: scalar_t, height: scalar_t):
    c = wp.abs(height)
    delta, gap, far_xy, near, far = _cap_geometry(radius,distance,c)
    zero = scalar_t(0)
    tail = _ConeTail(zero,zero,scalar_t(0.5),-scalar_t(1)/scalar_t(3))
    value, unused_rf, unused_moments, unused_pole, unused_whole = _cap_layer(
        radius,distance,c,delta,gap,far_xy,near,far,scalar_t(1),3,tail,
        zero,_ConeTail(),zero,False,
    )
    return value


@wp.func
def capped_cone_gradient_z(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """Return the unit-support gradient of the normalized linear 3D cone."""
    if radius <= scalar_t(0) or upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return (scalar_t(3)/scalar_t(wp.pi))*(
        _axial_cone_cap(radius,distance,lower)-_axial_cone_cap(radius,distance,upper)
    )
