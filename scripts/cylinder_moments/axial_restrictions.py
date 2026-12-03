"""Pressure and approach cuts whose positive domains are axial intervals."""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import capped_gradient_z
from cylinder_moments.capped_bulk import capped_gradient_mixed_xz
from cylinder_moments.coaxial import K1, PROJECTED, _interval, _tail
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


_Intervals = wp.types.vector(length=4,dtype=scalar_t)
PRESSURE_X_SLOPE = wp.constant(0)
PRESSURE_Z_CONSTANT = wp.constant(2)


@wp.func
def axial_positive_pressure_interval(lower: scalar_t, upper: scalar_t,
                                     pressure: scalar_t, slope: scalar_t):
    """Retain the part of the signed support interval where p+slope*z>0."""
    zero = scalar_t(0)
    lo = wp.max(lower,scalar_t(-1))
    hi = wp.min(upper,scalar_t(1))
    if hi <= lo:
        return _Intervals()
    # A root outside unit support changes at most a measure-zero endpoint.
    if wp.abs(pressure) >= wp.abs(slope):
        if pressure > zero:
            return _Intervals(lo,hi,zero,zero)
        return _Intervals()
    root = -pressure/slope
    if slope > zero:
        lo = wp.max(lo,root)
    else:
        hi = wp.min(hi,root)
    if hi <= lo:
        return _Intervals()
    return _Intervals(lo,hi,zero,zero)


@wp.func
def axial_approach_intervals(lower: scalar_t, upper: scalar_t,
                             relative: scalar_t, strain: scalar_t):
    """Retain z*(relative-strain*z)>0, as at most two signed intervals."""
    zero = scalar_t(0)
    lo = wp.max(lower,scalar_t(-1))
    hi = wp.min(upper,scalar_t(1))
    if hi <= lo:
        return _Intervals()
    if relative == zero:
        if strain < zero:
            # The single excluded point z=0 has zero volume.
            return _Intervals(lo,hi,zero,zero)
        return _Intervals()
    if wp.abs(relative) >= wp.abs(strain):
        # The second root lies at or beyond the support rim, or strain is zero.
        if relative > zero:
            return _Intervals(wp.max(lo,zero),hi,zero,zero)
        return _Intervals(lo,wp.min(hi,zero),zero,zero)
    root = relative/strain
    first = wp.min(zero,root)
    second = wp.max(zero,root)
    if strain > zero:
        return _Intervals(wp.max(lo,first),wp.min(hi,second),zero,zero)
    return _Intervals(lo,wp.min(hi,first),wp.max(lo,second),hi)


@wp.func
def _coaxial_axial_pair(radius: scalar_t, axial: _Intervals, kernel: int, family: int,
                        power: int, constant: scalar_t, linear: scalar_t):
    """Integrate z**power*(constant+linear*z) times a radial profile."""
    zero = scalar_t(0)
    if radius <= zero or (axial[1] <= axial[0] and axial[3] <= axial[2]):
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    result = scalar_t(0)
    for layer in range(layers.count):
        knot = layers.radii[layer]
        tail = _tail(layers.coefficients[layer],layers.degree,knot,0,family)
        for pair in range(2):
            lo = axial[2*pair]
            hi = axial[2*pair+1]
            if hi <= lo:
                continue
            if constant != zero:
                result += constant*_interval(tail,radius,lo,hi,knot,power)
            if linear != zero:
                result += linear*_interval(tail,radius,lo,hi,knot,power+1)
    return scalar_t(2)*scalar_t(wp.pi)*eval_C_d(3,kernel)*result


@wp.func
def coaxial_positive_axial_pressure(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                                    pressure: scalar_t, slope: scalar_t, kernel: int):
    """Unit-support axial integral of max(p+slope*z,0) times z K1."""
    axial = axial_positive_pressure_interval(lower,upper,pressure,slope)
    return _coaxial_axial_pair(radius,axial,kernel,K1,1,pressure,slope)


@wp.func
def coaxial_projected_axial_approach(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                                     relative: scalar_t, strain: scalar_t, kernel: int):
    """Approach-restricted integral of z²*(relative-strain*z) times W_r/r³."""
    axial = axial_approach_intervals(lower,upper,relative,strain)
    return _coaxial_axial_pair(radius,axial,kernel,PROJECTED,2,relative,-strain)


@wp.func
def offset_positive_axial_pressure_part(radius: scalar_t, distance: scalar_t,
                                        lower: scalar_t, upper: scalar_t,
                                        pressure: scalar_t, slope: scalar_t,
                                        kernel: int, part: int):
    """One available contribution: slope*C_Xz or constant*G_z on the positive slab."""
    zero = scalar_t(0)
    axial = axial_positive_pressure_interval(lower,upper,pressure,slope)
    lo, hi = axial[0],axial[1]
    if radius <= zero or hi <= lo:
        return zero
    if part == PRESSURE_X_SLOPE:
        if slope == zero:
            return zero
        return slope*capped_gradient_mixed_xz(radius,distance,lo,hi,kernel)
    if part == PRESSURE_Z_CONSTANT:
        if pressure == zero:
            return zero
        return pressure*capped_gradient_z(radius,distance,lo,hi,kernel)
    return scalar_t(wp.nan)
