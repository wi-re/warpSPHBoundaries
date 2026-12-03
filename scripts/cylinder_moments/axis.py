"""Normalized occupancy and direct Laplacian on an infinite cylinder's axis.

The query is on the axis of the filled, uncapped cylinder. Only the radius
and query support matter. These Warp functions are standalone numerical work
and have no fluxbridge capability or consumer registration.
"""

import warp as wp

from warpSPHCore.kernels.eval_kernel import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.laplacian import laplacian_flux
from warpSPHBoundaries.fluxbridge.math.elementary import log1p
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t


@wp.func
def _occupancy_layer(a: scalar_t, knot: scalar_t, degree: int, coefficients: moments_t):
    """Integral over the solid of one radial power layer, divided by 4π."""
    zero = scalar_t(0)
    one = scalar_t(1)
    # T_k = integral of (knot-r)^k over the positive axial chord.
    # B_k is the full axial integral minus T_k. The radial primitive
    # gives the mass I_k = knot*B_(k+1)/(k+1) - B_(k+2)/(k+2).
    # Advancing S_k = 2*knot*B_k/k - a²*U_k directly removes the
    # cancellation of logarithmic terms for a thin cylinder.
    chord = zero
    seed = knot
    inverse = zero
    if a < knot:
        chord = wp.sqrt((knot - a) * (knot + a))
        seed = a * (a / (knot + chord))
        if chord <= a:
            inverse = log1p((chord + (knot - a)) / a)
        else:
            inverse = wp.log(knot + chord) - wp.log(a)
        inverse = a * (a * inverse)

    trace = chord
    scaled_trace = a * (a * trace)
    mass_seed = knot * knot * seed + scaled_trace
    total = coefficients[0] * (mass_seed / scalar_t(3))
    for k in range(1, degree + 1):
        order = scalar_t(k)
        next_trace = (order / (order + one)) * (knot * trace - inverse)
        # U_k = knot U_(k-1) - T_(k-1), scaled by a².
        inverse = knot * inverse - scaled_trace
        trace = next_trace
        scaled_trace = a * (a * trace)
        mass_seed = (order / (order + scalar_t(2))) * knot * mass_seed + scaled_trace
        total += coefficients[k] * (mass_seed / (order + scalar_t(3)))
    return total


@wp.func
def cylinder_axis_occupancy(radius: scalar_t, support: scalar_t, kernel: int):
    """Return the dimensionless integral of normalized 3D W."""
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    a = radius / support
    if a == scalar_t(0):
        return scalar_t(0)
    if a >= scalar_t(1):
        return scalar_t(1)
    total = scalar_t(0)
    for layer in range(layers.count):
        total += _occupancy_layer(a, layers.radii[layer], layers.degree, layers.coefficients[layer])
    return scalar_t(4) * scalar_t(wp.pi) * eval_C_d(3, kernel) * total


@wp.func
def cylinder_axis_laplacian(radius: scalar_t, support: scalar_t, kernel: int):
    """Return the direct constant Laplacian in physical inverse-length squared."""
    a = radius / support
    if a >= scalar_t(1) or a == scalar_t(0):
        return scalar_t(0)
    # The side has constant transverse normal distance a. Its full axial
    # trace is the same radial chord integral as the straight-edge flux.
    axial_flux = laplacian_flux(a, scalar_t(-1), scalar_t(1), kernel)
    normalized = (scalar_t(2) * scalar_t(wp.pi) * eval_C_d(3, kernel) * a) * axial_flux
    return (normalized / support) / support
