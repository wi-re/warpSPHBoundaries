"""Analytic terms of disc elements.

A disc element of signed radius R and centre c is a solid disc for R > 0
and the exterior of the circle for R < 0. Its gradient
G = int grad_x W(x - y) dy reduces by the divergence theorem to the
boundary arc inside the query support. G is radial,
G = sign(R) g (x - c)/|x - c|, and g is the factored Carlson arc flux of
`factored.disc_flux` at unit support, scaled by 1/h. It is exact for every
radius and query position (docs/derivations/disc-moments.md).

C - λI = -int_(arc) y W n^T ds. With A = (x - c)/|x - c|, B perpendicular
to it, d = |x - c|/h and rho = |R|/h, reflection leaves

    C - λI = -sign(R) (C_2 / d^2) [I_A A A^T + I_B B B^T],
    I_A = int w (2d(rho - d) - L)(2d rho - L) du,
    I_B = int w (r - a)(r + a)(b - r)(b + r) du,

over the half-angle u at the centre, with r the query distance in
supports, L = r^2 - a^2, a = |d - rho| and b = d + rho
(`factored.disc_trace_moments`). A concentric query sees the whole circle
at r = rho: C - λI = -sign(R) pi C_2 rho^2 w(rho) I.

The tensile gradient T = int (W/W(0,h))^4 grad_x W dy is the gradient
with w' replaced by w^4 w'. It is radial like G, and
`factored.disc_tensile_flux` contracts Chebyshev moments of the same
Carlson arc measure with the degree-42 (C4) or degree-27 (C2) polynomial,
which it forms in the Bernstein basis.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import moments_t
from ..types.geometry import mat22, vec2
from ..types.terms import Term
from .factored import WIDTH, disc_flux, disc_tensile_flux, disc_trace_moments, poly
from .volume import (FIRST_LAPLACIAN, FIRST_MASS, MORRIS, OCCUPANCY, disc_cover,
                     disc_support_moments, disc_volume_moment)

# Requests this discretization evaluates.
TERMS = frozenset({Term.kernel_gradient, Term.kernel_laplacian, Term.affine_gradient_trace,
                   Term.kernel_occupancy, Term.kernel_first_moment, Term.laplacian_first_moment,
                   Term.morris_weight, Term.cover_vector, Term.sector_area, Term.kernel_tensile_gradient,
                   Term.reflected_image})
TERM_KERNELS = {Term.kernel_occupancy: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4}),
                Term.kernel_tensile_gradient: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4})}

_occupancy_moments = wp.types.vector(length=WIDTH["Wendland4"], dtype=scalar_t)
# Maximum layer degree is eleven. The first-moment reductions need four
# additional degrees for W and two for its Laplacian.
_first_mass_coefficients = wp.types.vector(length=16, dtype=scalar_t)
_first_laplacian_coefficients = wp.types.vector(length=14, dtype=scalar_t)
# The Morris normal flux has degree at most degree(W) + 1.
_morris_coefficients = wp.types.vector(length=13, dtype=scalar_t)


@wp.func
def disc_morris_weight(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                       kernel: wp.int32) -> scalar_t:
    """Integral of -W'(r)/r over occupied area, in inverse length squared."""
    weight = disc_volume_moment(radius / support, wp.length(query - centre) / support,
                                kernel, wp.static(MORRIS), _morris_coefficients())
    return weight / (support * support)


@wp.func
def disc_kernel_occupancy(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                          kernel: wp.int32) -> scalar_t:
    """Integral of Wendland C2 or C4 over the occupied part of the query support."""
    return disc_volume_moment(radius / support, wp.length(query - centre) / support,
                              kernel, wp.static(OCCUPANCY), _occupancy_moments())


@wp.func
def disc_cover_vector(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t) -> vec2:
    outward = query - centre
    axial = disc_cover(wp.abs(radius) / support, wp.length(outward) / support)
    return wp.normalize(outward) * (wp.sign(radius) * support * support * axial)


@wp.func
def _disc_first_moment(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                       kernel: wp.int32, term: int, coefficients: poly) -> vec2:
    outward = query - centre
    distance = wp.length(outward)
    if distance == scalar_t(0):
        return vec2(scalar_t(0))
    axial = wp.sign(radius) * disc_volume_moment(wp.abs(radius) / support, distance / support,
                                                kernel, term, coefficients)
    return (axial / distance) * outward


@wp.func
def disc_kernel_first_moment(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                             kernel: wp.int32) -> vec2:
    return support * _disc_first_moment(query, support, centre, radius, kernel,
                                        wp.static(FIRST_MASS), _first_mass_coefficients())


@wp.func
def disc_laplacian_first_moment(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                                kernel: wp.int32) -> vec2:
    return _disc_first_moment(query, support, centre, radius, kernel, wp.static(FIRST_LAPLACIAN),
                              _first_laplacian_coefficients()) / support


@wp.func
def disc_kernel_laplacian(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                          kernel: wp.int32) -> scalar_t:
    """Signed radial derivative flux through the disc arc in the support."""
    # Wendland6 needs degree 11 for the Laplacian contraction, the highest
    # degree among the layered profiles. The gradient contraction is unused.
    h_inv = scalar_t(1) / support
    unused, laplacian = disc_flux(wp.abs(radius) * h_inv, wp.length(query - centre) * h_inv,
                                 kernel, moments_t(), False)
    return wp.sign(radius) * laplacian * h_inv * h_inv

# The gradient contraction raises the profile degree by four; Wendland6
# needs the widest workspace.
_gradient_coefficients = wp.types.vector(length=max(WIDTH.values()), dtype=scalar_t)
# The affine trace contracts the layer polynomial (degree eleven at most)
# with four further linear factors.
_trace_coefficients = wp.types.vector(length=16, dtype=scalar_t)


@wp.func
def disc_kernel_gradient(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                         kernel: wp.int32) -> vec2:
    """Integral of grad_x W over the disc's solid within the support, in inverse length."""
    delta = query - centre
    distance = wp.length(delta)
    if distance == scalar_t(0):
        return vec2(scalar_t(0), scalar_t(0))
    h_inv = scalar_t(1) / support
    gradient, unused = disc_flux(wp.abs(radius) * h_inv, distance * h_inv, kernel,
                                 _gradient_coefficients(), True)
    return delta * (wp.sign(radius) * gradient * h_inv / distance)


@wp.func
def _world_trace(delta: vec2, distance: scalar_t, d: scalar_t, rho: scalar_t, radius: scalar_t,
                 kernel: wp.int32, axial: scalar_t, transverse: scalar_t) -> mat22:
    norm = eval_C_d(2, kernel)
    if distance == scalar_t(0):
        isotropic = scalar_t(0)
        if rho < scalar_t(1):
            isotropic = -wp.sign(radius) * scalar_t(wp.pi) * norm * rho * rho * eval_k(rho, 2, kernel)
        return mat22(isotropic, scalar_t(0), scalar_t(0), isotropic)
    scale = -wp.sign(radius) * norm / (d * d)
    axis = delta / distance
    normal = vec2(-axis[1], axis[0])
    return wp.outer(axis, axis) * (scale * axial) + wp.outer(normal, normal) * (scale * transverse)


@wp.func
def disc_affine_trace(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                      kernel: wp.int32) -> mat22:
    """C - λI of the disc's solid within the support; dimensionless (module docstring)."""
    delta = query - centre
    distance = wp.length(delta)
    rho = wp.abs(radius) / support
    d = distance / support
    axial, transverse = scalar_t(0), scalar_t(0)
    if distance > scalar_t(0):
        axial, transverse = disc_trace_moments(rho, d, kernel, _trace_coefficients())
    return _world_trace(delta, distance, d, rho, radius, kernel, axial, transverse)


# One Wendland layer. C4 has degree eight, plus four angular factors.
_support_coefficients = wp.types.vector(length=13, dtype=scalar_t)


@wp.func
def disc_support(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t, kernel: wp.int32):
    delta = query - centre
    distance = wp.length(delta)
    d = distance / support
    rho = radius / support
    mass, cover, axial, transverse = disc_support_moments(rho, d, kernel, _support_coefficients())
    trace = _world_trace(delta, distance, d, wp.abs(rho), radius, kernel, axial, transverse)
    return mass, wp.normalize(delta) * (wp.sign(radius) * support * support * cover), trace


# The C4 tensile contraction reaches degree 42.
_tensile_coefficients = wp.types.vector(length=43, dtype=scalar_t)


@wp.func
def disc_tensile_gradient(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                          kernel: wp.int32) -> vec2:
    """Integral of (W/W(0,h))^4 grad_x W over the disc's solid, in inverse length."""
    delta = query - centre
    distance = wp.length(delta)
    if distance == scalar_t(0):
        return vec2(scalar_t(0), scalar_t(0))
    h_inv = scalar_t(1) / support
    radial = disc_tensile_flux(wp.abs(radius) * h_inv, distance * h_inv, kernel, _tensile_coefficients())
    return delta * (wp.sign(radius) * radial * h_inv / distance)
