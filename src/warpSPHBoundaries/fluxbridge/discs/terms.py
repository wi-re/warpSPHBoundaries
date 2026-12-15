"""Analytic terms of disc elements.

For a solid disc of radius rho h and a query at distance A h from its
centre, the divergence theorem reduces G = int grad_x W dy over the disc
to its boundary arc inside the support. G is radial,
G = g (x - c)/|x - c|, with

    g = -(C rho / h) int k(r) cos(phi) dphi,  r^2 = A^2 + rho^2 - 2 A rho cos(phi).

With w = sqrt(b) sin(phi/2), b = 4 A rho and a = (A - rho)^2, this is
exactly the straight-edge integral at distance |A - rho|, r^2 = a + w^2,
weighted by the tube-map Jacobian:

    g = -(C/h) sqrt(rho/A) int k(sqrt(a + w^2)) f(w^2/b) dw,
    f(z) = (1 - 2z)(1 - z)^(-1/2) = 1 - 3/2 z - 5/8 z^2 - 7/16 z^3 - ...

The approved model truncates f after z^5 (TUBE_ORDER). The coefficients
decrease in magnitude, so the truncation is below
|f_6| z^6 / (1 - z) relative to the straight-edge magnitude, with
z <= 1/(4 rho (rho - 1)). The model is defined for rho >= 2 (RHO_MIN),
where this bound is at most 1.2e-6. Smaller discs return NaN, and
require_terms rejects them at setup.

Each kernel layer c_k (R - r)^k_+ is integrated over the full chord
|w| <= sqrt(R^2 - a), where u = R - r vanishes at both ends. The moments
T(n,k) of w^(2n) u^k and a V(n,k) of a w^(2n) u^k / r then satisfy

    (2n + 1 + k) T(n,k) = k (R T(n,k-1) - a V(n,k-1)),
    a V(n,k) = R a V(n,k-1) - a T(n,k-1),
    T(n,0) = 2 c^(2n+1) / (2n + 1),
    a V(n,0) = (2 a c^(2n-1) R - (2n - 1) a (a V(n-1,0))) / (2n),
    a V(0,0) = 2 a asinh(c / sqrt(a)),

with c = sqrt(R^2 - a). They are the straight-edge recurrences with an
even weight and no endpoint terms.

C - λI = -int_(arc) y W n^T ds (docs/discretization-interface.md) uses the
same moments. With a = (x - c)/|x - c|, b perpendicular to it, the arc point
s = c + rho h e(phi) and its normal e,

    C - λI = -C rho [(rho J_d - (A - rho) I_c) a a^T + rho I_ss b b^T],

with I_c = int k cos(phi) dphi (the gradient's integral),
J_d = int k (cos^2(phi) - cos(phi)) dphi and I_ss = int k sin^2(phi) dphi.
Each is (2/sqrt(b)) int k(sqrt(a + w^2)) f(w^2/b) dw with its own weight:
f_c(z) = (1 - 2z)(1 - z)^(-1/2), f_d(z) = -2z(1 - 2z)(1 - z)^(-1/2) and
f_s(z) = 4z(1 - z)^(1/2). The model truncates each after z^5, on the same
radius range. Beyond z^5 the coefficients of each weight keep one sign and
decrease in magnitude, so each truncation is below |f_6| z^6 / (1 - z)
relative to (2/sqrt(b)) int k dw; |f_6| is 273/1024, 77/128 and 7/64 for c, d, s.
What is missing for an exact disc term is the elliptic reduction of
docs/derivations/disc-moments.md, as for the gradient. The constant
Laplacian uses that reduction through the factored Carlson arc flux.
"""

import math

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..edges.tensile_trace import beta_weights, chord_weights
from ..math.kernel_layers import kernel_layers, moments_t
from ..types.geometry import mat22, vec2
from ..types.terms import Term
from .factored import WIDTH, disc_flux, poly
from .volume import (FIRST_LAPLACIAN, FIRST_MASS, MORRIS, OCCUPANCY, disc_cover,
                     disc_occupancy_cover, disc_volume_moment)

TUBE_ORDER = 5
RHO_MIN = 2.0

# Requests this discretization evaluates, each within its support domain.
TERMS = frozenset({Term.kernel_gradient, Term.kernel_tensile_gradient, Term.kernel_laplacian, Term.affine_gradient_trace,
                   Term.kernel_occupancy, Term.kernel_first_moment, Term.laplacian_first_moment,
                   Term.morris_weight, Term.cover_vector, Term.sector_area})
TERM_KERNELS = {Term.kernel_tensile_gradient: frozenset({KernelFunctions.Wendland4}),
                Term.kernel_occupancy: frozenset({KernelFunctions.Wendland2, KernelFunctions.Wendland4})}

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
def disc_mass_and_cover(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                        kernel: wp.int32):
    outward = query - centre
    mass, axial = disc_occupancy_cover(radius / support, wp.length(outward) / support,
                                       kernel, _occupancy_moments())
    return mass, wp.normalize(outward) * (wp.sign(radius) * support * support * axial)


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

# Weight families of the tube expansion.
_COS, _DIFFERENCE, _SINE = 0, 1, 2


@wp.kernel(enable_backward=False)
def _gradient_domain(supports: wp.array(dtype=scalar_t), radii: wp.array(dtype=scalar_t),
                     slot: int, flags: wp.array(dtype=wp.int32)):
    # The comparison disc_kernel_gradient makes, for every query and disc.
    query, element = wp.tid()
    if wp.abs(radii[element]) < scalar_t(RHO_MIN) * supports[query]:
        wp.atomic_max(flags, slot, 1)


def check_domain(terms, group, supports, slot, flags):
    """Set `flags[slot]` if a disc of `group` is outside a requested term's domain.

    `supports` holds every query row's support. The tube-map gradient and
    C - λI are defined for radii of at least RHO_MIN supports of the query.
    """
    if terms.intersection((Term.kernel_gradient, Term.affine_gradient_trace, Term.kernel_tensile_gradient)):
        wp.launch(_gradient_domain, (supports.shape[0], len(group)), inputs=[supports, group.radii, slot],
                  outputs=[flags], device=group.device)


@wp.func
def _tube_weight(n: int, family: int) -> scalar_t:
    """Coefficient of z^n in the weight of `family` (module docstring)."""
    if family == _DIFFERENCE:
        # -2z (1 - 2z)(1 - z)^(-1/2)
        if n == 0:
            return scalar_t(0)
        if n == 1:
            return scalar_t(-2)
        if n == 2:
            return scalar_t(3)
        if n == 3:
            return scalar_t(5.0) / scalar_t(4.0)
        if n == 4:
            return scalar_t(7.0) / scalar_t(8.0)
        return scalar_t(45.0) / scalar_t(64.0)
    if family == _SINE:
        # 4z (1 - z)^(1/2)
        if n == 0:
            return scalar_t(0)
        if n == 1:
            return scalar_t(4)
        if n == 2:
            return scalar_t(-2)
        if n == 3:
            return scalar_t(-1.0) / scalar_t(2.0)
        if n == 4:
            return scalar_t(-1.0) / scalar_t(4.0)
        return scalar_t(-5.0) / scalar_t(32.0)
    # (1 - 2z)(1 - z)^(-1/2)
    if n == 0:
        return scalar_t(1)
    if n == 1:
        return scalar_t(-3.0) / scalar_t(2.0)
    if n == 2:
        return scalar_t(-5.0) / scalar_t(8.0)
    if n == 3:
        return scalar_t(-7.0) / scalar_t(16.0)
    if n == 4:
        return scalar_t(-45.0) / scalar_t(128.0)
    return scalar_t(-77.0) / scalar_t(256.0)


@wp.func
def _arc_layer(a: scalar_t, inverse_b: scalar_t, radius: scalar_t, degree: int,
               coefficients: moments_t, family: int) -> scalar_t:
    """sum_n f_n b^-n sum_k c_k T(n,k) on the chord r < radius, f of `family`."""
    chord2 = radius * radius - a
    if chord2 <= scalar_t(0):
        return scalar_t(0)
    chord = wp.sqrt(chord2)
    # a V(0,0); the product vanishes with a.
    weighted = scalar_t(0)
    if a > scalar_t(0):
        weighted = scalar_t(2) * a * (wp.log(chord + radius) - scalar_t(0.5) * wp.log(a))
    total = scalar_t(0)
    odd_power = chord          # c^(2n+1)
    lower_power = scalar_t(1)  # c^(2n-1) for n >= 1
    scale = scalar_t(1)        # b^-n
    for n in range(wp.static(TUBE_ORDER + 1)):
        if n > 0:
            weighted = (scalar_t(2) * a * lower_power * radius
                        - scalar_t(2 * n - 1) * a * weighted) / scalar_t(2 * n)
        moment = scalar_t(2) * odd_power / scalar_t(2 * n + 1)
        inverse = weighted
        layer = coefficients[0] * moment
        for k in range(1, degree + 1):
            current = scalar_t(k) * (radius * moment - inverse) / scalar_t(2 * n + 1 + k)
            inverse = radius * inverse - a * moment
            moment = current
            layer = layer + coefficients[k] * moment
        total = total + _tube_weight(n, family) * scale * layer
        lower_power = odd_power
        odd_power = odd_power * chord2
        scale = scale * inverse_b
    return total


@wp.func
def disc_kernel_gradient(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                         kernel: wp.int32) -> vec2:
    """Tube-map integral of the kernel gradient over a disc of radius >= 2 h."""
    zero = vec2(scalar_t(0), scalar_t(0))
    orientation = wp.sign(radius)
    radius = wp.abs(radius)
    if radius < scalar_t(RHO_MIN) * support:
        return vec2(scalar_t(wp.nan), scalar_t(wp.nan))
    delta = query - centre
    distance = wp.length(delta)
    if distance == scalar_t(0):
        return zero
    gap = (distance - radius) / support
    a = gap * gap
    if a >= scalar_t(1):
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return vec2(scalar_t(wp.nan), scalar_t(wp.nan))
    inverse_b = support * support / (scalar_t(4) * distance * radius)
    total = scalar_t(0)
    for layer in range(layers.count):
        total = total + _arc_layer(a, inverse_b, layers.radii[layer], layers.degree,
                                   layers.coefficients[layer], _COS)
    magnitude = -eval_C_d(2, kernel) / support * wp.sqrt(radius / distance) * total
    return delta * (orientation * magnitude / distance)


# q P(q)^5 (1-q)^30 times the degree-ten tube polynomial.
_c4_chord_beta = beta_weights(51)
_chord_coefficients = wp.types.vector(length=22, dtype=scalar_t)
_inverse_choose = wp.constant(_chord_coefficients([1/math.comb(51, i) for i in range(22)]))


@wp.func
def disc_tensile_gradient(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                          kernel: wp.int32) -> vec2:
    """Normalized C4 fifth-power gradient using the ordinary gradient's tube map."""
    orientation = wp.sign(radius)
    radius = wp.abs(radius)
    if radius < scalar_t(RHO_MIN)*support or kernel != wp.static(KernelFunctions.Wendland4.value):
        return vec2(scalar_t(wp.nan))
    delta = query-centre
    distance = wp.length(delta)
    d = wp.abs(distance-radius)/support
    one = scalar_t(1)
    if d >= one:
        return vec2(scalar_t(0))
    gap = one-d
    # q=d+(1-d)v. Strip (1-v)^30 and contract the radial Jacobian q
    # and the five quadratic factors P in homogeneous coordinates (1-v,v).
    ratio = wp.sqrt(gap/(one+d))
    weights = chord_weights(scalar_t(2)*d/(one+d), gap/(one+d), _c4_chord_beta, 51)
    moments = _chord_coefficients()
    for i in range(22):
        moments[i] = weights[i]*_inverse_choose[i]
    for i in range(21):
        moments[i] = d*moments[i]+moments[i+1]
    c = scalar_t(35)/scalar_t(3)
    p0 = one+d*(scalar_t(6)+c*d)
    p1 = scalar_t(2)*(one+scalar_t(3)*(one+d)+c*d)
    p2 = scalar_t(7)+c
    for k in range(5):
        for i in range(19-2*k):
            moments[i] = p0*moments[i]+p1*moments[i+1]+p2*moments[i+2]
    # Each multiplication by z=(q²-d²) H²/(4 R distance) consumes
    # two degrees. Contract the remaining slots with ((1-v)+v)^degree.
    scale = (support/radius)*(support/distance)/scalar_t(4)
    z1 = scalar_t(2)*d*gap*scale
    z2 = (one+d)*gap*scale
    total = scalar_t(0)
    for n in range(6):
        degree = 10-2*n
        choose = one
        moment = scalar_t(0)
        for i in range(degree+1):
            moment += choose*moments[i]
            choose *= scalar_t(degree-i)/scalar_t(i+1)
        total += _tube_weight(n, _COS)*moment
        for i in range(degree-1):
            moments[i] = z1*moments[i+1]+z2*moments[i+2]
    radial = (-scalar_t(2)*eval_C_d(2,kernel)/(scalar_t(5)*support)
              * wp.sqrt(radius/distance)*ratio*wp.pow(gap,scalar_t(30))*total)
    return (delta/distance)*(orientation*radial)


@wp.func
def disc_affine_trace(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                      kernel: wp.int32) -> mat22:
    """Tube-map C - λI of a disc of radius >= 2 h for the query (module docstring)."""
    zero = mat22(scalar_t(0))
    orientation = wp.sign(radius)
    radius = wp.abs(radius)
    if radius < scalar_t(RHO_MIN) * support:
        return mat22(scalar_t(wp.nan))
    delta = query - centre
    distance = wp.length(delta)
    if distance == scalar_t(0):
        return zero
    gap = (distance - radius) / support
    a = gap * gap
    if a >= scalar_t(1):
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return mat22(scalar_t(wp.nan))
    inverse_b = support * support / (scalar_t(4) * distance * radius)
    cosine = scalar_t(0)
    difference = scalar_t(0)
    sine = scalar_t(0)
    for layer in range(layers.count):
        cosine = cosine + _arc_layer(a, inverse_b, layers.radii[layer], layers.degree,
                                     layers.coefficients[layer], _COS)
        difference = difference + _arc_layer(a, inverse_b, layers.radii[layer], layers.degree,
                                             layers.coefficients[layer], _DIFFERENCE)
        sine = sine + _arc_layer(a, inverse_b, layers.radii[layer], layers.degree,
                                 layers.coefficients[layer], _SINE)
    rho = radius / support
    # 2/sqrt(b), b = 4 A rho in support units.
    scale = scalar_t(1) / wp.sqrt(distance * radius / (support * support))
    weight = -orientation * eval_C_d(2, kernel) * rho * scale
    axis = delta / distance
    normal = vec2(-axis[1], axis[0])
    return (wp.outer(axis, axis) * (weight * (rho * difference - gap * cosine))
            + wp.outer(normal, normal) * (weight * rho * sine))
