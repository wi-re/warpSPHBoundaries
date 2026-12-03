"""Analytic terms of disc elements in the tube-map expansion.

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
"""

import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from ..math.kernel_layers import kernel_layers, moments_t
from ..types.geometry import vec2
from ..types.terms import Term

TUBE_ORDER = 5
RHO_MIN = 2.0

# Requests this discretization evaluates, each within its support domain.
TERMS = frozenset({Term.kernel_gradient})


@wp.kernel(enable_backward=False)
def _gradient_domain(supports: wp.array(dtype=scalar_t), radii: wp.array(dtype=scalar_t),
                     slot: int, flags: wp.array(dtype=wp.int32)):
    # The comparison disc_kernel_gradient makes, for every query and disc.
    query, element = wp.tid()
    if radii[element] < scalar_t(RHO_MIN) * supports[query]:
        wp.atomic_max(flags, slot, 1)


def check_domain(terms, group, supports, slot, flags):
    """Set `flags[slot]` if a disc of `group` is outside a requested term's domain.

    `supports` holds every query row's support. The tube-map gradient is
    defined for radii of at least RHO_MIN supports of the query.
    """
    if Term.kernel_gradient in terms:
        wp.launch(_gradient_domain, (supports.shape[0], len(group)), inputs=[supports, group.radii, slot],
                  outputs=[flags], device=group.device)


@wp.func
def _tube_weight(n: int) -> scalar_t:
    """Coefficient of z^n in (1 - 2z)(1 - z)^(-1/2)."""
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
               coefficients: moments_t) -> scalar_t:
    """sum_n f_n b^-n sum_k c_k T(n,k) on the chord r < radius."""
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
        total = total + _tube_weight(n) * scale * layer
        lower_power = odd_power
        odd_power = odd_power * chord2
        scale = scale * inverse_b
    return total


@wp.func
def disc_kernel_gradient(query: vec2, support: scalar_t, centre: vec2, radius: scalar_t,
                         kernel: wp.int32) -> vec2:
    """Tube-map integral of the kernel gradient over a disc of radius >= 2 h."""
    zero = vec2(scalar_t(0), scalar_t(0))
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
                                   layers.coefficients[layer])
    magnitude = -eval_C_d(2, kernel) / support * wp.sqrt(radius / distance) * total
    return delta * (magnitude / distance)
