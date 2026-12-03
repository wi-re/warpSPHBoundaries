"""Core's 2D simulation kernels as sums of truncated powers.

Wendland2/4/6 and the cubic, quartic, quintic and B7 splines are, in
q = r/h, sums of layers sum_k c_k (R - q)^k_+ at up to four knot radii R.
Wendland profiles are expanded in u = 1 - q. B7's centre polynomial below
its first knot equals its four truncated powers there. Every layer
vanishes at its radius, as does the profile at q = 1. The normalization
C_d / h^2 stays with Core's eval_C_d. Ratios are cast divisions: Warp
evaluates arithmetic on Python float literals at single precision.
"""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

# Core's kernels with a layer table below; every analytic term supports
# exactly these.
LAYERED_KERNELS = frozenset({
    KernelFunctions.Wendland2, KernelFunctions.Wendland4, KernelFunctions.Wendland6,
    KernelFunctions.CubicSpline, KernelFunctions.QuarticSpline,
    KernelFunctions.QuinticSpline, KernelFunctions.B7,
})

# Powers 0..11 of u = R - q; Wendland6's degree 11 is the highest.
moments_t = wp.types.vector(length=12, dtype=scalar_t)
radii_t = wp.types.vector(length=4, dtype=scalar_t)
coefficients_t = wp.types.matrix(shape=(4, 12), dtype=scalar_t)


@wp.struct
class KernelLayers:
    """count layers (-1 for a kernel without layers) up to power `degree`."""
    count: int
    degree: int
    radii: radii_t
    coefficients: coefficients_t


@wp.func
def kernel_layers(kernel: wp.int32) -> KernelLayers:
    layers = KernelLayers()
    radii = radii_t()
    c = coefficients_t()
    layers.count = -1
    one = scalar_t(1)
    if kernel == wp.static(KernelFunctions.Wendland2.value):
        # (1-q)^4 (1 + 4q) = 5 u^4 - 4 u^5.
        layers.count = 1
        layers.degree = 5
        radii[0] = one
        c[0, 4] = scalar_t(5)
        c[0, 5] = scalar_t(-4)
    elif kernel == wp.static(KernelFunctions.Wendland4.value):
        # (1-q)^6 (1 + 6q + 35/3 q^2) = u^6 (56/3 - 88/3 u + 35/3 u^2).
        layers.count = 1
        layers.degree = 8
        radii[0] = one
        c[0, 6] = scalar_t(56.0) / scalar_t(3.0)
        c[0, 7] = scalar_t(-88.0) / scalar_t(3.0)
        c[0, 8] = scalar_t(35.0) / scalar_t(3.0)
    elif kernel == wp.static(KernelFunctions.Wendland6.value):
        # (1-q)^8 (1 + 8q + 25q^2 + 32q^3) = u^8 (66 - 154u + 121u^2 - 32u^3).
        layers.count = 1
        layers.degree = 11
        radii[0] = one
        c[0, 8] = scalar_t(66)
        c[0, 9] = scalar_t(-154)
        c[0, 10] = scalar_t(121)
        c[0, 11] = scalar_t(-32)
    elif kernel == wp.static(KernelFunctions.CubicSpline.value):
        # (1-q)^3 - 4 (1/2-q)^3.
        layers.count = 2
        layers.degree = 3
        radii[0] = one
        radii[1] = scalar_t(1.0) / scalar_t(2.0)
        c[0, 3] = one
        c[1, 3] = scalar_t(-4)
    elif kernel == wp.static(KernelFunctions.QuarticSpline.value):
        # (1-q)^4 - 5 (3/5-q)^4 + 10 (1/5-q)^4.
        layers.count = 3
        layers.degree = 4
        radii[0] = one
        radii[1] = scalar_t(3.0) / scalar_t(5.0)
        radii[2] = scalar_t(1.0) / scalar_t(5.0)
        c[0, 4] = one
        c[1, 4] = scalar_t(-5)
        c[2, 4] = scalar_t(10)
    elif kernel == wp.static(KernelFunctions.QuinticSpline.value):
        # (1-q)^5 - 6 (2/3-q)^5 + 15 (1/3-q)^5.
        layers.count = 3
        layers.degree = 5
        radii[0] = one
        radii[1] = scalar_t(2.0) / scalar_t(3.0)
        radii[2] = scalar_t(1.0) / scalar_t(3.0)
        c[0, 5] = one
        c[1, 5] = scalar_t(-6)
        c[2, 5] = scalar_t(15)
    elif kernel == wp.static(KernelFunctions.B7.value):
        # (1-q)^6 - 7 (5/7-q)^6 + 21 (3/7-q)^6 - 35 (1/7-q)^6.
        layers.count = 4
        layers.degree = 6
        radii[0] = one
        radii[1] = scalar_t(5.0) / scalar_t(7.0)
        radii[2] = scalar_t(3.0) / scalar_t(7.0)
        radii[3] = scalar_t(1.0) / scalar_t(7.0)
        c[0, 6] = one
        c[1, 6] = scalar_t(-7)
        c[2, 6] = scalar_t(21)
        c[3, 6] = scalar_t(-35)
    layers.radii = radii
    layers.coefficients = c
    return layers
