from fractions import Fraction as F

import pytest

from warpSPHBoundaries.kernels import KERNELS, disk_moment, kernel, peval

from .conftest import KERNELS as NAMES

# C_2 pi and C_3 pi published by warpSPHCore (scripts/kernels/kernel_specs.yaml,
# kernels/kernelFunctions/poly6.py); the table derives its own from the shape.
CORE_C_PI = {
    "cubic": (F(80, 7), F(16)),
    "quartic": (F(46875, 2398), F(15625, 512)),
    "quintic": (F(15309, 478), F(2187, 40)),
    "w2": (F(7), F(21, 2)),
    "w4": (F(9), F(495, 32)),
    "w6": (F(78, 7), F(1365, 64)),
    "b7": (F(5764801, 113149), F(5764801, 61440)),
    "b8": (F(589824, 7435), F(16384, 105)),
    "poly6": (F(4), F(315, 64)),
}

SAMPLES = [F(0), F(1, 7), F(1, 4), F(1, 2), F(1, 2) + F(1, 1000), F(3, 4), F(99, 100), F(1)]


@pytest.mark.parametrize("name", sorted(CORE_C_PI))
def test_derived_normalisation_matches_core(name):
    assert (kernel(name).c2_pi, kernel(name).c3_pi) == CORE_C_PI[name]


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_blocks_and_pieces_reproduce_shape_exactly(name):
    k = kernel(name)
    for q in SAMPLES:
        ref = k.c2_pi * k.shape(q)
        blocks = sum(peval(list(b.coeffs), q) for b in k.blocks if q < b.R)    # sum_j q_j 1[r<R_j] = pi W
        pieces = next((peval(list(c), q) for lo, hi, c in k.pieces if lo <= q < hi), 0)
        assert blocks == ref and pieces == ref, (name, q)


@pytest.mark.parametrize("name", NAMES)
def test_normalisation_and_even_moments_exact(name):
    assert disk_moment(kernel(name), (0, 0)) == 1
    # odd moments vanish, a few even ones are positive rationals
    assert disk_moment(kernel(name), (1, 0)) == 0 and disk_moment(kernel(name), (1, 2)) == 0
    assert disk_moment(kernel(name), (2, 0)) == disk_moment(kernel(name), (0, 2)) > 0
    # sigma^2 style identity: m_(4,0) = 3 m_(2,2) (angular average cos^4 : cos^2 sin^2 = 3 : 1)
    assert disk_moment(kernel(name), (4, 0)) == 3 * disk_moment(kernel(name), (2, 2))


def test_cubic_block_weights():
    """indicator weights per radius of the cubic spline: 8/7 (R=1) and -1/7 (R=1/2)."""
    k = kernel("cubic")
    w = []
    for b in k.blocks:
        w.append(2 * sum(c * b.R ** (n + 2) / (n + 2) for n, c in enumerate(b.coeffs)))
    assert w == [F(8, 7), F(-1, 7)]
