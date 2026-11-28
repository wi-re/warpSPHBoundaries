from fractions import Fraction as F

import mpmath as mp
import pytest

from . import core as eb

from warpSPHBoundaries.edge.kernels import disk_moment, kernel

from .mpq import mpq
from .conftest import KERNELS, rand_point, rand_triangle, tiling


@pytest.mark.parametrize("name", KERNELS)
def test_a_vs_b_far_field(name, rng):
    for _ in range(4):
        T = rand_triangle(rng)
        x = rand_point(rng)
        for al in [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (4, 0), (2, 2)]:
            ma = eb.moment(T, x, name, al, method="a")
            mb = eb.moment(T, x, name, al, method="b")
            assert abs(ma - mb) < mp.mpf(10) ** -33, (T, x, al)


@pytest.mark.parametrize("name", KERNELS)
def test_full_support_mesh_gives_disk_moments(name):
    """covering mesh: sum over elements = exact rational disk moment (no quadrature)."""
    tris = tiling(F(2), 2)                                   # covers the support disk for |x| < 1
    for x in [(F(1, 7), F(-1, 5)), (F(0), F(0)), (F(3, 4), F(0))]:        # mesh vertex / generic / on a mesh edge
        for al in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (4, 0), (2, 2), (0, 4)]:
            tot = sum(eb.moment(T, x, name, al) for T in tris)
            # moments are about the evaluation point: the disk is centred at x, mesh must cover it
            ref = mpq(disk_moment(kernel(name), al))
            assert abs(tot - ref) < mp.mpf(10) ** -33, (x, al, tot, ref)


def test_h_scaling_of_moments():
    T = [(F(-3, 10), F(-1, 5)), (F(3, 5), F(-1, 10)), (F(1, 10), F(7, 10))]
    x = (F(1, 20), F(1, 10))
    h = F(3, 2)
    Th = [(a * h, b * h) for a, b in T]
    xh = (x[0] * h, x[1] * h)
    for al in [(1, 0), (1, 1), (2, 1), (0, 3)]:
        k = sum(al)
        m1 = eb.moment(T, x, "w2", al)
        mh = eb.moment(Th, xh, "w2", al, h=h)
        assert abs(mh - mpq(h) ** k * m1) < mp.mpf(10) ** -35
        g1 = eb.moment_gradient(T, x, "w2", al)
        gh = eb.moment_gradient(Th, xh, "w2", al, h=h)
        assert abs(gh[0] - mpq(h) ** (k - 1) * g1[0]) < mp.mpf(10) ** -35
