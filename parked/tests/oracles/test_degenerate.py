"""Exact winding, support and continuity checks on degenerate inputs."""
from fractions import Fraction as F

import mpmath as mp
import pytest

from . import core as eb
from .mpq import mpq

from .conftest import KERNELS

T0 = [(F(-3, 10), F(-1, 5)), (F(3, 5), F(-1, 10)), (F(1, 10), F(7, 10))]


def _on_edge(T, i, t):
    p, q = T[i], T[(i + 1) % 3]
    return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))


@pytest.mark.parametrize("name", KERNELS)
def test_x_on_edge_equals_limit_from_both_sides(name):
    """continuity: V(on edge) = lim V(x +- eps n) -- sweeps z -> 0 down to 1e-40."""
    p = _on_edge(T0, 0, F(2, 5))
    dx, dy = T0[1][0] - T0[0][0], T0[1][1] - T0[0][1]
    v0 = eb.value(T0, p, name)
    m0 = eb.moment(T0, p, name, (1, 1))
    for e in range(2, 41, 6):
        eps = F(1, 10**e)
        for sign in (1, -1):
            xs = (p[0] - sign * eps * dy, p[1] + sign * eps * dx)
            assert abs(eb.value(T0, xs, name) - v0) < 4 * mpq(eps) + mp.mpf(10) ** -35
            assert abs(eb.moment(T0, xs, name, (1, 1)) - m0) < 4 * mpq(eps) + mp.mpf(10) ** -35


@pytest.mark.parametrize("name", ["cubic", "w4"])
def test_nonconvex_polygon_winding_indicator(name):
    """L-shaped polygon, x inside the notch region / inside / outside: equals sum over a triangulation."""
    L = [(F(0), F(0)), (F(1), F(0)), (F(1), F(1, 2)), (F(1, 2), F(1, 2)), (F(1, 2), F(1)), (F(0), F(1))]
    tri = [[L[0], L[1], L[2]], [L[0], L[2], L[3]], [L[0], L[3], L[4]], [L[0], L[4], L[5]]]
    for x in [(F(1, 4), F(1, 4)), (F(3, 4), F(3, 4)), (F(3, 4), F(1, 4)), (F(1, 2), F(1, 2)), (F(1, 4), F(3, 4)), (F(-1, 5), F(1, 2))]:
        v = eb.value(L, x, name)
        vt = sum(eb.value(T, x, name) for T in tri)
        assert abs(v - vt) < mp.mpf(10) ** -33, x
        for al in [(1, 0), (1, 1), (0, 3)]:
            assert abs(eb.moment(L, x, name, al) - sum(eb.moment(T, x, name, al) for T in tri)) < mp.mpf(10) ** -33


def test_clockwise_input_is_reversed():
    cw = T0[::-1]
    for x in [(F(1, 20), F(1, 10)), (F(-1, 2), F(1, 2))]:
        assert abs(eb.value(cw, x, "w4") - eb.value(T0, x, "w4")) < mp.mpf(10) ** -38
        assert abs(eb.moment(cw, x, "w4", (1, 1)) - eb.moment(T0, x, "w4", (1, 1))) < mp.mpf(10) ** -38


def test_degenerate_triangle_rejected():
    with pytest.raises(ValueError):
        eb.value([(F(0), F(0)), (F(1), F(1)), (F(2), F(2))], (F(0), F(0)), "w2")


def test_support_does_not_reach_polygon():
    T = [(F(5), F(5)), (F(6), F(5)), (F(5), F(6))]
    assert eb.value(T, (F(0), F(0)), "w6") == 0
    assert eb.gradient(T, (F(0), F(0)), "w6") == (0, 0)
    assert eb.moment(T, (F(0), F(0)), "w6", (2, 1)) == 0
