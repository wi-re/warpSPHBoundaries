"""Exact piecewise-polynomial SPH kernel table.

Conventions follow warpSPHCore (kernels/kernelFunctions, scripts/kernels/kernel_specs.yaml)::

    W(r, h) = C_d / h^d * shape(q),   q = r / h,   h = support radius,

with ``shape`` compactly supported on [0, 1] and the same in 2D and 3D. Each kernel
is declared once, by its shape in one of two exact forms:

* a spline, ``shape = sum_t c_t (k_t - q)_+^p_t`` (truncated powers, knots k_t);
* a factored polynomial, ``shape = (1 - q)^n P(q)`` (Wendland, poly6).

Everything else is derived exactly in rationals:

* ``c2_pi`` and ``c3_pi`` are C_2 pi and C_3 pi, from the shape normalisation
  2 int_0^1 q shape dq = 1/c2_pi and 4 int_0^1 q^2 shape dq = 1/c3_pi.
  tests/oracles/test_kernels.py checks them against Core's published constants.
* ``pieces``: pi W (2D normalisation, h = 1) as one polynomial per knot interval,
  ascending in q.
* ``blocks``: the same function as truncated monomials,
  pi W(r) = sum_j sum_n c_{j,n} r^n 1[r <= R_j], with R_j descending. Each block
  is either a whole spline term group at its knot, or the factored polynomial at
  R = 1. Verified in Maple: ``maple/11_*.mpl``.

3D consumers scale the 2D coefficients by ``c3_pi / c2_pi``.
"""
from dataclasses import dataclass
from fractions import Fraction
from typing import Tuple

F = Fraction


# ---- exact polynomial arithmetic (coefficient lists, ascending powers) ----
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def pscale(a, c):
    return [c * x for x in a]


def pmul(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def ppow(a, k):
    out = [F(1)]
    for _ in range(k):
        out = pmul(out, a)
    return out


def pderiv(a):
    return [i * a[i] for i in range(1, len(a))]


def pint(a):
    return [F(0)] + [a[i] / (i + 1) for i in range(len(a))]


def peval(a, x):
    acc = 0
    for c in reversed(a):
        acc = acc * x + c
    return acc


def _moment(blocks, power):
    """int_0^1 q^power sum_R 1[q <= R] block_R(q) dq for blocks {R: coefficients}."""
    total = F(0)
    for R, c in blocks.items():
        P = pint([F(0)] * power + list(c))
        total += peval(P, R)
    return total


@dataclass(frozen=True)
class Block:
    R: Fraction                     # truncation radius (h = 1)
    coeffs: Tuple[Fraction, ...]    # c_n of r^n; pi W = sum over blocks with r <= R


@dataclass(frozen=True)
class Kernel:
    name: str
    c2_pi: Fraction
    c3_pi: Fraction
    pieces: Tuple[tuple, ...]       # ((lo, hi, coeffs), ...) of pi W, ascending
    blocks: Tuple[Block, ...]       # truncated monomials of pi W, R descending
    terms: Tuple[tuple, ...] = ()   # spline: ((coef, knot, power), ...)
    n: int = 0                      # factored: power of (1 - q)
    poly: Tuple[tuple, ...] = ()    # factored: ((power, coef), ...) of P(q)

    @property
    def spline(self):
        return bool(self.terms)

    def shape(self, q) -> Fraction:
        """Exact unnormalised shape at a rational q."""
        if q >= 1:
            return F(0)
        if self.terms:
            return sum((c * (k - q) ** p for c, k, p in self.terms if q < k), F(0))
        return (1 - q) ** self.n * sum((c * q ** p for p, c in self.poly), F(0))


def _build(name, shape_blocks, **source):
    """Normalise {knot: shape coefficients} and derive the pieces and blocks."""
    c2_pi = 1 / (2 * _moment(shape_blocks, 1))
    c3_pi = 1 / (4 * _moment(shape_blocks, 2))
    knots = sorted(shape_blocks)
    blocks = tuple(Block(R, tuple(F(x) * c2_pi for x in shape_blocks[R])) for R in reversed(knots))
    pieces, lo = [], F(0)
    for hi in knots:
        poly = [F(0)]
        for R in knots:
            if R >= hi:
                poly = padd(poly, shape_blocks[R])
        pieces.append((lo, hi, tuple(F(x) * c2_pi for x in poly)))
        lo = hi
    return Kernel(name, c2_pi, c3_pi, tuple(pieces), blocks, **source)


def spline(name, terms):
    """Kernel with shape sum_t c_t (k_t - q)_+^p_t."""
    terms = tuple((F(c), F(k), p) for c, k, p in terms)
    shape_blocks = {}
    for c, k, p in terms:
        shape_blocks[k] = padd(shape_blocks.get(k, [F(0)]), pscale(ppow([k, F(-1)], p), c))
    return _build(name, shape_blocks, terms=terms)


def factored(name, n, poly):
    """Kernel with shape (1 - q)^n P(q), P = sum c q^p over ((p, c), ...)."""
    poly = tuple((p, F(c)) for p, c in poly)
    P = [F(0)] * (max(p for p, _ in poly) + 1)
    for p, c in poly:
        P[p] += c
    return _build(name, {F(1): pmul(ppow([F(1), F(-1)], n), P)}, n=n, poly=poly)


def blocks_from_pieces(pieces):
    """Truncated-monomial blocks of a function given by ascending pieces ending at R = 1."""
    blocks = []
    for j in range(len(pieces) - 1, -1, -1):
        _, hi, c = pieces[j]
        coeffs = c if j == len(pieces) - 1 else padd(c, pscale(pieces[j + 1][2], -1))
        blocks.append(Block(hi, tuple(F(x) for x in coeffs)))
    return tuple(blocks)


KERNELS = {k.name: k for k in (
    spline("cubic", [(1, 1, 3), (-4, F(1, 2), 3)]),
    factored("w2", 4, [(0, 1), (1, 4)]),
    factored("w4", 6, [(0, 1), (1, 6), (2, F(35, 3))]),
    factored("w6", 8, [(0, 1), (1, 8), (2, 25), (3, 32)]),
    spline("quartic", [(1, 1, 4), (-5, F(3, 5), 4), (10, F(1, 5), 4)]),
    spline("quintic", [(1, 1, 5), (-6, F(2, 3), 5), (15, F(1, 3), 5)]),
    spline("b7", [(1, 1, 6), (-7, F(5, 7), 6), (21, F(3, 7), 6), (-35, F(1, 7), 6)]),
    spline("b8", [(1, 1, 7), (-8, F(3, 4), 7), (28, F(1, 2), 7), (-56, F(1, 4), 7)]),
    factored("poly6", 3, [(0, 1), (1, 3), (2, 3), (3, 1)]),   # (1 - q^2)^3
    # Cone profile (1 - q): K(r) = (r - H) 1[r <= H] = -H (1 - q) at h = H.
    spline("cone", [(1, 1, 1)]),
)}


# pi to 40 digits: Fraction division by it rounds C_d to the nearest double.
_PI = F("3.141592653589793238462643383279502884197")


def normalization(kern: Kernel, dimension: int = 2) -> float:
    """C_d = c_d_pi / pi, correctly rounded to a double."""
    if dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")
    return float((kern.c2_pi if dimension == 2 else kern.c3_pi) / _PI)


def kernel(name: str) -> Kernel:
    try:
        return KERNELS[name]
    except KeyError:
        raise KeyError(f"unknown kernel {name!r}; expected one of {sorted(KERNELS)}") from None


def disk_moment(kern: Kernel, alpha) -> Fraction:
    """Exact full-support moment int_{R^2} y^alpha W dA (h = 1)."""
    a, b = alpha
    if a % 2 or b % 2:
        return F(0)
    k = a + b

    def df(n):
        out = 1
        while n > 1:
            out *= n
            n -= 2
        return out
    ang = F(2 * df(a - 1) * df(b - 1), df(k))   # oint w^alpha / pi
    rad = F(0)
    for lo, hi, c in kern.pieces:
        P = pint([F(0)] * (k + 1) + list(c))
        rad += peval(P, hi) - peval(P, lo)
    return ang * rad
