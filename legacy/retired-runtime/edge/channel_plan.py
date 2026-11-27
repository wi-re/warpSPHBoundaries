"""Backend-independent exact-rational plans for the nine 2D edge channels."""
from fractions import Fraction
from functools import lru_cache
from . import np2d
from .np2d import _compile_profile_moment, _inner_profile, compile_moment, kernel_profile

ALPHAS = [(0, 0), (1, 0), (0, 1)]

class _PlanBuilder:
    def __init__(self, kernel):
        self.kernel = kernel
        self.radii, self.cn, self.cc = [], [], []
        self.E, self.V = [], []          # edge terms, value terms

    def R(self, R):
        f = float(R)
        if f not in self.radii:
            self.radii.append(f)
        return self.radii.index(f)

    def coef(self, P, scale=1.0):
        c0 = len(self.cn)
        for n, c in sorted(P.items()):
            self.cn.append(n)
            self.cc.append(float(c) * scale)
        return c0, len(self.cn)

    # edge term: ch, i, a, b, Ridx, var (0 trunc cond, 1 inner cond, 2 always), gate, coeff range
    def edge(self, ch, i, beta, R, var, gate, P, scale=1.0):
        self.E.append((ch, i, beta[0], beta[1], self.R(R), var, gate, *self.coef(P, scale)))

    # value term: ch, Ridx, var, gate, coeff range, mR (pi-free m_R of the UNSCALED profile) ; the scale enters mR and the coefficients
    def value(self, ch, R, var, gate, P, scale=1.0):
        mR = sum(c * Fraction(R) ** (n + 2) / (n + 2) for n, c in P.items())
        self.V.append((ch, self.R(R), var, gate, *self.coef(P, scale), float(mR) * scale))

    def moment_plan(self, ch, alpha, scale, gate, inner_gate_only=False):
        """terms of m_alpha (the kernel moment, per-radius trunc/inner selection) into channel ch, scaled."""
        edges, vals = compile_moment(self.kernel, alpha)
        always = alpha == (0, 0)
        for (i, beta, R), P in edges.items():
            self.edge(ch, i, beta, R, 0, gate, P, scale)
        for R, P in vals.items():
            self.value(ch, R, 2 if always else 0, gate, P, scale)
        if not always:
            edges, vals = compile_moment(self.kernel, alpha, True)
            for (i, beta, R), P in edges.items():
                self.edge(ch, i, beta, R, 1, gate, P, scale)
            for R, P in vals.items():
                self.value(ch, R, 1, gate, P, scale)

    def profile_moment_plan(self, ch, Q, Rin, beta, scale, gate):
        edges, vals = _compile_profile_moment(tuple(sorted(Q.items())), Rin, beta)
        for (i, bb, R), P in edges.items():
            self.edge(ch, i, bb, R, 1, gate, P, scale)
        for R, P in vals.items():
            self.value(ch, R, 1, gate, P, scale)


class _ChebBuilder(_PlanBuilder):
    """same term list as _PlanBuilder, but every coefficient range holds the CHEBYSHEV coefficients of the profile on [0, R]
    (exact Fractions via np2d.cheb_coeffs, float64 only at the end, times the term scale).  Edge-term profile is P; the value-term
    profile is Q = P/(n+2) (what the monomial kernel integrates as cc[k]/(cn[k]+2) r^cn[k]); mR is from the UNSCALED monomial P.  No cn."""

    def _cheb(self, P, R, scale):
        c0 = len(self.cc)
        self.cc.extend(float(x) * scale for x in np2d.cheb_coeffs(P, R))
        return c0, len(self.cc)

    def edge(self, ch, i, beta, R, var, gate, P, scale=1.0):
        self.E.append((ch, i, beta[0], beta[1], self.R(R), var, gate, *self._cheb(P, R, scale)))

    def value(self, ch, R, var, gate, P, scale=1.0):
        mR = sum(c * Fraction(R) ** (n + 2) / (n + 2) for n, c in P.items())
        Q = {n: c / (n + 2) for n, c in P.items()}
        self.V.append((ch, self.R(R), var, gate, *self._cheb(Q, R, scale), float(mR) * scale))


def _build_terms(pb, kernel):
    """fill the term lists of builder `pb` (moments, g_alpha channels, gates, inner forms); return the innermost-radius index."""
    # moments
    for ch, al in enumerate(ALPHAS):
        pb.moment_plan(ch, al, 1.0, 0)
    # g_alpha = int y^alpha grad_x W :  GATE 1 (element NOT inside the innermost piece): truncated form  -grad-part + alpha_j m_{alpha-e_j}
    #                                   GATE 2 (inside):  inner potential form with Q = pi W - pi W(0)
    Q, Rin = _inner_profile(kernel)
    for k, al in enumerate(ALPHAS):
        for j in (0, 1):
            ch = 3 + 2 * k + j
            for R, P in kernel_profile(kernel).items():
                pb.edge(ch, j, al, R, 2, 1, P, -1.0)
            if al[j]:
                beta = (al[0] - (j == 0), al[1] - (j == 1))
                pb.moment_plan(ch, beta, float(al[j]), 1)
            # inner form
            pb.edge(ch, j, al, Rin, 2, 2, Q, -1.0)
            if al[j]:
                beta = (al[0] - (j == 0), al[1] - (j == 1))
                pb.profile_moment_plan(ch, Q, Rin, beta, float(al[j]), 2)
    return pb.R(Rin)


@lru_cache(maxsize=None)
def build_plan(kernel):
    """flatten all nine channels of the P1 weights for `kernel` (exact rationals -> float64 constants)."""
    pb = _PlanBuilder(kernel)
    rin_idx = _build_terms(pb, kernel)
    return pb, rin_idx


@lru_cache(maxsize=None)
def build_cheb_plan(kernel):
    """same term list as build_plan, but each coefficient range holds the Chebyshev coefficients of the profile on [0, R] (exact compile -> float64)."""
    pb = _ChebBuilder(kernel)
    rin_idx = _build_terms(pb, kernel)
    return pb, rin_idx


def _channel_rows(pb, channels):
    """the edge (E) and value (V) term rows of the plan builder `pb`, restricted to the terms of `channels` (None: all nine); the channels are independent sums, so the kept ones are bit-identical to the full plan."""
    if channels is None:
        return pb.E, pb.V
    keep = set(int(c) for c in channels)
    return [r for r in pb.E if r[0] in keep], [r for r in pb.V if r[0] in keep]
