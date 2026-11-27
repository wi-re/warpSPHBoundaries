"""Independent historical curvature approximations for validation/visualization only.

Never imported by canonical geometry, evaluation or solver execution.
"""
from fractions import Fraction
import numpy as np
import sympy as sp
import torch
from ..edge.kernels import kernel as get_kernel
from .. import paths
TABLE_DIR = paths.tables_dir()
NGRID = 512
QMIN = 1e-6

def build_tier3_table(kname: str, n: int = NGRID, verbose=False):
    """F_k(q), F_k'(q) (k = 0,1,2) at q = j/n (q_0 = QMIN), exact half-plane moments in mpmath, 4th-order differences for F'."""
    import mpmath as mp
    from ..edge import tier3
    qs = [QMIN] + [j / n for j in range(1, n + 1)]
    F = np.zeros((3, len(qs)))
    dF = np.zeros((3, len(qs)))
    hh = Fraction(1, 10 ** 7)
    for j, q in enumerate(qs):
        d = Fraction(q).limit_denominator(10 ** 12) if j else Fraction(1, 10 ** 6)
        for k in range(3):
            f = lambda dd: tier3.F_k(kname, dd, k, dps=30)
            F[k, j] = float(f(d))
            dF[k, j] = float((8 * (f(d + hh) - f(d - hh)) - (f(d + 2 * hh) - f(d - 2 * hh))) / (12 * mp.mpf(hh.numerator) / hh.denominator)) if d + 2 * hh < 1 else (0.0 if d >= 1 else float((f(d) - f(d - hh)) / (mp.mpf(hh.numerator) / hh.denominator)))
        if verbose and j % 64 == 0:
            print("tier3 table", kname, j, "/", len(qs))
    return np.array(qs), F, dF


def load_tier3_table(kname: str):
    f = paths.packaged_tables_dir() / f"tier3_{kname}.npz"                    # shipped with the package
    if not f.exists():
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        f = TABLE_DIR / f"tier3_{kname}.npz"                                    # else the writable cache (the packaged directory in a checkout)
        if not f.exists():
            q, F, dF = build_tier3_table(kname)
            np.savez(f, q=q, F=F, dF=dF)
    z = np.load(f)
    return z["q"], z["F"], z["dF"]


class Tier3:
    def __init__(self, kname: str, device):
        q, F, dF = load_tier3_table(kname)
        self.q = torch.as_tensor(q, dtype=torch.float64, device=device)
        self.F = torch.as_tensor(F, dtype=torch.float64, device=device)
        self.dF = torch.as_tensor(dF, dtype=torch.float64, device=device)
        self.q_min = float(q[0])
        from ..edge.curvature import whole_plane_variance
        self.variance = float(whole_plane_variance(kname))
        # Lambda(q) = int_q^1 F0(s) ds (exact integral of the Hermite spline), for the first moment of a half plane
        hh = self.q[1:] - self.q[:-1]
        seg = 0.5 * hh * (self.F[0][:-1] + self.F[0][1:]) + hh * hh * (self.dF[0][:-1] - self.dF[0][1:]) / 12.0
        self.Lam = torch.cat([torch.flip(torch.cumsum(torch.flip(seg, [0]), 0), [0]), torch.zeros(1, dtype=torch.float64, device=device)])
        # Exact segment integrals of the existing cubic Hermite coefficient
        # splines, optionally weighted by q. No new fitted kernel tables.
        h = hh[None]
        left, right = self.F[:, :-1], self.F[:, 1:]
        slope0, slope1 = self.dF[:, :-1]*h, self.dF[:, 1:]*h
        self._coeff = (left, slope0, 3*(right-left)-2*slope0-slope1,
                       2*(left-right)+slope0+slope1)
        self._cumulative = []
        for power in (0, 1):
            segment = sum(c*(h/(j+1) if power == 0 else h*(self.q[:-1][None]/(j+1)+h/(j+2)))
                          for j, c in enumerate(self._coeff))
            tail = torch.flip(torch.cumsum(torch.flip(segment, [1]), 1), [1])
            self._cumulative.append(torch.cat([tail, torch.zeros((3, 1), dtype=torch.float64, device=device)], 1))

    def _integral(self, k, distance, power=0):
        """Integral_a^1 q^power F_k(q) dq of the Hermite spline, power=0/1."""
        a = distance.abs()
        q = a.clamp(self.q_min, 1.)
        index = torch.bucketize(q, self.q[1:-1].contiguous())
        left, right = self.q[index], self.q[index+1]
        h = right-left
        t = (q-left)/h
        result = self._cumulative[power][k, index+1]
        for j, coefficients in enumerate(self._coeff):
            weight = ((1-t**(j+1))/(j+1) if power == 0 else
                      left*(1-t**(j+1))/(j+1)+h*(1-t**(j+2))/(j+2))
            result = result+h*coefficients[k, index]*weight
        gap = (self.q[0]-a).clamp(min=0)
        if power == 0:
            result = result+self.F[k, 0]*gap-self.dF[k, 0]*gap**2/2
        else:
            result = result+self.F[k, 0]*(self.q[0]*gap-gap**2/2)+self.dF[k, 0]*(-self.q[0]*gap**2/2+gap**3/3)
        return torch.where(a < 1, result, torch.zeros_like(result))

    def curvature_moments(self, distance, normal, curvature, variation=None):
        """All 12 unit-support moments through geometric order two.

        curvature=h*kappa, variation=h²*d(kappa)/ds; tangent=(-n_y,n_x).
        Outputs are m00,m10,m01,m20,m11,m02,Gx,Gy,g1xx,g1xy,g1yx,g1yy.
        The signed-distance SDF/normal must be valid; Scene guards sampled jets
        before this method. This asymptotic family is not an error certificate.
        """
        d, k = distance, curvature
        b = torch.zeros_like(d) if variation is None else variation
        a = d.abs()
        f0, df0 = self._hermite(0, a)
        f1, _ = self._hermite(1, a)
        B0, B2 = -df0, -2*f1
        B4 = -6*self._integral(1, a, 1)
        plane = torch.where(d >= 0, f0, 1-f0)
        tangential_second = -2*self._integral(1, a)
        normal_second = a*a*f0+2*self._integral(0, a, 1)
        tangential_second = torch.where(d >= 0, tangential_second, self.variance-tangential_second)
        normal_second = torch.where(d >= 0, normal_second, self.variance-normal_second)
        mass = plane-k*B2/2+3*d*k*k*B2/8
        first_t = -b*B4/6
        first_n = -B2+k*d*B2/2+k*k*(B4-3*d*d*B2)/8
        second_tt = tangential_second-k*B4/2+5*d*k*k*B4/8
        second_tn = b*d*B4/6
        second_nn = normal_second-k*d*d*B2/2+k*k*(-2*d*B4+3*d**3*B2)/8
        gradient_t = -b*B2/2
        gradient_n = -B0+k*d*B0/2+3*k*k*(B2-d*d*B0)/8
        cov_tt = plane-3*k*B2/2+15*d*k*k*B2/8
        cov_tn = b*d*B2/2
        cov_nn = plane+d*B0-k*d*d*B0/2+k*k*(-6*d*B2+3*d**3*B0)/8
        n = normal
        t = torch.stack([-n[:, 1], n[:, 0]], 1)
        tt, nn = t[:, :, None]*t[:, None, :], n[:, :, None]*n[:, None, :]
        tn = t[:, :, None]*n[:, None, :]+n[:, :, None]*t[:, None, :]
        first = first_t[:, None]*t+first_n[:, None]*n
        second = second_tt[:, None, None]*tt+second_tn[:, None, None]*tn+second_nn[:, None, None]*nn
        gradient = gradient_t[:, None]*t+gradient_n[:, None]*n
        cov = cov_tt[:, None, None]*tt+cov_tn[:, None, None]*tn+cov_nn[:, None, None]*nn
        scalar_second = torch.stack([second[:, 0, 0], second[:, 0, 1], second[:, 1, 1]], 1)
        values = torch.cat([mass[:, None], first, scalar_second, gradient, cov.flatten(1)], 1)
        # Normal-free exact values for empty/full support, including centres.
        whole = torch.zeros_like(values)
        whole[:, 0] = 1
        whole[:, 3] = whole[:, 5] = self.variance
        whole[:, 8] = whole[:, 11] = 1
        values = torch.where((d <= -1)[:, None], whole, values)
        return torch.where((d >= 1)[:, None], torch.zeros_like(values), values)

    def planar_moments(self, d):
        """first moments of the half plane solid at SIGNED distance d / h (positive on the fluid side, units of h), valid for d >= 0 and (by the complement) d < 0:
        returns (lam, dlam/dq, m1n, g1nn) with
            m1 = int_solid y W dA  = -m1n n           (n: unit normal into the fluid, y = x' - x; no tangential part)
            g1 = int_solid y (x) grad_x W dA = g1nn n (x) n + g1tt t (x) t,   g1tt = lam,   g1nn = lam - q lam'
        all in units of h (m1n: h, g1: dimensionless)."""
        a = d.abs()
        lam0, dl0 = self._hermite(0, a)
        # Lambda by Hermite interpolation (derivative -F0)
        qq = a.clamp(self.q_min, 1.0)
        idx = torch.bucketize(qq, self.q[1:-1].contiguous())
        q0, q1 = self.q[idx], self.q[idx + 1]
        hq = q1 - q0
        t_ = (qq - q0) / hq
        f0, f1 = self.Lam[idx], self.Lam[idx + 1]
        m0, m1_ = -self.F[0][idx] * hq, -self.F[0][idx + 1] * hq
        t2, t3 = t_ * t_, t_ * t_ * t_
        Lam = (2 * t3 - 3 * t2 + 1) * f0 + (t3 - 2 * t2 + t_) * m0 + (-2 * t3 + 3 * t2) * f1 + (t3 - t2) * m1_
        # _hermite extends F0 linearly below q[0]. Integrate the SAME
        # continuation to zero rather than dropping [a,q[0]] from Lambda.
        # Omitting this strip biases the first moment by ~q[0]/2 at the wall.
        gap = (self.q[0] - a).clamp(min=0)
        Lam = Lam + self.F[0][0] * gap - 0.5 * self.dF[0][0] * gap * gap
        Lam = torch.where(a < 1.0, Lam, torch.zeros_like(Lam))
        m1n_c = a * lam0 + Lam                       # complement / solid-side half plane moment (positive d)
        g1nn_c = lam0 - a * dl0
        g1tt_c = lam0
        pos = d >= 0
        lam = torch.where(pos, lam0, 1.0 - lam0)
        dlam = torch.where(pos, dl0, dl0)           # d lambda / d d is the same for both sides (see `lam`)
        m1n = m1n_c                                 # d < 0: the solid contains the particle, m1 = -(m1 of the fluid complement) = -m1n_c n as well (the full-plane first moment is 0)
        g1nn = torch.where(pos, g1nn_c, 1.0 - g1nn_c)
        g1tt = torch.where(pos, g1tt_c, 1.0 - g1tt_c)
        return lam, dlam, m1n, g1nn, g1tt

    def _hermite(self, k, q):
        """F_k(q), F_k'(q) by cubic Hermite interpolation (q clamped to the table, F = 0 for q >= 1)."""
        qq = q.clamp(self.q_min, 1.0)
        idx = torch.bucketize(qq, self.q[1:-1].contiguous())          # interval index 0..n-1
        q0, q1 = self.q[idx], self.q[idx + 1]
        h = q1 - q0
        t = (qq - q0) / h
        f0, f1 = self.F[k][idx], self.F[k][idx + 1]
        m0, m1 = self.dF[k][idx] * h, self.dF[k][idx + 1] * h
        t2, t3 = t * t, t * t * t
        val = (2 * t3 - 3 * t2 + 1) * f0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * f1 + (t3 - t2) * m1
        der = ((6 * t2 - 6 * t) * f0 + (3 * t2 - 4 * t + 1) * m0 + (-6 * t2 + 6 * t) * f1 + (3 * t2 - 2 * t) * m1) / h
        # below the first node (q_0 = QMIN): linear extrapolation with the node derivative (exact at the wall to ~1e-12)
        below = q < qq
        val = torch.where(below, self.F[k][0] + self.dF[k][0] * (q - self.q[0]), val)
        der = torch.where(below, self.dF[k][0].expand_as(der), der)
        out = q < 1.0
        return torch.where(out, val, torch.zeros_like(val)), torch.where(out, der, torch.zeros_like(der))

    def lam(self, d, kappa):
        """lambda and d lambda/d d for SIGNED distance d (positive outside the solid, units of h) and curvature kappa (units 1/h; > 0 convex solid):
        d >= 0:  F0 + k F1 + k^2 F2 ;   d < 0 (inside the solid):  1 - [F0(|d|) - k F1(|d|) + k^2 F2(|d|)]  (complement body, curvature -k)."""
        a = d.abs()
        s = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))            # sign of kappa seen from the particle's side
        kk = kappa * s
        v0, d0 = self._hermite(0, a)
        v1, d1 = self._hermite(1, a)
        v2, d2 = self._hermite(2, a)
        v = v0 + kk * v1 + kk * kk * v2
        dv = d0 + kk * d1 + kk * kk * d2                                            # derivative wrt |d|
        lam = torch.where(d >= 0, v, 1.0 - v)
        # outside: d lambda/d d = dv ; inside: lambda = 1 - v(|d|), d|d|/dd = -1  ->  d lambda/d d = + dv
        return lam, dv


def _laurent(expr):
    """sympy expression in r -> [(power, coefficient)] (powers may be negative)."""
    r = sp.Symbol("r", real=True)
    out = []
    for term in sp.expand(expr).as_ordered_terms():
        c, rest = term.as_independent(r)
        p = 0 if rest == 1 else int(sp.degree(rest, r)) if rest.is_polynomial(r) else int(sp.Poly(rest * r ** 6, r).degree() - 6)
        out.append((p, float(c)))
    return out


class Tier4:
    """disk mean-value series, K = 2, exact polynomial coefficients of Delta^k (pi W) per kernel piece."""

    def __init__(self, kname: str, device, K: int = 2):
        from ..edge import tier4 as t4
        self.K = K
        self.knots = [float(p[1]) for p in get_kernel(kname).pieces]                # upper knots, last = 1
        self.device = device
        self.terms = []                                                              # [piece][k] -> (powers, coefs)
        for w in range(len(get_kernel(kname).pieces)):
            row = []
            for k in range(K + 1):
                lau = _laurent(t4._lap_k(kname, w, k))
                row.append((torch.as_tensor([p for p, _ in lau], dtype=torch.float64, device=device),
                            torch.as_tensor([c for _, c in lau], dtype=torch.float64, device=device)))
            self.terms.append(row)
        self.kn = torch.as_tensor([0.0] + self.knots, dtype=torch.float64, device=device)

    def lam(self, D, a):
        """(lambda, d lambda / d D, valid) for disks of radius a at centre distance D (units of h); valid: x outside and [D-a, D+a] within one kernel piece."""
        lo, hi = D - a, D + a
        piece_lo = torch.bucketize(lo, self.kn[1:-1].contiguous(), right=True)
        piece_hi = torch.bucketize(hi, self.kn[1:-1].contiguous(), right=False)
        valid = (lo > 0) & (hi < 1.0) & (piece_lo == piece_hi)
        val = torch.zeros_like(D)
        der = torch.zeros_like(D)
        Dc = D.clamp(min=1e-12)
        for w, row in enumerate(self.terms):
            sel = valid & (piece_lo == w)
            if not bool(sel.any()):
                continue
            tot = torch.zeros_like(D)
            dtot = torch.zeros_like(D)
            for k, (pw, cf) in enumerate(row):
                f = sum(c * Dc ** p for p, c in zip(pw.tolist(), cf.tolist()))
                df = sum(c * p * Dc ** (p - 1) for p, c in zip(pw.tolist(), cf.tolist()))
                fac = a ** (2 * k + 2) / (4 ** k * _fact(k) * _fact(k + 1))
                tot = tot + fac * f
                dtot = dtot + fac * df
            val = torch.where(sel, tot, val)
            der = torch.where(sel, dtot, der)
        return val, der, valid


def _fact(n):
    return float(np.prod(np.arange(1, n + 1))) if n > 0 else 1.0



from functools import lru_cache

@lru_cache(None)
def _reference_table(name, device):
    return Tier3(name, device)

def sampled_model_values(rep, lpos, lsup, name, dev):
    """Guarded canonical SDF family: m1/m2 in support units, g0 physical."""
    finite_pos = torch.isfinite(lpos).all(1)
    safe_pos = torch.where(finite_pos[:, None], lpos, rep.origin+2*rep.spacing)
    d, n, kappa, gn, denominator, covered = rep._signed(safe_pos)
    variation, variation_covered = rep.curvatureVariation(safe_pos)
    t3 = _reference_table(name, str(dev))
    q = d / lsup
    finite = (finite_pos & torch.isfinite(d) & torch.isfinite(n).all(1) & torch.isfinite(kappa) &
              torch.isfinite(gn) & torch.isfinite(variation) & torch.isfinite(lsup) & (lsup > 0))
    valid = (finite & covered & variation_covered & (denominator >= rep.minCurvatureDenominator) &
             ((kappa*lsup).abs() <= rep.maxKappaH) & ((gn-1).abs() <= rep.gradTol) &
             ((variation*lsup*lsup).abs() <= rep.maxCurvatureVariationH2) &
             rep.supportValidity(lpos, lsup))
    safe_q = torch.where(valid, q, torch.zeros_like(q))
    safe_kappa = torch.where(valid, kappa*lsup, torch.zeros_like(q))
    safe_variation = torch.where(valid, variation*lsup*lsup, torch.zeros_like(q))
    safe_normal = torch.where(valid[:, None], n, torch.zeros_like(n))
    values = t3.curvature_moments(safe_q, safe_normal, safe_kappa, safe_variation)
    eps = 64*torch.finfo(values.dtype).eps
    valid &= torch.isfinite(values).all(1) & (values[:, 0] >= -eps) & (values[:, 0] <= 1+eps)
    # The prior normal-free empty/full support bypass remains independent of
    # differential reconstruction (including at centres/medial axes).
    known_distance = finite_pos & covered & torch.isfinite(d) & torch.isfinite(lsup) & (lsup > 0)
    margin = np.sqrt(2.)*rep.spacing
    empty = known_distance & (d >= lsup+margin)
    full = known_distance & (d <= -lsup-margin)
    low = (~valid) & (~empty) & (~full)
    values = torch.where((valid & ~empty & ~full)[:, None], values, torch.zeros_like(values))
    whole = torch.zeros_like(values)
    whole[:, 0] = 1
    whole[:, 3] = whole[:, 5] = t3.variance
    whole[:, 8] = whole[:, 11] = 1
    values = torch.where(full[:, None], whole, values)
    safe_support = torch.where(torch.isfinite(lsup) & (lsup > 0), lsup, torch.ones_like(lsup))
    values = values.clone()
    values[:, 6:8] /= safe_support[:, None]
    return values, low
