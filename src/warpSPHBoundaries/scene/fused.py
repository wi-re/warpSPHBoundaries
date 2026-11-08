"""Fused wall evaluation (docs/plan-wall-evaluation.md step 3): all kernels and outputs the solver needs at ONE position set in two launches per (body, representation).

    fw = FusedWall(scene, adjacency, groups)                                  # stage 1: one launch family for the channels of every kernel group (warpfused)
    out = fw.evaluate(outputs, a1=None)                                       # stage 2: one contraction kernel per (body, rep): {name: tensor [B, N, dim]}, world frame, float64

`groups` are `warpfused.FusedGroup`s (kernel, channels); an output is `WallOutput(name, group, kind)` with `kind`
    "lam"   sum of lam (+ the indicator)                                                     [B, N]
    "g0"    sum of grad_x W integrals, world frame                                             [B, N, 2]
    "cov"   sum of g1 = int y (x) grad_x W (+ indicator * I), world frame                       [B, N, 2, 2]
    "a1g1"  sum_d a1_d g1_dj for a per-query world vector a1 (the hydrostatic field term A)    [B, N, 2]
    "lap"   sum of (2 lam - tr g1) (the wall Laplacian of the registered `lw2`; the indicator cancels)   [B, N]
    "m1"    sum of m1 = int y W, world frame (no indicator: the full-plane integral vanishes)    [B, N, 2]
    "m2"    sum of int y tensor y W, world frame (explicit SurfaceRep only)                    [B, N, 2, 2]

Small/sliver triangles use a conditioned device area rule. The nine-channel edge
layout is retained; scalar second moments are compiled alongside it on demand.
Per-item `qstatus` and `estimates` expose the empirical quadrature diagnostics.
Set SurfaceRep.polygon(..., conditioned=False) to retain closed edge evaluation.
exactly the arithmetic of `sceneOperation` (Density, Gradient of a constant, Covariance, Gradient with a per-query a1) on the moments of the same kernel, without the per-pair torch
operations: the pairs of a row are summed by one thread in a fixed order (deterministic), rotated to the world frame once per query.  Surface representations only; other
representations raise (callers keep the `sceneOperation` path for them).  `evaluate` can be called repeatedly on one `FusedWall` (new a1, other outputs): stage 1 is not repeated.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from ..edge import warpdisk, warpfused, warptriangle, warpbc
from ..edge.precision import real, sync as _sync, torch_real
from .fixedadj import fixed_topology
from .scene import BOX_EXACT_KERNELS, BoxRep, DiskArrayRep, SurfaceRep, boxTables

F64 = torch.float64
KINDS = {"lam": (0, 1), "g0": (1, 2), "cov": (2, 4), "a1g1": (3, 2), "lap": (4, 1), "m1": (5, 2), "m2": (6, 4)}


_CONSTANTS = {}


def _constant(values, device):
    key = (tuple(values),str(device),torch_real)
    if key not in _CONSTANTS:
        _CONSTANTS[key] = torch.tensor(values,dtype=torch_real,device=device)
    return _CONSTANTS[key]


@dataclass(frozen=True)
class WallOutput:
    name: str
    group: int
    kind: str


@wp.func
def _row_channel(c: wp.array2d(dtype=real), perm: wp.array(dtype=int), i0: int, i1: int,
                 group: int, channel: int, ind: real, qc: wp.array2d(dtype=real), qs: wp.array2d(dtype=int), row: int):
    if qs[row,group] != 0:
        return qc[row,group*12+channel]
    out = real(0.)
    for i in range(i0,i1):
        out += c[perm[i],group*9+channel]
    if channel == 0 or channel == 5 or channel == 8:
        out += ind
    return out


@wp.kernel
def _wall_contract_kernel(row_start: wp.array(dtype=int), perm: wp.array(dtype=int), c: wp.array2d(dtype=real),
                          cand: wp.array(dtype=int), lsup: wp.array(dtype=real), ind: wp.array(dtype=real),
                          Rm: wp.array(dtype=real), qc: wp.array2d(dtype=real), qs: wp.array2d(dtype=int),
                          n_out: int, o_group: wp.array(dtype=int), o_kind: wp.array(dtype=int), o_base: wp.array(dtype=int), o_dim: wp.array(dtype=int), o_ind: wp.array(dtype=int),
                          a1: wp.array(dtype=real), a1_base: int, bidx: int, N: int, pool: wp.array(dtype=real)):
    row = wp.tid()
    q,h = cand[row],lsup[row]
    i0,i1 = row_start[row],row_start[row+1]
    R00,R01,R10,R11 = Rm[0],Rm[1],Rm[2],Rm[3]
    for k in range(n_out):
        g,kind = o_group[k],o_kind[k]
        base = o_base[k]+(bidx*N+q)*o_dim[k]
        idv = real(0.)
        if o_ind[k] != 0:
            idv = ind[row]
        if kind == 0:
            pool[base] += _row_channel(c,perm,i0,i1,g,0,idv,qc,qs,row)
        elif kind == 4:
            s = real(0.)
            for i in range(i0,i1):
                p = perm[i]
                s += real(2.)*c[p,g*9]-c[p,g*9+5]-c[p,g*9+8]
            if qs[row,g] != 0:
                s = real(2.)*qc[row,g*12]-qc[row,g*12+5]-qc[row,g*12+8]
            pool[base] += s
        elif kind == 1 or kind == 5:
            ch = int(3)
            scale = real(1.)/h
            if kind == 5:
                ch = 1
                scale = real(h)
            vx = scale*_row_channel(c,perm,i0,i1,g,ch,real(0.),qc,qs,row)
            vy = scale*_row_channel(c,perm,i0,i1,g,ch+1,real(0.),qc,qs,row)
            pool[base] += R00*vx+R01*vy
            pool[base+1] += R10*vx+R11*vy
        elif kind == 2 or kind == 3:
            m00 = _row_channel(c,perm,i0,i1,g,5,idv,qc,qs,row)
            m01 = _row_channel(c,perm,i0,i1,g,6,idv,qc,qs,row)
            m10 = _row_channel(c,perm,i0,i1,g,7,idv,qc,qs,row)
            m11 = _row_channel(c,perm,i0,i1,g,8,idv,qc,qs,row)
            if kind == 2:
                pool[base] += R00*(m00*R00+m01*R01)+R01*(m10*R00+m11*R01)
                pool[base+1] += R00*(m00*R10+m01*R11)+R01*(m10*R10+m11*R11)
                pool[base+2] += R10*(m00*R00+m01*R01)+R11*(m10*R00+m11*R01)
                pool[base+3] += R10*(m00*R10+m01*R11)+R11*(m10*R10+m11*R11)
            else:
                aw0,aw1 = a1[a1_base+2*q],a1[a1_base+2*q+1]
                al0,al1 = R00*aw0+R10*aw1,R01*aw0+R11*aw1
                v0,v1 = al0*m00+al1*m10,al0*m01+al1*m11
                pool[base] += R00*v0+R01*v1
                pool[base+1] += R10*v0+R11*v1


@wp.kernel
def _second_contract_kernel(row_start: wp.array(dtype=int), perm: wp.array(dtype=int), c: wp.array2d(dtype=real),
                            cand: wp.array(dtype=int), sup: wp.array(dtype=real), ind: wp.array(dtype=real), R: wp.array(dtype=real),
                            qc: wp.array2d(dtype=real), qs: wp.array2d(dtype=int), plane: wp.array(dtype=real),
                            n_out: int, og: wp.array(dtype=int), ok: wp.array(dtype=int), ob: wp.array(dtype=int),
                            bidx: int, N: int, pool: wp.array(dtype=real)):
    row = wp.tid()
    for k in range(n_out):
        if ok[k] == 6:
            g = og[k]
            xx,xy,yy = real(0.),real(0.),real(0.)
            for i in range(row_start[row],row_start[row+1]):
                p = perm[i]
                xx += c[p,g*3]
                xy += c[p,g*3+1]
                yy += c[p,g*3+2]
            xx += ind[row]*plane[g*3]
            xy += ind[row]*plane[g*3+1]
            yy += ind[row]*plane[g*3+2]
            if qs[row,g] != 0:
                xx = real(qc[row,g*12+9])
                xy = real(qc[row,g*12+10])
                yy = real(qc[row,g*12+11])
            hh = sup[row]*sup[row]
            xx,xy,yy = xx*hh,xy*hh,yy*hh
            r0,r1,r2,r3 = R[0],R[1],R[2],R[3]
            base = ob[k]+(bidx*N+cand[row])*4
            pool[base] += r0*r0*xx+real(2.)*r0*r1*xy+r1*r1*yy
            off = r0*r2*xx+(r0*r3+r1*r2)*xy+r1*r3*yy
            pool[base+1] += off
            pool[base+2] += off
            pool[base+3] += r2*r2*xx+real(2.)*r2*r3*xy+r3*r3*yy


@wp.func
def _wrap_pi(a: wp.float64):
    two_pi = wp.float64(6.283185307179586476925286766559)
    r = a + wp.float64(3.1415926535897932384626433832795)
    r = r - two_pi * wp.floor(r / two_pi)
    return r - wp.float64(3.1415926535897932384626433832795)


@wp.func
def _chord_deficit(l: wp.float64, h: wp.float64, z: wp.float64, H: wp.float64, be: wp.float64, pn: wp.float64):
    """the part of the sector (1/2) H^2 (h - l) that a chord interval of an edge removes: (1/2) H^2 (c_hi - c_lo) - (1/2) z^2 (tan(c_hi - pn) - tan(c_lo - pn)), [c_lo, c_hi] = [l, h] cap (pn - be, pn + be) (the copy of the 2 pi periodic interval whose centre is nearest the midpoint); 0 when empty."""
    two_pi = wp.float64(6.283185307179586476925286766559)
    m = wp.float64(0.5) * (l + h)
    k = wp.floor((m - pn) / two_pi + wp.float64(0.5))
    c_lo = wp.max(l, pn + two_pi * k - be)
    c_hi = wp.min(h, pn + two_pi * k + be)
    out = wp.float64(0.0)
    if c_lo < c_hi:
        out = wp.float64(0.5) * H * H * (c_hi - c_lo) - wp.float64(0.5) * z * z * (wp.tan(c_hi - pn) - wp.tan(c_lo - pn))
    return out


@wp.kernel
def _cone_area_kernel(row_start: wp.array(dtype=int), perm: wp.array(dtype=int), pe: wp.array(dtype=int), cand: wp.array(dtype=int),
                      lpos: wp.array(dtype=wp.float64), lsup: wp.array(dtype=wp.float64), ind: wp.array(dtype=wp.float64),
                      verts: wp.array(dtype=wp.float64), edges: wp.array(dtype=int), axis: wp.array(dtype=wp.float64), Rm: wp.array(dtype=wp.float64), al: wp.float64,
                      N: int, out: wp.array(dtype=wp.float64)):
    """per query row: the areas area(solid cap disk(p, H) cap wedge(p, axis, al)) -> out[q] and the full disk -> out[N + q] (added), H = lsup[row].  Local form of cone_area.py: the far edges' sector parts of the
    per-edge formula sum to (1/2) H^2 W (indicator - background) along every ray (signed crossings), so  area = (1/2) H^2 W indicator - sum_{edges within H} s_e (chord deficit);  edges at segment distance >= H have an empty chord."""
    row = wp.tid()
    q = cand[row]
    H = lsup[row]
    px = lpos[2 * row]
    py = lpos[2 * row + 1]
    th = wp.atan2((-Rm[2] * axis[2 * q] + Rm[0] * axis[2 * q + 1]), Rm[0] * axis[2 * q] + Rm[2] * axis[2 * q + 1])      # the world axis in the body frame: atan2 of R^T axis (R = (c, -s, s, c))
    pi = wp.float64(3.1415926535897932384626433832795)
    two_pi = wp.float64(6.283185307179586476925286766559)
    wedge_on = al < pi
    a_wedge = wp.float64(0.0)
    a_full = wp.float64(0.0)
    for i in range(row_start[row], row_start[row + 1]):
        e = pe[perm[i]]
        if e < 0:                                                         # an empty slot of a fixed-capacity adjacency
            continue
        v0 = edges[2 * e]
        v1 = edges[2 * e + 1]
        Ax = verts[2 * v0] - px
        Ay = verts[2 * v0 + 1] - py
        Bx = verts[2 * v1] - px
        By = verts[2 * v1 + 1] - py
        cr = Ax * By - Ay * Bx
        L = wp.sqrt((Bx - Ax) * (Bx - Ax) + (By - Ay) * (By - Ay))
        if L > wp.float64(0.0) and wp.abs(cr) >= wp.float64(1.0e-300):
            s = wp.float64(1.0)
            if cr < wp.float64(0.0):
                s = wp.float64(-1.0)
            z = wp.abs(cr) / L
            if z < H:
                pa = wp.atan2(Ay, Ax)
                dphi = _wrap_pi(wp.atan2(By, Bx) - pa)
                lo = pa
                hi = pa + dphi
                if dphi < wp.float64(0.0):
                    lo = pa + dphi
                    hi = pa
                dx = (Bx - Ax) / L
                dy = (By - Ay) / L
                t = Ax * dx + Ay * dy
                pn = lo + _wrap_pi(wp.atan2(Ay - t * dy, Ax - t * dx) - lo)
                be = wp.acos(z / H)
                a_full += s * _chord_deficit(lo, hi, z, H, be, pn)
                if wedge_on:
                    c = lo + _wrap_pi(th - lo)
                    for kk in range(-1, 2):
                        w0 = c + two_pi * wp.float64(kk) - al
                        w1 = c + two_pi * wp.float64(kk) + al
                        l = wp.max(lo, w0)
                        h = wp.min(hi, w1)
                        if l < h:
                            a_wedge += s * _chord_deficit(l, h, z, H, be, pn)
                else:
                    a_wedge += s * _chord_deficit(lo, hi, z, H, be, pn)
    idv = ind[row]
    w_wedge = two_pi
    if wedge_on:
        w_wedge = wp.float64(2.0) * al
    out[q] = out[q] + wp.float64(0.5) * H * H * w_wedge * idv - a_wedge
    out[N + q] = out[N + q] + wp.float64(0.5) * H * H * two_pi * idv - a_full


@wp.kernel
def _dir_extreme_kernel(row_start: wp.array(dtype=int), perm: wp.array(dtype=int), pe: wp.array(dtype=int), cand: wp.array(dtype=int),
                        lpos: wp.array(dtype=wp.float64), lsup: wp.array(dtype=wp.float64), ind: wp.array(dtype=wp.float64),
                        verts: wp.array(dtype=wp.float64), edges: wp.array(dtype=int), vec: wp.array(dtype=wp.float64), vec_base: int, out_base: int, Rm: wp.array(dtype=wp.float64),
                        out: wp.array(dtype=wp.float64)):
    """per query row: max |w_hat . x_hat| over the directions x_hat from the query to the solid points within one support H = lsup[row] (w = the world vector vec[vec_base + 2 q] in the body frame; 0 for w = 0 or no solid in support).
    The solid cap disk(p, H) is seen under the union of the angular intervals of the edge pieces inside the disk (a ray enters the solid exactly where it crosses an edge); |cos| is maximal where the interval contains the
    line of w (value 1: the crossing of the line with the piece) or at an end of the piece (a vertex inside the disk or the intersection of the edge with the support circle).  max-accumulated into out[out_base + q]."""
    row = wp.tid()
    q = cand[row]
    H = lsup[row]
    px = lpos[2 * row]
    py = lpos[2 * row + 1]
    wx = vec[vec_base + 2 * q]
    wy = vec[vec_base + 2 * q + 1]
    bx = Rm[0] * wx + Rm[2] * wy                                                    # R^T w (R = (c, -s, s, c))
    by = -Rm[2] * wx + Rm[0] * wy
    nb = wp.sqrt(bx * bx + by * by)
    if nb > wp.float64(0.0):
        bx = bx / nb
        by = by / nb
        best = wp.float64(0.0)
        if ind[row] > wp.float64(0.5):                                                    # a query inside the solid sees it in every direction
            best = wp.float64(1.0)
        for i in range(row_start[row], row_start[row + 1]):
            e = pe[perm[i]]
            if e < 0:                                                                  # an empty slot of a fixed-capacity adjacency
                continue
            v0 = edges[2 * e]
            v1 = edges[2 * e + 1]
            Ax = verts[2 * v0] - px
            Ay = verts[2 * v0 + 1] - py
            Dx = verts[2 * v1] - px - Ax
            Dy = verts[2 * v1 + 1] - py - Ay
            a = Dx * Dx + Dy * Dy
            if a > wp.float64(0.0):
                bq = Ax * Dx + Ay * Dy
                disc = bq * bq - a * (Ax * Ax + Ay * Ay - H * H)
                if disc > wp.float64(0.0):
                    sq = wp.sqrt(disc)
                    t0 = wp.max(wp.float64(0.0), (-bq - sq) / a)
                    t1 = wp.min(wp.float64(1.0), (-bq + sq) / a)
                    if t0 < t1:
                        f = wp.float64(0.0)
                        crd = Dx * by - Dy * bx
                        if wp.abs(crd) > wp.float64(0.0):
                            ts = -(Ax * by - Ay * bx) / crd
                            if ts >= t0 and ts <= t1:
                                f = wp.float64(1.0)
                        if f < wp.float64(1.0):
                            for k in range(2):
                                t = t0
                                if k == 1:
                                    t = t1
                                rx = Ax + t * Dx
                                ry = Ay + t * Dy
                                rr = wp.sqrt(rx * rx + ry * ry)
                                if rr > wp.float64(0.0):
                                    f = wp.max(f, wp.abs(rx * bx + ry * by) / rr)
                        best = wp.max(best, f)
        o = out_base + q
        out[o] = wp.max(out[o], best)


@wp.func
def _disk_cum(D: wp.float64, R: wp.float64, psi: wp.float64):
    """I(psi) = int_0^psi (1/2)(hi^2 - lo^2) dpsi' for the solid disk (centre at distance D from the origin of the rays, radius R, support 1): the area of disk cap ball swept by the rays at angles in [0, psi] from the
    direction of the centre (psi in [0, pi]); closed form per segment (antiderivatives of t^2, t = D cos(psi) -+ sqrt(R^2 - D^2 sin^2(psi)): R^2 psi + (D^2 / 2) sin 2 psi -+ (s sqrt(R^2 - s^2) + R^2 asin(s / R)),
    s = D sin psi), the segments cut at the tangent rays and at the rays through the intersections of the circle with the support circle."""
    pi = wp.float64(3.1415926535897932384626433832795)
    a1 = wp.float64(-1.0)
    a2 = wp.float64(-1.0)
    if D > R:
        a1 = wp.asin(wp.min(R / D, wp.float64(1.0)))
    if D > wp.float64(1.0e-12):
        arg = (D * D + wp.float64(1.0) - R * R) / (wp.float64(2.0) * D)
        if wp.abs(arg) <= wp.float64(1.0):
            a2 = wp.acos(arg)
    # the cut angles inside (0, psi), ascending
    c1 = wp.float64(-1.0)
    c2 = wp.float64(-1.0)
    if a1 > wp.float64(0.0) and a1 < psi:
        c1 = a1
    if a2 > wp.float64(0.0) and a2 < psi:
        c2 = a2
    if c1 > wp.float64(0.0) and c2 > wp.float64(0.0) and c2 < c1:
        t = c1
        c1 = c2
        c2 = t
    if c1 < wp.float64(0.0):
        c1 = c2
        c2 = wp.float64(-1.0)
    total = wp.float64(0.0)
    lo = wp.float64(0.0)
    for k in range(3):
        hi = psi
        if k == 0 and c1 > wp.float64(0.0):
            hi = c1
        elif k == 1:
            if c1 > wp.float64(0.0) and c2 > wp.float64(0.0):
                lo = c1
                hi = c2
            elif c1 > wp.float64(0.0):
                lo = c1
            else:
                continue
        elif k == 2:
            if c2 > wp.float64(0.0):
                lo = c2
            else:
                continue
        if hi > lo:
            m = wp.float64(0.5) * (lo + hi)
            sm = D * wp.sin(m)
            if wp.abs(sm) < R:
                q = wp.sqrt(R * R - sm * sm)
                t1 = D * wp.cos(m) - q
                t2 = D * wp.cos(m) + q
                if t2 > wp.float64(0.0):
                    # hi
                    seg_hi = wp.float64(0.0)
                    if t2 >= wp.float64(1.0):
                        seg_hi = hi - lo
                    else:
                        sa = wp.clamp(D * wp.sin(lo), -R, R)
                        sb = wp.clamp(D * wp.sin(hi), -R, R)
                        fa = R * R * lo + wp.float64(0.5) * D * D * wp.sin(wp.float64(2.0) * lo) + (sa * wp.sqrt(wp.max(R * R - sa * sa, wp.float64(0.0))) + R * R * wp.asin(sa / R))
                        fb = R * R * hi + wp.float64(0.5) * D * D * wp.sin(wp.float64(2.0) * hi) + (sb * wp.sqrt(wp.max(R * R - sb * sb, wp.float64(0.0))) + R * R * wp.asin(sb / R))
                        seg_hi = fb - fa
                    seg_lo = wp.float64(0.0)
                    if t1 >= wp.float64(1.0):
                        seg_lo = hi - lo
                    elif t1 > wp.float64(0.0):
                        sa = wp.clamp(D * wp.sin(lo), -R, R)
                        sb = wp.clamp(D * wp.sin(hi), -R, R)
                        fa = R * R * lo + wp.float64(0.5) * D * D * wp.sin(wp.float64(2.0) * lo) - (sa * wp.sqrt(wp.max(R * R - sa * sa, wp.float64(0.0))) + R * R * wp.asin(sa / R))
                        fb = R * R * hi + wp.float64(0.5) * D * D * wp.sin(wp.float64(2.0) * hi) - (sb * wp.sqrt(wp.max(R * R - sb * sb, wp.float64(0.0))) + R * R * wp.asin(sb / R))
                        seg_lo = fb - fa
                    total += wp.float64(0.5) * (seg_hi - seg_lo)
    return total


@wp.func
def _disk_cum_any(D: wp.float64, R: wp.float64, psi: wp.float64):
    """the cumulative area I at any real angle (odd in psi, 2 pi periodic up to the full area T, which is only evaluated when the angle leaves (-pi, pi])."""
    two_pi = wp.float64(6.283185307179586476925286766559)
    p0 = _wrap_pi(psi)
    k = wp.floor((psi - p0) / two_pi + wp.float64(0.5))
    v = _disk_cum(D, R, wp.abs(p0))
    if p0 < wp.float64(0.0):
        v = -v
    if k != wp.float64(0.0):
        v = v + k * wp.float64(2.0) * _disk_cum(D, R, wp.float64(3.1415926535897932384626433832795))
    return v


@wp.kernel
def _disk_cone_area_kernel(slots: wp.array(dtype=int), K: int, cand: wp.array(dtype=int), lpos: wp.array(dtype=wp.float64), lsup: wp.array(dtype=wp.float64),
                           centres: wp.array(dtype=wp.float64), radii: wp.array(dtype=wp.float64), axis: wp.array(dtype=wp.float64), Rm: wp.array(dtype=wp.float64), al: wp.float64,
                           tmp: wp.array2d(dtype=wp.float64)):
    """one thread per (query row, slot, part): part 0 the full disk cap ball -> tmp[slot, 0]; parts 1 and 2 the cumulative areas at the two wedge limits -> tmp[slot, 1], tmp[slot, 2] (the latency of a
    launch is the serial work of its longest thread: the three closed-form evaluations run in parallel); the callers combine them and sum the K slots of a row in slot order."""
    tid = wp.tid()
    slot = tid / 3
    part = tid - slot * 3
    row = slot / K
    m = slots[slot]
    if m < 0:
        return
    q = cand[row]
    H = lsup[row]
    px = lpos[2 * row]
    py = lpos[2 * row + 1]
    pi = wp.float64(3.1415926535897932384626433832795)
    cx = centres[2 * m] - px
    cy = centres[2 * m + 1] - py
    D = wp.sqrt(cx * cx + cy * cy) / H
    R = radii[m] / H
    if part == 0:
        tmp[slot, 0] = wp.float64(2.0) * _disk_cum(D, R, pi) * H * H
    elif al < pi:
        th = wp.atan2((-Rm[2] * axis[2 * q] + Rm[0] * axis[2 * q + 1]), Rm[0] * axis[2 * q] + Rm[2] * axis[2 * q + 1])
        g = _wrap_pi(th - wp.atan2(cy, cx))
        if part == 1:
            tmp[slot, 1] = _disk_cum_any(D, R, g + al) * H * H
        else:
            tmp[slot, 2] = _disk_cum_any(D, R, g - al) * H * H


@wp.kernel
def _disk_dir_extreme_kernel(slots: wp.array(dtype=int), K: int, cand: wp.array(dtype=int), lpos: wp.array(dtype=wp.float64), lsup: wp.array(dtype=wp.float64),
                             centres: wp.array(dtype=wp.float64), radii: wp.array(dtype=wp.float64), vec: wp.array(dtype=wp.float64), vec_base: int, Rm: wp.array(dtype=wp.float64),
                             tmp: wp.array(dtype=wp.float64)):
    """one thread per (query row, slot): the direction extreme of one disk.  The directions from the query p to the points of the disk (centre c, radius R) within the support H form the interval [-b, b] about
    the direction of the centre: b = asin(R / d) when the tangent length sqrt(d^2 - R^2) is inside the support, else the angle where the disk's circle meets the support circle,
    acos((d^2 + H^2 - R^2) / (2 d H)); with psi the angle between the line of w and the centre direction, max |cos| = cos(max(0, psi - b)).  A query inside the disk (d <= R) sees it in every direction."""
    slot = wp.tid()
    m = slots[slot]
    if m < 0:
        return
    row = slot / K
    q = cand[row]
    H = lsup[row]
    wx = vec[vec_base + 2 * q]
    wy = vec[vec_base + 2 * q + 1]
    bx = Rm[0] * wx + Rm[2] * wy
    by = -Rm[2] * wx + Rm[0] * wy
    nb = wp.sqrt(bx * bx + by * by)
    if nb > wp.float64(0.0):
        cx = centres[2 * m] - lpos[2 * row]
        cy = centres[2 * m + 1] - lpos[2 * row + 1]
        d = wp.sqrt(cx * cx + cy * cy)
        R = radii[m]
        f = wp.float64(0.0)
        if d <= R:
            f = wp.float64(1.0)
        elif d - R < H:
            beta = wp.float64(0.0)
            if d * d - R * R <= H * H:
                beta = wp.asin(wp.min(R / d, wp.float64(1.0)))
            else:
                beta = wp.acos(wp.clamp((d * d + H * H - R * R) / (wp.float64(2.0) * d * H), wp.float64(-1.0), wp.float64(1.0)))
            cs = wp.abs(cx * bx + cy * by) / (d * nb)
            psi = wp.acos(wp.min(cs, wp.float64(1.0)))
            if psi <= beta:
                f = wp.float64(1.0)
            else:
                f = wp.cos(psi - beta)
        tmp[slot] = f


_SPEC_CACHE = {}


def _spec_arrays(outputs, B, N, dev, groups):
    """the output specification as device arrays, cached per (outputs, B, N): (o_group, o_kind, o_base, o_dim, o_ind, base list, pool size)."""
    key = (outputs, B, N, dev, tuple(g.channels for g in groups))
    if key not in _SPEC_CACHE:
        base, total = [], 0
        for o in outputs:
            base.append(total)
            total += B * N * KINDS[o.kind][1]
        i32 = lambda lst: wp.array(np.array(lst or [0], dtype=np.int32), dtype=int, device=dev)
        def needs_ind(o):
            ch = groups[o.group].channels
            return int(o.kind in ("lam", "cov", "a1g1") and (ch is None or bool(set(int(k) for k in ch) & {0, 5, 6, 7, 8})))
        _SPEC_CACHE[key] = (i32([o.group for o in outputs]), i32([KINDS[o.kind][0] for o in outputs]), i32(base), i32([KINDS[o.kind][1] for o in outputs]),
                            i32([needs_ind(o) for o in outputs]), base, total, any(needs_ind(o) for o in outputs))
    return _SPEC_CACHE[key]


class WallAggregate:
    """marker base of the wall aggregates a scheme consumes (the contract is documented in `provider.py`): `.out` (lam, G, Cov, cover, lap, tens per body), `evaluate(outputs, a1)`, `cone_area(axes, half_angle)`.
    `FusedWall` is the analytic one (exact edge integrals), `particles.ParticleAggregate` the wall-particle quadrature."""


class FusedWall(WallAggregate):
    """stage 1 of the fused wall evaluation at one position set (see the module docstring)."""

    def __init__(self, scene, adjacency, groups):
        self.scene = scene
        self.adj = adjacency
        self.groups = tuple(groups)
        self.dev = str(scene.device)
        self.N = adjacency.numQueries
        self.items = []                                       # per (body, rep) with pairs / rows: dict(bi, rep, topo, ba, rows, keep, ind, w, R); topo is None for the table rows of a box, c is None for a polygon item that only serves cone_area
        for bi, ba in enumerate(adjacency.bodies):
            for rep, topo in zip(ba.repList if ba.repList is not None else ba.body.reps, ba.reps):
                if not len(ba.cand):
                    continue
                if isinstance(rep, SurfaceRep):
                    if topo is not None:
                        self._add_item(bi, ba, rep, topo, range(len(self.groups)))
                elif isinstance(rep, BoxRep):
                    self._add_box(bi, ba, rep)
                elif isinstance(rep, DiskArrayRep):
                    self._add_disks(bi, ba, rep, topo)
                else:
                    raise NotImplementedError("FusedWall: surface and box representations only (got %s; implicit / SDF bodies need the fixed-capacity adjacency, `fixedadj`)" % type(rep).__name__)

    def _item(self, bi, ba, rep, topo, c, perm, start, ind0):
        rows = len(ba.cand)
        cand32, lsup = ba.cand.to(torch.int32).contiguous(), ba.lsup.to(torch_real).contiguous()
        Rf = ba.body.pose.Rflat().clone()                                # Pose.R = [[c, -s], [s, c]] flat, on the device (own memory: `copy_from` writes it)
        Rt = Rf.to(torch_real).contiguous()
        from ..native.backend import is_native
        native = is_native()
        w = None if c is None or native else (wp.from_torch(start, dtype=wp.int32), wp.from_torch(perm, dtype=wp.int32), wp.from_torch(c, dtype=real),
                                    wp.from_torch(cand32, dtype=wp.int32), wp.from_torch(lsup, dtype=real))
        ind = None
        if ind0:                                                         # the indicator is part of the channels (box tables) or belongs to another item: add nothing in the contraction
            z = torch.zeros(rows, dtype=torch_real, device=self.dev)
            ind = (z, None if native else wp.from_torch(z, dtype=real))
        qc = torch.zeros((rows,12*len(self.groups)),dtype=torch_real,device=self.dev)
        qs = torch.zeros((rows,len(self.groups)),dtype=torch.int32,device=self.dev)
        self.items.append(dict(bi=bi, rep=rep, topo=topo, ba=ba, rows=rows, keep=(c, perm, start, cand32, lsup), ind=ind, fixed_ind=bool(ind0), w=w, R=(Rt, Rf, None if native else wp.from_torch(Rt, dtype=real), None if native else wp.from_torch(Rf.contiguous(), dtype=wp.float64)), quad=qc, qstatus=qs, estimates={}, second=None))

    def _add_item(self, bi, ba, rep, topo, gidx, ind0=False):
        """a polygon item: the pair channels of the groups `gidx` (zero-padded to the full layout), pairs of a row summed in a fixed order."""
        gidx = list(gidx)
        from ..native.backend import is_native
        from .fixedadj import FixedTopology
        if is_native() and isinstance(topo,FixedTopology) and gidx:
            from ..native.edge import fixed_fused_channels
            c = fixed_fused_channels(topo,ba.lpos,ba.lsup,rep.vertices,rep.edges,tuple(self.groups[g] for g in gidx))
        else:
            c = warpfused.fused_channels(topo.qi, topo.e, ba.lpos, ba.lsup, rep.vertices, rep.edges, tuple(self.groups[g] for g in gidx), device=self.dev) if gidx else None
        if c is not None and len(gidx) < len(self.groups):
            full = torch.zeros((c.shape[0], 9 * len(self.groups)), dtype=c.dtype, device=c.device)
            for k, g in enumerate(gidx):
                full[:, 9 * g:9 * g + 9] = c[:, 9 * k:9 * k + 9]
            c = full
        rows = len(ba.cand)
        perm, start = topo.csr(rows)
        self._item(bi, ba, rep, topo, c, perm, start, ind0)
        it = self.items[-1]
        it['gidx'] = gidx
        if rep._triangle is not None and c is not None:
            for g in gidx:
                values,estimate,status = warptriangle.channels(rep.vertices,ba.lpos,ba.lsup,rep._triangle,
                    self.groups[g].kernel,rep.background,valid=ba.valid)
                ch = self.groups[g].channels
                mask = _constant([float(ch is None or k in ch) for k in range(12)],self.dev)
                it['quad'][:,g*12:(g+1)*12] = values.to(torch_real)*mask
                it['qstatus'][:,g] = status
                it['estimates'][g] = estimate


    def _add_disks(self, bi, ba, rep, topo):
        """a bundle of disks: the channels of every (query, disk) slot of every group from the tables in one launch (`warpdisk`), complete (the indicator is inside lam / g1: `ind0`), summed per row in slot order."""
        if topo is None:
            raise NotImplementedError("FusedWall: a DiskArrayRep needs the fixed-capacity adjacency (`fixedadj`)")
        c = warpdisk.disk_channels_device(topo.qi, topo.e, ba.lpos, ba.lsup, rep.centres, rep.radii, self.groups, device=self.dev)
        perm, start = topo.csr(len(ba.cand))
        self._item(bi, ba, rep, topo, c, perm, start, True)

    def _add_box(self, bi, ba, rep):
        """a box: the groups of tabulated kernels are four corner lookups per query row (no pairs, one row = one 'pair', the indicator is inside the channels); the kinked kernels of `BOX_EXACT_KERNELS` (`cone`)
        take the exact polygon of the same body (`rep.surface()`), which also serves `cone_area`."""
        tab = [g for g, grp in enumerate(self.groups) if grp.kernel not in BOX_EXACT_KERNELS]
        rows, dev = len(ba.cand), self.dev
        if tab:
            c = torch.zeros((rows, 9 * len(self.groups)), dtype=torch_real, device=dev)
            for kern in dict.fromkeys(self.groups[g].kernel for g in tab):
                t = boxTables(kern, dev)
                blk = t.block(ba.lpos, ba.lsup, rep.lo_h, rep.hi_h)      # [rows, 9] units of h, the library convention of warpbc.edge_channels
                if rep.solid == "outside":                                  # the solid is the plane minus the box
                    if getattr(t, "_plane", None) is None:
                        big = torch.full((1,), 1e3, dtype=F64, device=dev)
                        L, M, G0, G1 = t.channels(-big, big, -big, big)
                        t._plane = torch.cat([L[:, None], M, G0, G1.flatten(1)], 1)
                    blk = t._plane - blk
                if ba.valid is not None:                                    # fixed-capacity adjacency: every query is a row, only the candidates see the box
                    blk = blk * ba.valid[:, None]
                blk = blk.to(torch_real)
                for g in tab:
                    if self.groups[g].kernel == kern:
                        c[:, 9 * g:9 * g + 9] = blk
            ar = torch.arange(rows, dtype=torch.int32, device=dev)
            self._item(bi, ba, None, None, c, ar, torch.arange(rows + 1, dtype=torch.int32, device=dev), True)
        surf = rep.surface()
        topo = surf.topology(ba.lpos, ba.lsup) if ba.valid is None else fixed_topology(surf, ba.lpos, ba.lsup, ba.valid, self.adj.supportMax)
        if topo is not None:
            exact = [g for g in range(len(self.groups)) if g not in tab]
            self._add_item(bi, ba, surf, topo, exact, ind0=True)

    @staticmethod
    def supported(scene, lowering=True):
        """surface and box bodies; with `lowering` (the fixed-capacity adjacency builds the polygons) also disks of `ImplicitRep` and `SdfRep` bodies, which are integrated as their exact tier-2 polygon."""
        if lowering:
            return all(b.fusable() for b in scene.bodies)
        return all(isinstance(r, (SurfaceRep, BoxRep)) for b in scene.bodies for r in b.reps)

    def evaluate(self, outputs, a1=None):
        """{name: tensor [B, N, ...]} float64, world frame.  `a1`: [B, N, 2] world vectors for the "a1g1" outputs."""
        from ..native.backend import is_native
        if is_native():
            from ..native.wall import evaluate_wall
            return evaluate_wall(self, outputs, a1)
        outputs = tuple(outputs)
        if any(o.kind == 'm2' for o in outputs) and any(not isinstance(rep,SurfaceRep) for body in self.scene.bodies for rep in body.reps):
            raise NotImplementedError('m2 output currently requires explicit SurfaceRep geometry')
        B, N, dev = len(self.scene.bodies), self.N, self.dev
        o_group, o_kind, o_base, o_dim, o_ind, base, total, any_ind = _spec_arrays(outputs, B, N, dev, self.groups)
        pool = torch.zeros(max(total, 1), dtype=torch_real, device=dev)
        need_a1 = any(o.kind == "a1g1" for o in outputs)
        if need_a1 and a1 is None:
            raise ValueError("FusedWall.evaluate: a1 [B, N, 2] is required for 'a1g1' outputs")
        a1t = (a1 if need_a1 else torch.zeros(1, dtype=F64, device=dev)).to(torch_real).contiguous().reshape(-1)
        wa1, wpool = wp.from_torch(a1t, dtype=real), wp.from_torch(pool, dtype=real)
        for it in self.items:
            if it["w"] is None:
                continue
            if any_ind:
                if it["ind"] is None:
                    ind = it["topo"].indicator(it["rep"], it["ba"].lpos, it["ba"].lsup).to(torch_real).contiguous()
                    it["ind"] = (ind, wp.from_torch(ind, dtype=real))
                windv = it["ind"][1]
            else:
                if it.get("ind0") is None:
                    z = torch.zeros(it["rows"], dtype=torch_real, device=dev)
                    it["ind0"] = (z, wp.from_torch(z, dtype=real))
                windv = it["ind0"][1]
            wstart, wperm, wc, wcand, wlsup = it["w"]
            wR = it["R"][2]
            wp.launch(_wall_contract_kernel, dim=it["rows"], device=dev, inputs=[
                wstart, wperm, wc, wcand, wlsup, windv, wR, wp.from_torch(it["quad"],dtype=real), wp.from_torch(it["qstatus"],dtype=wp.int32),
                len(outputs), o_group, o_kind, o_base, o_dim, o_ind, wa1, it["bi"] * N * 2, it["bi"], N, wpool])
            if any(o.kind == 'm2' for o in outputs):
                self._ensure_second(it)
                if it['ind'] is None:
                    ind = it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(torch_real).contiguous()
                    it['ind'] = (ind,wp.from_torch(ind,dtype=real))
                wp.launch(_second_contract_kernel,dim=it['rows'],device=dev,inputs=[
                    wstart,wperm,wp.from_torch(it['second'][0],dtype=real),wcand,wlsup,it['ind'][1],wR,
                    wp.from_torch(it['quad'],dtype=real),wp.from_torch(it['qstatus'],dtype=wp.int32),wp.from_torch(it['second'][1],dtype=real),
                    len(outputs),o_group,o_kind,o_base,it['bi'],N,wpool])
        _sync(dev)
        res = {}
        for o, b0 in zip(outputs, base):
            dim = KINDS[o.kind][1]
            t = pool[b0:b0 + B * N * dim].to(F64)
            shape = {"lam": (B, N), "lap": (B, N), "g0": (B, N, 2), "a1g1": (B, N, 2), "cov": (B, N, 2, 2), "m1": (B, N, 2), "m2": (B, N, 2, 2)}[o.kind]
            res[o.name] = t.reshape(shape)
        return res

    def _ensure_second(self, it):
        if it['second'] is not None:
            return
        dev = self.dev
        c2 = torch.zeros((it['keep'][0].shape[0],3*len(self.groups)),dtype=torch_real,device=dev)
        planes = torch.zeros(3*len(self.groups),dtype=torch_real,device=dev)
        for g in it.get('gidx', []):
            ch = self.groups[g].channels
            mask = _constant([float(ch is None or k in ch) for k in (9,10,11)],dev)
            group = self.groups[g].resolved()
            route = (group.nodes,group.panels) if group.route == 'cheb' else False
            from ..native.backend import is_native
            from .fixedadj import FixedTopology
            if is_native() and isinstance(it['topo'],FixedTopology):
                from ..native.edge import _fixed_channels
                value = _fixed_channels(it['topo'],it['ba'].lpos,it['ba'].lsup,it['rep'].vertices,it['rep'].edges,
                                        group.kernel,stable=route,precision=str(torch_real).removeprefix('torch.'),second=True)
            else:
                value = warpbc.second_channels(it['topo'].qi,it['topo'].e,it['ba'].lpos,it['ba'].lsup,
                    it['rep'].vertices,it['rep'].edges,group.kernel,device=dev,stable=route)
            c2[:,g*3:(g+1)*3] = value.to(torch_real)*mask
            mass = warptriangle.plane_second_moment(self.groups[g].kernel)
            planes[g*3:(g+1)*3] = _constant([mass,0.,mass],dev)*mask
        it['second'] = (c2,planes)


    def _tensors(self):
        """every persistent input of the contraction / cone-area kernels of this FusedWall, in a fixed order: (name, item index, tensor)."""
        out = []
        for k, it in enumerate(self.items):
            keep, topo, ba = it["keep"], it["topo"], it["ba"]
            if keep[0] is not None:
                out.append(("c", k, keep[0]))
            if it['second'] is not None:
                out.append(("second",k,it['second'][0]))
            for g in sorted(it['estimates']):
                out.append(("estimate."+str(g),k,it['estimates'][g]))
            out.append(("quad",k,it["quad"]))
            out.append(("qstatus",k,it["qstatus"]))
            out.append(("lsup", k, keep[4]))
            if topo is not None:
                out.append(("e", k, topo.e))
                if hasattr(topo, "ind"):
                    out.append(("ind", k, topo.ind))
            out.append(("lpos", k, ba.lpos))
            out.append(("blsup", k, ba.lsup))
            if ba.valid is not None:
                out.append(("valid", k, ba.valid))
            out.append(("R0", k, it["R"][0]))
            out.append(("R1", k, it["R"][1]))
        for name in sorted(getattr(self, "out", {})):
            out.append(("out." + name, -1, self.out[name]))
        return out

    def copy_from(self, other):
        """overwrite the data of this FusedWall with that of `other` (the same scene, groups and query count) in place, so that kernels / CUDA graphs that read this object's buffers see the new position set;
        the arrays derived lazily from them are rebuilt by their kernels (call `reset_derived` when this object outlives a graph capture)."""
        for current,new in zip(self.items,other.items):
            if current['second'] is not None:
                other._ensure_second(new)
        a, b = self._tensors(), other._tensors()
        assert [(n, k) for n, k, _ in a] == [(n, k) for n, k, _ in b], "FusedWall.copy_from: different structure"
        for (_, _, ta), (_, _, tb) in zip(a, b):
            ta.copy_(tb)

    def reset_derived(self):
        """drop the lazily built arrays (they live in the memory of whatever CUDA graph first used them)."""
        for it in self.items:
            if not it["fixed_ind"]:
                it["ind"] = None
            it["ind0"] = None
            it["cone"] = None
            it["second"] = None

    def _poly_cache(self, it):
        """float64 device copies of the inputs of the polygon kernels (cone area, direction extreme) of one item, built once per position set."""
        if it.get("cone") is None:
            ba, rep, dev = it["ba"], it["rep"], self.dev
            lpos = ba.lpos.to(F64).contiguous().reshape(-1)
            lsup = ba.lsup.to(F64).contiguous()
            ind = it["topo"].indicator(rep, ba.lpos, ba.lsup).to(F64).contiguous()
            verts = rep.vertices.to(dev, F64).contiguous().reshape(-1)
            edges = rep.edges.to(dev, torch.int32).contiguous().reshape(-1)
            pe = it["topo"].e.to(torch.int32).contiguous()
            from ..native.backend import is_native
            it["cone"] = (lpos, lsup, ind, verts, edges, pe,
                          None if is_native() else tuple(wp.from_torch(t, dtype=dt) for t, dt in ((lpos, wp.float64), (lsup, wp.float64), (ind, wp.float64), (verts, wp.float64), (edges, wp.int32), (pe, wp.int32))))
        return it["cone"]

    def dir_extreme(self, vecs):
        """[B, N] float64: for the world vectors `vecs` [B, N, 2] (one per body and query) the largest |cos| between the vector and a direction from the query to a solid point of that body within one support
        (1 where the line of the vector meets the solid within the support, 0 where there is no solid in support or the vector vanishes): the geometry of a maximum over wall particles of |w . x_hat|.  Polygon bodies
        (surface, box, implicit / SDF lowered to polygons) and disk arrays (closed form per disk)."""
        from ..native.backend import is_native
        if is_native():
            from ..native.contact import evaluate
            return evaluate(self,vecs)
        N, dev = self.N, self.dev
        B = len(self.scene.bodies)
        out = torch.zeros(B * N, dtype=F64, device=dev)
        wout = wp.from_torch(out, dtype=wp.float64)
        wvec = wp.from_torch(vecs.to(F64).contiguous().reshape(-1), dtype=wp.float64)
        for it in self.items:
            if it["topo"] is None:
                continue
            _, perm, start, cand32, _ = it["keep"]
            if isinstance(it["rep"], DiskArrayRep):
                rep, ba = it["rep"], it["ba"]
                if it.get("cone") is None:
                    lpos = ba.lpos.to(F64).contiguous().reshape(-1)
                    lsup = ba.lsup.to(F64).contiguous()
                    cen = rep.centres.to(dev, F64).contiguous().reshape(-1)
                    rad = rep.radii.to(dev, F64).contiguous()
                    sl = it["topo"].e.to(torch.int32).contiguous()
                    it["cone"] = (lpos, lsup, cen, rad, sl, tuple(wp.from_torch(t, dtype=dt) for t, dt in ((lpos, wp.float64), (lsup, wp.float64), (cen, wp.float64), (rad, wp.float64), (sl, wp.int32))))
                wl, ws, wc, wr, wsl = it["cone"][5]
                K = it["topo"].K
                tmp = torch.zeros(it["rows"] * K, dtype=F64, device=dev)
                wp.launch(_disk_dir_extreme_kernel, dim=it["rows"] * K, device=dev, inputs=[wsl, K, wp.from_torch(cand32, dtype=wp.int32), wl, ws, wc, wr, wvec, it["bi"] * N * 2, it["R"][3],
                                                                                              wp.from_torch(tmp, dtype=wp.float64)])
                rowmax = tmp.reshape(it["rows"], K).amax(1)
                idx = it["bi"] * N + ba.cand.long()
                out[idx] = torch.maximum(out[idx], rowmax)
                continue
            wl, ws, wi, wv, we, wpe = self._poly_cache(it)[6]
            wp.launch(_dir_extreme_kernel, dim=it["rows"], device=dev, inputs=[
                wp.from_torch(start, dtype=wp.int32), wp.from_torch(perm, dtype=wp.int32), wpe, wp.from_torch(cand32, dtype=wp.int32),
                wl, ws, wi, wv, we, wvec, it["bi"] * N * 2, it["bi"] * N, it["R"][3], wout])
            if it["rep"].background:                                                  # a query outside the candidate list of a background rep is deep in its solid
                ba = it["ba"]
                if ba.valid is None:
                    out_of = torch.ones(N, dtype=torch.bool, device=dev)
                    out_of[ba.cand.long()] = False
                else:
                    out_of = ~ba.valid
                seg = out[it["bi"] * N:(it["bi"] + 1) * N]
                seg[out_of & (vecs[it["bi"]].to(F64).norm(dim=1) > 0)] = 1.0
        _sync(dev)
        return out.reshape(B, N)

    def cone_area(self, axes, half_angle):
        """[2, N] float64: area(solid cap disk(x, H) cap wedge(x, axis, half_angle)) (row 0, units length^2; `half_angle >= pi` = the full disk) and the full-disk area (row 1) for the world `axes` [N, 2]
        (only the direction matters), summed over the bodies (a query outside the candidate list of a background rep is deep in its solid: the full sector); one launch per (body, rep) over the pair topology of this position set (`scene/cone_area.py` is the reference).  The disk radius is the support of the
        query, so the pair filter (edges within one support) contains every edge with a chord.  Evaluated in float64 whatever the edge-kernel precision (angle differences near pi/2 amplify float32 round-off)."""
        from ..native.backend import is_native
        if is_native():
            from ..native.contact import evaluate
            return evaluate(self,axes,half_angle)
        N, dev = self.N, self.dev
        out = torch.zeros(2 * N, dtype=F64, device=dev)
        wout = wp.from_torch(out, dtype=wp.float64)
        axis = wp.from_torch(axes.to(F64).contiguous().reshape(-1), dtype=wp.float64)
        for it in self.items:
            if it["topo"] is None:                                                    # the table rows of a box (its polygon item serves)
                continue
            ba, rep = it["ba"], it["rep"]
            _, perm, start, cand32, _ = it["keep"]
            if isinstance(rep, DiskArrayRep):
                if it.get("cone") is None:
                    lpos = ba.lpos.to(F64).contiguous().reshape(-1)
                    lsup = ba.lsup.to(F64).contiguous()
                    cen = rep.centres.to(dev, F64).contiguous().reshape(-1)
                    rad = rep.radii.to(dev, F64).contiguous()
                    sl = it["topo"].e.to(torch.int32).contiguous()
                    it["cone"] = (lpos, lsup, cen, rad, sl, tuple(wp.from_torch(t, dtype=dt) for t, dt in ((lpos, wp.float64), (lsup, wp.float64), (cen, wp.float64), (rad, wp.float64), (sl, wp.int32))))
                wl, ws, wc, wr, wsl = it["cone"][5]
                K = it["topo"].K
                tmp = torch.zeros((it["rows"] * K, 3), dtype=F64, device=dev)
                wp.launch(_disk_cone_area_kernel, dim=it["rows"] * K * 3, device=dev, inputs=[wsl, K, wp.from_torch(cand32, dtype=wp.int32), wl, ws, wc, wr, axis, it["R"][3],
                                                                                              wp.float64(float(half_angle)), wp.from_torch(tmp, dtype=wp.float64)])
                full = tmp[:, 0]
                wedge = (tmp[:, 1] - tmp[:, 2]) if float(half_angle) < math.pi else full
                sums = torch.stack([wedge, full], 1).reshape(it["rows"], K, 2).sum(1)           # the slots of a row in slot order: deterministic
                out[ba.cand.long()] += sums[:, 0]
                out[N + ba.cand.long()] += sums[:, 1]
                continue
            wl, ws, wi, wv, we, wpe = self._poly_cache(it)[6]
            wp.launch(_cone_area_kernel, dim=it["rows"], device=dev, inputs=[
                wp.from_torch(start, dtype=wp.int32), wp.from_torch(perm, dtype=wp.int32), wpe, wp.from_torch(cand32, dtype=wp.int32),
                wl, ws, wi, wv, we, axis, it["R"][3], wp.float64(float(half_angle)), N, wout])
            if rep.background:
                out_of = torch.ones(N, dtype=F64, device=dev)
                if ba.valid is None:
                    out_of[ba.cand.long()] = 0.0
                else:
                    out_of = (~ba.valid).to(F64)
                sup = self.adj.queryParticles.supports.to(dev, F64)
                wedge = 2.0 * float(half_angle) if float(half_angle) < math.pi else 2.0 * math.pi
                out[:N] += out_of * 0.5 * sup * sup * wedge
                out[N:] += out_of * math.pi * sup * sup
        _sync(dev)
        return out.reshape(2, N)
