"""Selected-branch polygon contact products, matching native contact.h.

Native forward is retained. Products differentiate the chord-deficit/cone and
clipped-segment directional-extreme formulas, including query/support, vertices,
vector and rigid rotation. Membership, winding, wrap counts and maxima use their
selected branch. Higher derivatives and disk/conditioned geometry remain outside
this contract.
"""
import math
import torch
from ._build import build


def _sqrt(x):
    positive = x > 0
    return torch.where(positive, torch.where(positive, x, 1.).sqrt(), 0.)


def _atan(y, x):
    valid = (y != 0) | (x != 0)
    return torch.atan2(torch.where(valid, y, 0.), torch.where(valid, x, 1.))


def _wrap(x):
    return x + math.pi - 2 * math.pi * torch.floor((x + math.pi) / (2 * math.pi)) - math.pi


def _deficit(l, h, z, H, be, pn):
    k = torch.floor(((l + h) * .5 - pn) / (2 * math.pi) + .5)
    lo = torch.maximum(l, pn + 2 * math.pi * k - be)
    hi = torch.minimum(h, pn + 2 * math.pi * k + be)
    active = lo < hi
    lo = torch.where(active, lo, pn)
    hi = torch.where(active, hi, pn)
    return .5 * H * H * (hi - lo) - .5 * z * z * ((hi - pn).tan() - (lo - pn).tan())


def _expression(out, pos, sup, verts, vec, R, *, pe, perm, cand, edges, ind, queries, body, half_angle, direction):
    rows = sup.numel()
    K = pe.numel() // rows
    ei = pe[perm.long()].long()
    active = ei >= 0
    ends = edges.reshape(-1, 2)[ei.clamp_min(0)].long()
    row = torch.arange(rows, device=pos.device).repeat_interleave(K)
    points = pos.reshape(-1, 2)
    A = verts.reshape(-1, 2)[ends[:, 0]] - points[row]
    B = verts.reshape(-1, 2)[ends[:, 1]] - points[row]
    # Harmless dummy geometry prevents singular arithmetic in inactive slots.
    A = torch.where(active[:, None], A, A.new_tensor([1., 1.]))
    B = torch.where(active[:, None], B, B.new_tensor([2., 1.]))
    Ax, Ay, Bx, By = A[:, 0], A[:, 1], B[:, 0], B[:, 1]
    H = sup[row]
    q = cand.long()
    v = vec.reshape(-1, 2)[body * queries + q if direction else q]
    bx = R[0] * v[:, 0] + R[2] * v[:, 1]
    by = -R[2] * v[:, 0] + R[0] * v[:, 1]
    if direction:
        norm = _sqrt(bx * bx + by * by)
        nonzero = norm > 0
        bx = (bx / torch.where(nonzero, norm, 1.))[row]
        by = (by / torch.where(nonzero, norm, 1.))[row]
        Dx, Dy = Bx - Ax, By - Ay
        a = Dx * Dx + Dy * Dy
        b = Ax * Dx + Ay * Dy
        disc = b * b - a * (Ax * Ax + Ay * Ay - H * H)
        valid = active & (a > 0) & (disc > 0)
        den = torch.where(a > 0, a, 1.)
        sq = _sqrt(disc)
        t0 = torch.maximum(torch.zeros_like(a), (-b - sq) / den)
        t1 = torch.minimum(torch.ones_like(a), (-b + sq) / den)
        valid = valid & (t0 < t1)
        cr = Dx * by - Dy * bx
        ts = -(Ax * by - Ay * bx) / torch.where(cr != 0, cr, 1.)
        intersects = (cr != 0) & (ts >= t0) & (ts <= t1)
        best = torch.zeros_like(H)
        for t in (t0, t1):
            rx, ry = Ax + t * Dx, Ay + t * Dy
            rr = _sqrt(rx * rx + ry * ry)
            value = (rx * bx + ry * by).abs() / torch.where(rr > 0, rr, 1.)
            value = torch.where(rr > 0, value, 0.)
            best = torch.where(value > best, value, best)
        best = torch.where(intersects, 1., best)
        best = torch.where(valid, best, 0.).reshape(rows, K)
        value = torch.where(ind > .5, 1., 0.)
        for k in range(K):
            value = torch.where(best[:, k] > value, best[:, k], value)
        value = torch.where(nonzero, value, 0.)
        idx = body * queries + q
        previous = out[idx]
        result = torch.where(value > previous, value, previous)
        return out.index_copy(0, idx, result)
    theta = _atan(by, bx)[row]
    cr = Ax * By - Ay * Bx
    L = _sqrt((Bx - Ax)**2 + (By - Ay)**2)
    z = cr.abs() / torch.where(L > 0, L, 1.)
    valid = active & (L > 0) & (cr.abs() >= 1e-300) & (z < H)
    sign = torch.where(cr < 0, -1., 1.)
    pa = _atan(Ay, Ax)
    dphi = _wrap(_atan(By, Bx) - pa)
    lo, hi = torch.minimum(pa, pa + dphi), torch.maximum(pa, pa + dphi)
    dx, dy = (Bx - Ax) / torch.where(L > 0, L, 1.), (By - Ay) / torch.where(L > 0, L, 1.)
    t = Ax * dx + Ay * dy
    pn = lo + _wrap(_atan(Ay - t * dy, Ax - t * dx) - lo)
    # Invalid slots must not evaluate acos beyond its domain or at its singular
    # endpoints; their selected contribution and derivative are exactly zero.
    ratio = torch.where(valid, z / H, .5)
    be = torch.acos(ratio)
    full = _deficit(lo, hi, z, H, be, pn)
    if half_angle < math.pi:
        center = lo + _wrap(theta - lo)
        wedge = torch.zeros_like(full)
        for k in (-1, 0, 1):
            lower = torch.maximum(lo, center + 2 * math.pi * k - half_angle)
            upper = torch.minimum(hi, center + 2 * math.pi * k + half_angle)
            deficit = _deficit(lower, upper, z, H, be, pn)
            wedge = wedge + torch.where(lower < upper, deficit, 0.)
    else:
        wedge = full
    full = torch.where(valid, sign * full, 0.).reshape(rows, K).sum(1)
    wedge = torch.where(valid, sign * wedge, 0.).reshape(rows, K).sum(1)
    width = 2 * half_angle if half_angle < math.pi else 2 * math.pi
    front = out[:queries].index_add(0, q, .5 * sup * sup * width * ind - wedge)
    back = out[queries:].index_add(0, q, math.pi * sup * sup * ind - full)
    return torch.cat((front, back))


class _Contact(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, pos, sup, verts, vec, R, start, perm, pe, cand, ind, edges, queries, body, half_angle, direction):
        result = out.clone()
        build('contact').polygon_contact([start, perm, pe, cand, pos, sup, ind, verts, edges, vec, R, result], queries, body, half_angle, direction)
        ctx.save_for_backward(out, pos, sup, verts, vec, R, pe, perm, cand, edges, ind)
        ctx.save_for_forward(out, pos, sup, verts, vec, R, pe, perm, cand, edges, ind)
        ctx.meta = dict(queries=queries, body=body, half_angle=half_angle, direction=direction)
        return result

    @staticmethod
    def expression(ctx):
        out, pos, sup, verts, vec, R, pe, perm, cand, edges, ind = ctx.saved_tensors
        def fn(*values):
            return _expression(*values, pe=pe, perm=perm, cand=cand, edges=edges, ind=ind, **ctx.meta)
        return fn, (out, pos, sup, verts, vec, R)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, load):
        fn, values = _Contact.expression(ctx)
        with torch.enable_grad():
            _, transpose = torch.func.vjp(fn, *values)
            gradients = transpose(load)
        return (*gradients, *([None] * 10))

    @staticmethod
    def jvp(ctx, *tangents):
        fn, values = _Contact.expression(ctx)
        tangent = tuple(torch.zeros_like(v) if t is None else t for v, t in zip(values, tangents))
        with torch.enable_grad():
            return torch.autograd.functional.jvp(fn, values, tangent)[1]
