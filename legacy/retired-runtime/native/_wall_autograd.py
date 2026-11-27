"""Native wall primals with first-order Torch algebraic contraction products.

The forward retains fixed-order native sums. The product expression is the
same linear contraction, support scaling and rigid-frame map (wall.h); no
geometry is reconstructed, detached or numerically differenced.
"""
import torch
from ._build import build


def _expression(c, h, R, quad, a1, second, plane, *, ind, perm, cand, status,
                specifications, body, queries, bodies):
    rows, groups = status.shape
    # Native Scene uses fixed-capacity rows, including one-slot table rows.
    channels = c[perm.long()].reshape(rows, -1, groups, 9).sum(1)
    use_quad = status.bool()
    q = quad.reshape(rows, groups, 12)
    rot = R.reshape(2, 2)
    chunks = []
    for group, kind, _, width, use_ind in specifications:
        raw = channels[:, group]
        values = torch.where(use_quad[:, group, None], q[:, group, :9], raw)
        indicator = ind if use_ind else torch.zeros_like(ind)
        if kind == 0:
            value = values[:, 0] + torch.where(use_quad[:, group], 0., indicator)
        elif kind == 4:
            value = 2 * values[:, 0] - values[:, 5] - values[:, 8]
        elif kind in (1, 5):
            start = 3 if kind == 1 else 1
            scale = 1 / h if kind == 1 else h
            value = (values[:, start:start+2] * scale[:, None]) @ rot.T
        elif kind in (2, 3):
            C = values[:, 5:9].reshape(rows, 2, 2)
            C = C + torch.where(use_quad[:, group], 0., indicator)[:, None, None] * torch.eye(2, device=c.device, dtype=c.dtype)
            if kind == 2:
                value = rot @ C @ rot.T
            else:
                local = a1.reshape(bodies, queries, 2)[body, cand.long()] @ rot
                value = (local[:, None, :] @ C).squeeze(1) @ rot.T
        elif kind == 6:
            s = second[perm.long()].reshape(rows, -1, groups, 3).sum(1)[:, group]
            s = s + ind[:, None] * plane.reshape(groups, 3)[group]
            s = torch.where(use_quad[:, group, None], q[:, group, 9:12], s) * h[:, None]**2
            C = torch.stack((s[:, 0], s[:, 1], s[:, 1], s[:, 2]), 1).reshape(rows, 2, 2)
            value = rot @ C @ rot.T
        full = c.new_zeros((bodies * queries, width)).index_add(0, body * queries + cand.long(), value.reshape(rows, width))
        chunks.append(full.reshape(-1))
    return torch.cat(chunks) if chunks else c.new_zeros(1)


class _Contract(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, h, R, quad, a1, second, plane, ind, start, perm, cand,
                status, spec, specifications, body, queries, bodies, use_second):
        total = sum(bodies * queries * row[3] for row in specifications)
        pool = c.new_zeros(max(total, 1))
        build('wall').wall_contract(start, perm, c, cand, h, ind, R, quad, status,
                                   spec, a1, body, queries, pool, second, plane, False)
        if use_second:
            build('wall').wall_contract(start, perm, c, cand, h, ind, R, quad, status,
                                       spec, a1, body, queries, pool, second, plane, True)
        ctx.save_for_backward(c, h, R, quad, a1, second, plane, ind, perm, cand, status)
        ctx.save_for_forward(c, h, R, quad, a1, second, plane, ind, perm, cand, status)
        ctx.meta = dict(specifications=specifications, body=body, queries=queries, bodies=bodies)
        return pool

    @staticmethod
    def expression(ctx):
        c, h, R, quad, a1, second, plane, ind, perm, cand, status = ctx.saved_tensors
        def fn(*values):
            return _expression(*values, ind=ind, perm=perm, cand=cand, status=status, **ctx.meta)
        return fn, (c, h, R, quad, a1, second, plane)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, load):
        fn, values = _Contract.expression(ctx)
        with torch.enable_grad():
            _, transpose = torch.func.vjp(fn, *values)
            gradients = transpose(load)
        return (*gradients, *([None] * 11))

    @staticmethod
    def jvp(ctx, *tangents):
        fn, values = _Contract.expression(ctx)
        tangent = tuple(torch.zeros_like(v) if t is None else t for v, t in zip(values, tangents))
        with torch.enable_grad():
            return torch.autograd.functional.jvp(fn, values, tangent)[1]


def contract(wall, item, ind, spec, specifications, a1, use_second):
    c, perm, start, cand, h = item['keep']
    second, plane = item['second'] if use_second else (c.new_zeros(1), c.new_zeros(1))
    return _Contract.apply(c, h, item['R'][0], item['quad'], a1, second, plane, ind,
                           start, perm, cand, item['qstatus'], spec, tuple(map(tuple, specifications)),
                           item['bi'], wall.N, len(wall.scene.bodies), use_second)
