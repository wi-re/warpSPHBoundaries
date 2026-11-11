"""First-order products of the native edge evaluator on selected branches.

The C++/CUDA evaluator carries seven local analytic geometry seeds through the
same rational/Chebyshev formulas. Discrete pair IDs and channel-plan constants
have no derivative. No numerical differencing or Warp execution is used.
"""
import torch
from ._build import build


def live(*values):
    return any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
               for t in values)


def _indices(q, e, edges):
    # Public eager validation and FixedTopology guarantee valid active IDs.
    active = e >= 0
    safe_q = torch.where(active, q, 0)
    ends = edges[e.clamp_min(0)]
    return active, safe_q, ends


class _Edge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, vertices, q, e, edges, plan):
        op = build()
        out = op.edge_channels(q, e, x, h, vertices, edges, plan.arrays,
                               bool(plan.stable), plan.panels)
        jac = op.edge_jacobian(q, e, x, h, vertices, edges, plan.arrays,
                               bool(plan.stable), plan.panels)
        ctx.save_for_backward(jac, q, e, edges)
        ctx.save_for_forward(jac, q, e, edges)
        ctx.shapes = (x.shape, h.shape, vertices.shape)
        ctx.has_geometry = bool(len(x) and len(vertices) and len(edges))
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, load):
        jac, q, e, edges = ctx.saved_tensors
        xgrad, hgrad, vgrad = [load.new_zeros(shape) for shape in ctx.shapes]
        if q.numel() and ctx.has_geometry:
            active, qi, ends = _indices(q, e, edges)
            local = (jac * load[:, :, None]).sum(1) * active[:, None]
            xgrad.index_add_(0, qi, local[:, :2])
            hgrad.index_add_(0, qi, local[:, 2])
            vgrad.index_add_(0, ends[:, 0], local[:, 3:5])
            vgrad.index_add_(0, ends[:, 1], local[:, 5:7])
        return xgrad, hgrad, vgrad, None, None, None, None

    @staticmethod
    def jvp(ctx, dx, dh, dv, *_):
        jac, q, e, edges = ctx.saved_tensors
        if not q.numel() or not ctx.has_geometry:
            return jac.new_zeros((q.numel(), jac.shape[1]))
        active, qi, ends = _indices(q, e, edges)
        dx = jac.new_zeros(ctx.shapes[0]) if dx is None else dx
        dh = jac.new_zeros(ctx.shapes[1]) if dh is None else dh
        dv = jac.new_zeros(ctx.shapes[2]) if dv is None else dv
        local = torch.cat((dx[qi], dh[qi, None], dv[ends[:, 0]], dv[ends[:, 1]]), 1)
        return (jac * local[:, None, :]).sum(2) * active[:, None]


def evaluate(q, e, x, h, vertices, edges, plan):
    if live(x, h, vertices):
        if x.dtype == torch.float32 and not plan.stable:
            raise NotImplementedError('Raw FP32 monomial edge derivatives are unqualified; select a stable FP32 plan or matched FP64 control')
        return _Edge.apply(x, h, vertices, q, e, edges, plan)
    return build().edge_channels(q, e, x, h, vertices, edges, plan.arrays,
                                 bool(plan.stable), plan.panels)


class _FusedEdge(_Edge):
    @staticmethod
    def forward(ctx, x, h, vertices, q, e, edges, plan):
        op = build('fused_edge')
        # The dual arithmetic is kept separate from the declared primal path.
        out, _ = op.fused_edge(q,e,x,h,vertices,edges,plan.arrays,False,plan.quadrature_size)
        _, jac = op.fused_edge(q,e,x,h,vertices,edges,plan.arrays,True,plan.quadrature_size)
        ctx.save_for_backward(jac,q,e,edges)
        ctx.save_for_forward(jac,q,e,edges)
        ctx.shapes = (x.shape,h.shape,vertices.shape)
        ctx.has_geometry = bool(len(x) and len(vertices) and len(edges))
        return out


def evaluate_fused(q,e,x,h,vertices,edges,plan):
    if live(x,h,vertices):
        if plan.raw_fp32:
            raise NotImplementedError('Raw FP32 monomial edge derivatives are unqualified; select a stable FP32 plan or matched FP64 control')
        return _FusedEdge.apply(x,h,vertices,q,e,edges,plan)
    return build('fused_edge').fused_edge(q,e,x,h,vertices,edges,plan.arrays,False,plan.quadrature_size)[0]
