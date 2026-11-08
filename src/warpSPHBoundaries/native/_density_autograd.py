"""Opt-in first-order query/support reverse AD for native solid density."""
import torch

class _Density(torch.autograd.Function):
    @staticmethod
    def forward(ctx,step,positions,supports):
        e=step.evaluator;d=e.dimension;n=step.query_count;k=1+d+d*(d+1)//2
        from warpSPHBoundaries.native.search import MAX_BYTES
        if step.array_bytes+n*(k+d+2)*positions.element_size()+8*n+4>MAX_BYTES:raise ValueError('Native density automatic AD exceeds 1 GiB workspace/snapshot budget')
        fixed=(e.data,e.low,*((e.edges,) if hasattr(e,'edges') else ()),*getattr(e,'static',()),*((step.adjacency.periods,) if hasattr(step.adjacency,'periods') else ()))
        step.update(positions.detach(),supports.detach())
        moments=step.aggregate[:k].clone();status=step.status.clone();physical_supports=step.adjacency.supports.clone()
        ctx.save_for_backward(positions,supports,moments,status,physical_supports,*fixed)
        return moments[0].clone()

    @staticmethod
    def backward(ctx,load):
        if torch.is_grad_enabled():raise NotImplementedError('Native solid density automatic AD supports first-order reverse derivatives only')
        positions,supports,moments,status,physical_supports,*_=ctx.saved_tensors
        xbar=torch.empty_like(positions);hbar=torch.empty_like(supports)
        tensors=[moments,load.detach().contiguous(),physical_supports,status,xbar,hbar]
        if positions.is_cuda:
            stream=torch.cuda.current_stream(positions.device)
            for tensor in tensors:tensor.record_stream(stream)
        from warpSPHBoundaries.native._build import build
        build('stage').solid_density_vjp(tensors)
        return None,xbar if ctx.needs_input_grad[1] else None,hbar if ctx.needs_input_grad[2] else None

def density_autograd(step,positions,supports):
    """Owned density output with first-order query/support reverse derivatives.

    Fixed solid geometry and periodicity; backward reads an owned small moment
    snapshot, never mutable workspace state. It does not rerun search/integration.
    Warm forward and backward before CUDA graph capture. Forward AD, geometry,
    higher-order and solve adjoints are separate. Invalid workspace status keeps
    the existing zero-output rule; use check() outside capture as usual.
    """
    if step.evaluator.bundle in ('density','pressure'):raise ValueError('Density automatic AD requires G and Cov channels')
    for value in (positions,supports):
        if not isinstance(value,torch.Tensor):raise ValueError('Density automatic AD requires Torch tensors')
        if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:raise NotImplementedError('Native density automatic forward AD is not implemented')
    return _Density.apply(step,positions,supports)
