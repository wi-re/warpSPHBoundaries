"""Opt-in first-order Torch reverse AD for supplied material action inputs."""
import torch

class _MaterialAction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,batch,velocity,masses,velocity_gradient):
        b=batch.batch
        ctx.batch=batch
        # Semantic field/query inputs are fixed. Version checks detect ordinary
        # in-place changes between forward/backward; reusable output caches are
        # deliberately not saved, so multiple forwards can precede backwards.
        fixed=(b.evaluation_queries,b.h,b.pq,b.pe,b.offsets,b.owner.coefficients,b.owner.terms,b.owner.factors)
        ev=b.evaluator
        fixed+=tuple(ev.static) if hasattr(ev,'static') else (ev.facets,ev.starts,ev.scales,*ev.plan,*b.integration_plan.tensors,b.field_weights,b.field_weight_errors,b.owner.term_offsets)
        ctx.save_for_backward(velocity,masses,*((velocity_gradient,) if batch.affine else ()),*fixed)
        outputs=batch.apply_device(velocity.detach(),masses.detach(),velocity_gradient.detach() if batch.affine else None)
        return tuple(value.clone() for value in outputs)

    @staticmethod
    def backward(ctx,*loads):
        if torch.is_grad_enabled():raise NotImplementedError('Native material automatic AD supports first-order reverse derivatives only')
        saved=ctx.saved_tensors;batch=ctx.batch
        velocity,masses=saved[:2];L=saved[2] if batch.affine else None
        if batch.affine:force_bar,gradient_bar,reaction_bar,power_bar=loads
        else:force_bar,reaction_bar,power_bar=loads;gradient_bar=None
        def contiguous(value,like):return torch.zeros_like(like) if value is None else value.detach().contiguous()
        result=batch.apply_vjp_device(velocity.detach(),masses.detach(),contiguous(force_bar,batch.force),contiguous(reaction_bar,batch.reaction),contiguous(power_bar,batch.power),L.detach() if L is not None else None,gradient_bar=contiguous(gradient_bar,batch.gradient_load) if batch.affine else None)
        return None,result.velocity.clone() if ctx.needs_input_grad[1] else None,result.masses.clone() if ctx.needs_input_grad[2] else None,result.velocity_gradient.clone() if batch.affine and ctx.needs_input_grad[3] else None

def apply_autograd(batch,velocity,masses,velocity_gradient=None):
    """Reverse-AD material action; returns owned outputs, fixed material/geometry.

    Output ordering matches apply_device. No automatic derivative in geometry,
    support, material coefficients or a supplied gradient's meshless source is
    registered. CUDA backward buffers must be warmed before graph capture.
    Normal first-order reverse AD is supported; forward AD and higher orders
    deliberately reject. Unlike workspace APIs, returned outputs own storage.
    """
    if not batch.affine and velocity_gradient is not None:raise ValueError('Base resistance material does not consume a velocity gradient')
    if batch.affine and velocity_gradient is None:raise ValueError('Affine material requires a velocity gradient')
    for value in (velocity,masses,*((velocity_gradient,) if batch.affine else ())):
        if not isinstance(value,torch.Tensor):raise ValueError('Automatic material AD requires Torch tensors')
        if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:raise NotImplementedError('Native material automatic forward AD is not implemented')
    return _MaterialAction.apply(batch,velocity,masses,velocity_gradient)
