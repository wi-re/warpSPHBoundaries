"""Nonperiodic planar rigid frames: Torch parity and native first-order products."""
import torch
from torch.autograd import forward_ad
from torch.autograd.function import once_differentiable
from ._build import build


def rigid_frame_torch(x,center,cs,velocity,omega,acceleration,alpha):
    """Relative/local positions and rigid velocity/acceleration, each [B,N,2].

    cs is the pose owner's live (cos,sin), not recomputed per query. This is the
    existing BodyKinematics arithmetic, including the order of omega*omega*r.
    """
    r=x[None]-center[:,None]
    c,s=cs[:,0,None],cs[:,1,None]
    local=torch.stack((r[...,0]*c+r[...,1]*s,r[...,1]*c-r[...,0]*s),-1)
    J=torch.stack((-r[...,1],r[...,0]),-1)
    v=velocity[:,None]+omega[:,None,None]*J
    a=acceleration[:,None]+alpha[:,None,None]*J-omega[:,None,None]*omega[:,None,None]*r
    return r,local,v,a


def _product(threads,values,bars=(None,)*4,directions=(None,)*7,mask=0,mode=0):
    pack=lambda t:None if t is None else t.contiguous()
    return tuple(build('frame').frame_products(list(values),[pack(t) for t in bars],
        [pack(t) for t in directions],mask,mode,threads))


class _Jvp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,threads,*values):
        return _product(threads,values[:7],directions=values[7:],mode=2)
    @staticmethod
    def backward(ctx,*bars):
        raise NotImplementedError('Native rigid frames support first-order AD only')
    @staticmethod
    def jvp(ctx,*directions):
        raise NotImplementedError('Native rigid frames support first-order AD only')


class _Frame(torch.autograd.Function):
    @staticmethod
    def forward(ctx,threads,*values):
        ctx.threads=threads
        ctx.mask=sum(1<<k for k in range(7) if ctx.needs_input_grad[k+1])
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*values);ctx.save_for_forward(*values)
        return _product(threads,values)
    @staticmethod
    @once_differentiable
    def backward(ctx,*bars):
        if all(t is None for t in bars):return (None,)*8
        if any(t is not None and forward_ad.unpack_dual(t).tangent is not None
               for t in (*ctx.saved_tensors,*bars)):
            raise NotImplementedError('Native rigid frame reverse supports first-order AD only')
        return None,*_product(ctx.threads,ctx.saved_tensors,bars=bars,mask=ctx.mask,mode=1)
    @staticmethod
    def jvp(ctx,_threads,*directions):
        return _Jvp.apply(ctx.threads,*ctx.saved_tensors,*directions)


def rigid_frame(x,center,cs,velocity,omega,acceleration,alpha,*,backend='native',threads=128):
    """Seven live FP32/FP64 tensors; four fresh frame fields. No AD fallback.

    Vector components must be contiguous; outer/scalar strides are supported.
    Native implements CPU/CUDA first-order products. Surface topology and pose
    trigonometry are separate owners. Periodic frames use the existing owner.
    """
    values=(x,center,cs,velocity,omega,acceleration,alpha)
    if backend=='torch':return rigid_frame_torch(*values)
    if backend!='native':raise ValueError('rigid_frame backend must be native or torch')
    active=any((torch.is_grad_enabled() and t.requires_grad) or
               forward_ad.unpack_dual(t).tangent is not None for t in values)
    return _Frame.apply(threads,*values) if active else _product(threads,values)
