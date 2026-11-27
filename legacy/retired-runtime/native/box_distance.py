"""First-order native FP32 distances/normals for nonperiodic box scenes.

The legacy Scene evaluator remains the FP64 reference and serves representations
outside this bounded contract. No moment/table precision restriction is changed.
"""
import torch
from torch.autograd.function import once_differentiable
from ._build import build

_CONSTANTS = {}


def _constant(value, device, dtype):
    key = (value, str(device), dtype)
    result = _CONSTANTS.get(key)
    if result is None:
        result = torch.tensor(value, device=device, dtype=dtype)
        _CONSTANTS[key] = result
    return result


class _BoxDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, geometry, outside):
        output, jacobian, selected = build('box_distance').box_distance(points, geometry, outside, True)
        ctx.save_for_backward(jacobian, selected)
        ctx.save_for_forward(jacobian, selected)
        ctx.boxes = len(geometry)
        ctx.mark_non_differentiable(selected)
        return output, selected

    @staticmethod
    @once_differentiable
    def backward(ctx, bar, ignored):
        jacobian, selected = ctx.saved_tensors
        if bar is None:
            return None, None, None
        terms = (bar[:, :, None] * jacobian).sum(1)
        # One selected representation per query; fixed-order reductions avoid
        # atomic body/shape accumulation and carry all geometry controls.
        geometry = torch.stack([(terms[:, 2:] * (selected == k)[:, None]).sum(0)
                                for k in range(ctx.boxes)]) if ctx.boxes else terms.new_zeros((0, 8))
        return terms[:, :2], geometry, None

    @staticmethod
    def jvp(ctx, dpoints, dgeometry, ignored):
        jacobian, selected = ctx.saved_tensors
        terms = torch.zeros_like(jacobian[:, 0, :])
        if dpoints is not None:
            terms[:, :2] = dpoints
        if dgeometry is not None and ctx.boxes:
            terms[:, 2:] = dgeometry[selected.clamp_min(0)] * (selected >= 0)[:, None]
        return (jacobian * terms[:, None, :]).sum(2), None


def supported(scene, body=None):
    from ..scene.scene import BoxRep
    return all(b.periodic is None and all(isinstance(r, BoxRep) for r in b.reps)
               for bi, b in enumerate(scene.bodies) if body is None or bi == body)


def signed_distance(scene, points, body=None, *, want_body=False):
    """FP32 box geometry; nearest-body ties select the first representation.

    Query, center, rotation/captured cos-sin and lo/hi controls stay attached.
    First order only. Fixed box membership/face/threshold branches are discrete.
    """
    if points.dtype != torch.float32 or not supported(scene, body):
        raise NotImplementedError('Native FP32 box distance requires nonperiodic BoxRep bodies')
    points = points.to(scene.device).contiguous()
    geometry, outside, body_indices = [], [], []
    def real(value):
        return value.to(device=points.device, dtype=points.dtype) if isinstance(value, torch.Tensor) else _constant(value, points.device, points.dtype)
    for bi, b in enumerate(scene.bodies):
        if body is not None and bi != body:
            continue
        captured = getattr(b, '_cs', None)
        if captured is None:
            angle = real(b.angle)
            c, s = angle.cos(), angle.sin()
        else:
            c, s = (real(v) for v in captured)
        center = real(b.center)
        for rep in b.reps:
            geometry.append(torch.cat((center, torch.stack((c, s)), real(rep.lo), real(rep.hi))))
            outside.append(rep.solid == 'outside')
            body_indices.append(bi)
    geometry = torch.stack(geometry).contiguous() if geometry else points.new_empty((0, 8))
    flags = _constant(tuple(outside), points.device, torch.bool)
    differentiating = any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
                          for t in (points, geometry))
    if differentiating:
        result, selected = _BoxDistance.apply(points, geometry, flags)
    else:
        result, _, selected = build('box_distance').box_distance(points, geometry, flags, False)
    covered = torch.full((len(points),), bool(outside), device=points.device, dtype=torch.bool)
    if want_body:
        ids = _constant(tuple(body_indices), points.device, torch.long)
        index = torch.where(selected >= 0, ids[selected.clamp_min(0)], -1) if body_indices else selected
        return result[:, 0], result[:, 1:], covered, index
    return result[:, 0], result[:, 1:], covered
