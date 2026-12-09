"""Read-only pressure traction on a straight face or a circle, per unit depth.

Fit pressure at each panel midpoint with warpSPH's linear fluid-field probe.
Integrate that local affine field exactly over the panel, including its first
moment about the body centre. The returned load acts on the solid. A failed
fit invalidates the load; a missing pressure sample is never a dry panel.
"""
import math

import torch
from warpSPH.modules.liu import interpolateLiuLiu
from warpSPHCore import OperationDirection


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def plane(points, state, config, pressure):
    value, slope, _, _, _, valid = interpolateLiuLiu(
        points.contiguous(), state, pressure.contiguous(), config,
        direction=OperationDirection.FluidToFluid, syncFree=True)
    return value, slope, valid


def straight_faces(starts, ends, centre, panels, state, config, pressure):
    """Oriented edges with the solid on the left, all using the same panel count."""
    edge = ends - starts
    length = edge.norm(dim=1)
    tangent = edge / length[:, None]
    normal = torch.stack((tangent[:, 1], -tangent[:, 0]), dim=1)
    u = (torch.arange(panels, device=edge.device, dtype=edge.dtype) + .5) / panels
    mid = starts[:, None] + u[None, :, None] * edge[:, None]
    p, g, valid = plane(mid.reshape(-1, 2), state, config, pressure)
    dl = length[:, None] / panels
    force = -(dl * p.view_as(mid[..., 0]))[..., None] * normal[:, None]
    # Integral of (r_mid + s*t) x (-n) (p_mid + s*t.grad p) ds.
    dp = (g.view_as(mid) * tangent[:, None]).sum(-1)
    torque = cross(mid - centre, force) - dl**3 / 12 * dp * cross(tangent, normal)[:, None]
    loads = torch.cat((force.sum(1), torque.sum(1)[:, None]), dim=1)
    invalid = (~valid.reshape(mid.shape[:2])).sum(dim=1)
    return loads.masked_fill(invalid[:, None] != 0, torch.nan), invalid


def disc(centre, radius, panels, state, config, pressure):
    """Exact circular arcs, including the slope within each arc. Normal traction gives zero torque."""
    half = math.pi / panels
    angle = (torch.arange(panels, device=centre.device, dtype=centre.dtype) + .5) * (2 * half)
    normal = torch.stack((angle.cos(), angle.sin()), dim=1)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), dim=1)
    p, g, valid = plane(centre + radius * normal, state, config, pressure)
    s = 2 * math.sin(half)
    radial = s*p + radius * (half + math.sin(2*half)/2 - s) * (g * normal).sum(1)
    transverse = radius * (half - math.sin(2*half)/2) * (g * tangent).sum(1)
    force = -radius * (normal * radial[:, None] + tangent * transverse[:, None]).sum(0)
    return force.masked_fill(~valid.all(), torch.nan), (~valid).sum()
