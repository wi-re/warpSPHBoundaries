"""Canonical wall-aware detector and shared symmetric matrix algebra."""
import torch
def sym2LamPinv(M, pinv=True):
    """(min |eigenvalue| [N], pseudo-inverse [N,2,2]) of 2 x 2 matrices that are symmetric to round-off, in closed form (the lower
    triangle defines the matrix; the pseudo-inverse drops eigenvalues below 2 eps max|lambda|, torch's default rtol)."""
    a, b, d = M[:, 0, 0], M[:, 1, 0], M[:, 1, 1]
    mid, disc = 0.5 * (a + d), torch.sqrt((0.5 * (a - d)) ** 2 + b * b)
    l1, l2 = mid + disc, mid - disc
    lam = torch.minimum(l1.abs(), l2.abs())
    if not pinv:
        return lam, None
    ua, ub = torch.stack([b, l1 - a], 1), torch.stack([l1 - d, b], 1)
    u = torch.where((ua * ua).sum(1, keepdim=True) >= (ub * ub).sum(1, keepdim=True), ua, ub)
    nrm = u.norm(dim=1, keepdim=True)
    ex = torch.zeros_like(u)
    ex[:, 0] = 1.0
    u = torch.where(nrm > 1e-300, u / nrm.clamp(min=1e-300), ex)
    w = torch.stack([-u[:, 1], u[:, 0]], 1)
    cut = 2.0 * torch.finfo(M.dtype).eps * torch.maximum(l1.abs(), l2.abs())
    c1 = torch.where(l1.abs() > cut, 1.0 / torch.where(l1 == 0, torch.ones_like(l1), l1), torch.zeros_like(l1))
    c2 = torch.where(l2.abs() > cut, 1.0 / torch.where(l2 == 0, torch.ones_like(l2), l2), torch.zeros_like(l2))
    L = c1[:, None, None] * u[:, :, None] * u[:, None, :] + c2[:, None, None] * w[:, :, None] * w[:, None, :]
    return lam, L

def detectFreeSurfaceAnalytic(currentState, config, schemeConfig, surfaceConfig, adjacency, returnNormals=True, wall=None):
    from .wallTerms import resolveWall
    from .fluxbridgeDevice import detectFluxBridgeSurface
    wall = resolveWall(currentState, config, schemeConfig, adjacency, wall=wall)
    if wall is None:
        raise NotImplementedError('Wall-aware detection requires canonical FluxBridge geometry')
    return detectFluxBridgeSurface(currentState, config, schemeConfig, surfaceConfig, adjacency, returnNormals, wall)
