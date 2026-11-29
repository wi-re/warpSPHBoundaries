"""Closest surface contacts used by the IISPH wall pressure law."""


from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch


def computeIISPHContactPoints(state, provider, *, config=None, scheme=None):
    """Return closest contacts and a device-side coverage-failure flag."""
    if scheme is not None and hasFluxBridgeWall(scheme):
        if scheme.iisph.boundaryPressure=='self':
            return None, torch.zeros((),dtype=torch.bool,device=state.positions.device)
        from ..analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(state,config,scheme).contacts(state)
    if provider is None:
        return None, torch.zeros((), dtype=torch.bool, device=state.positions.device)
    distance, normal, hit = provider.signed_distance(state.positions)
    points = state.positions - distance.to(state.positions)[:, None] * normal.to(state.positions)
    # Keep uncovered queries finite until the batched diagnostic checkpoint.
    points = torch.where(hit[:, None], points, state.positions)
    return points, ((state.kinds == 0) & ~hit).any()
