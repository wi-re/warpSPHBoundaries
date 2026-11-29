"""Solver contractions for canonical FluxBridge walls only."""
from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch
from warpSPHCore import KernelFunctions
XI = {KernelFunctions.Wendland2: 2.8213846683502197, KernelFunctions.Wendland4: 3.56734561920166}
from ...boundary.provider import rejectLegacyProvider

def _wall(wall):
    from .fluxbridgeDevice import FluxBridgeWall
    if not isinstance(wall, FluxBridgeWall):
        raise NotImplementedError('Retired wall aggregate execution is removed; expected FluxBridgeWall')
    return wall

def resolveWall(state, config, schemeConfig, adjacency, wall=None, *, profiles=()):
    rejectLegacyProvider(schemeConfig)
    if wall is False:
        return None
    if wall is not None:
        return _wall(wall)
    if hasFluxBridgeWall(schemeConfig):
        from .fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(state, config, schemeConfig)
    return None

def updateWall(state, config, schemeConfig, **requests):
    """Explicitly evaluate the analytic wall for a new particle state, or None.

    Solvers call this where a stage fixes its particle positions and supports;
    later uses for the same state take resolveWall.
    """
    rejectLegacyProvider(schemeConfig)
    if hasFluxBridgeWall(schemeConfig):
        from .fluxbridgeDevice import updateFluxBridgeWall
        return updateFluxBridgeWall(state, config, schemeConfig, **requests)
    return None

def wallDensity(wall):
    return _wall(wall).density(1.0)

def wallContinuity(wall, rho, v):
    return _wall(wall).continuity(rho, v)

def wallPressureAcceleration(wall, P, switch, rho, wallMass=1.0, h=1.0, clamp=True, perBody=False):
    return _wall(wall).pressure(P, switch, rho, clamp=clamp, perBody=perBody)
