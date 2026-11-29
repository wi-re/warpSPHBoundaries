"""Canonical wall viscosity; no legacy provider or numerical table fallback."""
from warpSPH.wallConfiguration import hasFluxBridgeWall

from ...boundary.provider import rejectLegacyProvider
def mirrorViscousAcceleration(velocity, wallVelocity, normal, laplacian, *,
                             viscosity, wallVolume, density, freeSlip, approachOnly=False, coefficient=None):
    """The shared local mirror closure for a solid Laplacian integral."""
    relative = velocity - wallVelocity
    if freeSlip:
        speed = (relative * normal).sum(-1, keepdim=True)
        if approachOnly:
            speed = speed.clamp_max(0)
        relative = speed * normal
    if coefficient is None:
        coefficient = -2 * viscosity * wallVolume
    return (coefficient * laplacian / density)[:, None] * relative

def computeWallViscosity(state, config, schemeConfig, wall=None, *, perBody=False, approachOnly=None, support=None, returnParts=False):
    rejectLegacyProvider(schemeConfig)
    if not hasFluxBridgeWall(schemeConfig):
        raise NotImplementedError('Wall viscosity requires canonical FluxBridge geometry')
    from .fluxbridgeDevice import resolveFluxBridgeWall
    from .wallTerms import _wall
    wall = resolveFluxBridgeWall(state, config, schemeConfig) if wall is None else _wall(wall)
    if approachOnly is None:
        approachOnly = schemeConfig.diffusionParams.approachOnly
    return wall.viscosity(state, approachOnly, perBody=perBody, returnParts=returnParts)
