"""Live canonical wall values at a solver stage; no provider fallback."""
import warp as wp

from .wallTerms import resolveWall

def evaluateStageWall(currentState, config, schemeConfig, adjacency):
    return resolveWall(currentState, config, schemeConfig, adjacency)

def wallPressureViscousAcceleration(wall, schemeConfig, dvdt_diss, currentState):
    if wall is not None and getattr(schemeConfig, 'wallPressureViscous', False):
        raise NotImplementedError('Viscous wall-pressure continuation is not connected to FluxBridge')
    return None

def bookWallLoads(wall, currentState, schemeConfig, wallViscosityParts):
    from ...boundary.provider import rejectLegacyProvider
    rejectLegacyProvider(schemeConfig)
    if wall is None:
        return
    if getattr(wall, 'rigid_bodies', ()):
        return
    if getattr(schemeConfig, 'analyticWallLoads', False):
        raise NotImplementedError('Solver body-load assembly is not connected to FluxBridge')
    obstacle = getattr(schemeConfig, '_measureFluxBridgeObstacleLoad', False)
    if obstacle or getattr(schemeConfig, '_measureFluxBridgePlateLoad', False):
        from ._plate_load import PlateLoad

        if wallViscosityParts is None:
            raise RuntimeError('Fixed wall reaction requires the applied wall viscosity')
        result = '_fluxbridgeObstacleLoad' if obstacle else '_fluxbridgePlateLoad'
        load = getattr(schemeConfig, result, None)
        if load is None or load.source is not wall:
            load = PlateLoad(wall, dimensions=2 if obstacle else 1)
            setattr(schemeConfig, result, load)
        viscosity = wallViscosityParts[0] if len(wallViscosityParts) == 1 else wallViscosityParts.sum(dim=0)
        load.update(currentState, wall.outputs['pressure'], wp.from_torch(viscosity, requires_grad=False))
