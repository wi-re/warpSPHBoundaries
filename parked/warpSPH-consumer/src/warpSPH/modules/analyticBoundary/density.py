"""Selected-type canonical solid contribution to summation density."""
from warpSPH.wallConfiguration import hasFluxBridgeWall

import torch
from ...boundary.provider import rejectLegacyProvider

def computeWallDensity(state, config, schemeConfig, *, representation='auto', massDensity=1.0, support=None):
    rejectLegacyProvider(schemeConfig)
    if hasFluxBridgeWall(schemeConfig):
        if representation == 'particles':
            raise ValueError('FluxBridge geometry cannot be replaced by absent wall particles')
        from .fluxbridgeDevice import resolveFluxBridgeWall
        return resolveFluxBridgeWall(state, config, schemeConfig).density(massDensity)
    if representation in ('auto', 'particles'):
        return torch.zeros_like(state.masses)
    raise NotImplementedError('Analytic density requires explicitly configured FluxBridge geometry; the legacy provider is removed')
