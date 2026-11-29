"""Reject retired boundary providers; canonical walls use typed FluxBridge inputs."""

def rejectLegacyProvider(schemeConfig):
    if getattr(schemeConfig, 'boundaryProvider', None) is not None:
        raise NotImplementedError('The legacy analytic boundary provider is removed; use canonical FluxBridge geometry. Unsupported wall configurations do not fall back.')

def validateBoundaryRepresentations(regions):
    if any(getattr(r, 'representation', None) is not None for r in regions):
        raise NotImplementedError('Scene boundary-provider execution is removed; use an explicitly supported FluxBridge wall configuration or particle boundaries.')
