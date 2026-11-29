"""Provider-based IISPH integrals are retired."""
def computeIISPHBoundaryIntegrals(state, provider, support, kernel):
    raise NotImplementedError('Provider-based IISPH integrals are removed; use the canonical FluxBridge pressure consumer')
