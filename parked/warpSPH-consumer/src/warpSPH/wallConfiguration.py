def hasFluxBridgeWall(scheme):
    """Use an analytic wall when a stationary or integrator-owned body declares geometry."""
    return bool(getattr(scheme, 'fluxbridgeBodies', ())) or any(
        getattr(body, 'representation', None) is not None for body in (getattr(scheme, 'rigidBodies', ()) or ()))
