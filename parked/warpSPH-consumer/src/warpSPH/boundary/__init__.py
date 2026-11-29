"""Boundary configuration checks; integral execution is owned by FluxBridge."""
from .provider import rejectLegacyProvider, validateBoundaryRepresentations
__all__ = ['rejectLegacyProvider', 'validateBoundaryRepresentations']
