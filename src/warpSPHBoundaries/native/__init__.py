"""Opt-in C++/CUDA boundary kernels; independent of Warp execution/imports.

The initial API covers 2D edge-local channels, not complete scene providers.
"""
from .edge import EdgePlan, edge_channels, indicator_vector
__all__ = ['EdgePlan', 'edge_channels', 'indicator_vector']
