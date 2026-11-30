"""Particle-to-element CSR construction and validity."""

from .boundary import BoundaryAdjacency
from .build import build_adjacency
from .wp_validity import INVALID, STALE
from ..types.adjacency import ElementAdjacency

__all__ = ["BoundaryAdjacency", "ElementAdjacency", "build_adjacency", "INVALID", "STALE"]
