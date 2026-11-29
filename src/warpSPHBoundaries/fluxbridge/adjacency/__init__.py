"""Particle-to-element CSR construction and validity."""

from .build import ElementAdjacency, build_adjacency
from .wp_validity import INVALID, STALE

__all__ = ["ElementAdjacency", "build_adjacency", "INVALID", "STALE"]
