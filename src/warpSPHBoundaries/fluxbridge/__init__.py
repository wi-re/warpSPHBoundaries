"""Warp frontend for non-particle boundary discretizations."""

from .adjacency import INVALID, STALE, build_adjacency
from .elements import Discretization, ElementGroups

__all__ = ["Discretization", "ElementGroups", "build_adjacency", "STALE", "INVALID"]
