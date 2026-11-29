"""Warp frontend for non-particle boundary discretizations."""

from .adjacency import INVALID, STALE, build_adjacency
from .elements import Discretization, ElementGroups
from .interactions import InteractionRows, element_interaction, evaluate, interaction_count

__all__ = [
    "Discretization", "ElementGroups", "build_adjacency", "evaluate",
    "InteractionRows", "element_interaction", "interaction_count", "STALE", "INVALID",
]
