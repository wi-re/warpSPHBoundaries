"""Warp frontend for non-particle boundary discretizations."""

from .adjacency import INVALID, STALE, BoundaryAdjacency, ElementAdjacency, build_adjacency
from .elements import Discretization, ElementGroups
from .interactions import InteractionRows, element_interaction, evaluate, interaction_count
from .terms import kernel_gradient, kernel_laplacian, require_term_domains, require_terms
from .types.terms import Term

__all__ = [
    "BoundaryAdjacency", "Discretization", "ElementAdjacency", "ElementGroups",
    "build_adjacency", "evaluate",
    "InteractionRows", "element_interaction", "interaction_count", "STALE", "INVALID",
    "Term", "kernel_gradient", "kernel_laplacian", "require_term_domains", "require_terms",
]
