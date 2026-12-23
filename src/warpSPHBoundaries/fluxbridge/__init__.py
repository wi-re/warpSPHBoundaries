"""Warp frontend for non-particle boundary discretizations."""

from .adjacency import INVALID, STALE, BoundaryAdjacency, ElementAdjacency, build_adjacency
from .elements import Discretization, ElementGroups
from .interactions import InteractionRows, InteractionRows1D, element_interaction, evaluate, interaction_count
from .contact import (BodyContact, SurfaceContact, body_contact, body_surface_contact,
                      element_contact_offset, require_surface_contact)
from .reflection import (ImageGeometry, ReflectedImage, image_count, image_geometry, reflect_image,
                         reflection_search_support, validate_reflection)
from .terms import (affine_laplacian, cover_vector, sector_area, kernel_affine_trace, kernel_first_moment, kernel_gradient, kernel_laplacian, kernel_occupancy,
                    interval_moments, interval_occupancy, interval_support_integrals, kernel_tensile_gradient, laplacian_first_moment, morris_weight, projected_affine,
                    require_terms, support_integrals)
from .types.terms import Term

__all__ = [
    "BoundaryAdjacency", "Discretization", "ElementAdjacency", "ElementGroups",
    "build_adjacency", "evaluate",
    "InteractionRows", "InteractionRows1D", "element_interaction", "interaction_count", "STALE", "INVALID",
    "BodyContact", "body_contact", "element_contact_offset",
    "SurfaceContact", "body_surface_contact", "require_surface_contact",
    "ImageGeometry", "ReflectedImage", "image_count", "image_geometry", "reflect_image",
    "reflection_search_support", "validate_reflection",
    "Term", "cover_vector", "sector_area", "kernel_affine_trace", "kernel_first_moment", "kernel_gradient", "kernel_laplacian",
    "affine_laplacian", "kernel_occupancy", "kernel_tensile_gradient", "laplacian_first_moment", "morris_weight",
    "interval_moments", "interval_occupancy", "interval_support_integrals",
    "projected_affine", "require_terms", "support_integrals",
]
