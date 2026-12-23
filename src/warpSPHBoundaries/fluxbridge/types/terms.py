"""Typed term requests (docs/discretization-interface.md#term-requests-plan-step-11)."""

from enum import Enum


class Term(Enum):
    """An analytic operation request, named by its Warp entry point.

    Members exist for contractions with an evaluator behind the shared entry
    point; each discretization declares the members it evaluates.
    """

    cover_vector = "integral unit(x-y) dA"
    sector_area = "solid area inside a support sector"
    kernel_gradient = "G"
    kernel_tensile_gradient = "integral (W/W(0))^4 grad W"
    kernel_laplacian = "L_0"
    morris_weight = "I_0[K_1]"
    affine_gradient_trace = "C - λI"
    kernel_first_moment = "m_1"
    laplacian_first_moment = "L_j"
    projected_affine = "affine projected viscosity"
    kernel_occupancy = "λ"
    CRK_MOMENTS = "CRK value moments and spatial derivatives"
    reflected_image = "reflected image geometry"
