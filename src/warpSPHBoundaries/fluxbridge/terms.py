"""Shared entry points for analytic terms over live element interactions."""

import torch
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from .discs import terms as disc_terms
from .discs.terms import disc_kernel_gradient
from .math.kernel_layers import LAYERED_KERNELS
from .polygons import terms as edge_terms
from .polygons.terms import edge_kernel_gradient, edge_kernel_laplacian
from .triangles import terms as triangle_terms
from .triangles.terms import triangle_kernel_gradient, triangle_kernel_laplacian
from .types.elements import _ELEMENT_LAYOUTS
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows
from .types.terms import Term
from .types.views import array_view

# Each discretization's evaluated requests, and the device check of its
# support domain where a term has one.
_TERMS = {"triangles": triangle_terms.TERMS, "polygons": edge_terms.TERMS,
          "discs": disc_terms.TERMS}
_DOMAINS = {"discs": disc_terms.outside_domain}


def require_terms(bodies, terms, kernel, dim, supports):
    """Reject a term request the roster's discretizations cannot evaluate.

    Call once before the first step. `bodies` is the rigid-body roster,
    `terms` the operation's `Term` requests, `kernel` the case's Core
    `KernelFunctions`, `dim` the Core domain's dimension and `supports` the
    support of every query row. Bodies are rigid and disc radii fixed; the
    caller keeps supports constant, so the decision holds for the run. A
    discretization with a support domain is decided on the device and read
    once here, at setup.
    """
    terms = frozenset(terms)
    if not all(isinstance(term, Term) for term in terms):
        raise TypeError("Term requests must be fluxbridge.Term members.")
    entries = {}
    for row, body in enumerate(bodies):
        descriptor = body.discretization
        if descriptor is not None and descriptor.points.shape[0]:
            entries.setdefault(descriptor.kind, []).append((row, descriptor))
    if not terms or not entries:
        return
    kernel = KernelFunctions(kernel)
    if kernel not in LAYERED_KERNELS:
        raise NotImplementedError(f"No analytic boundary terms for the {kernel.name} kernel.")
    for kind in entries:
        element_dim = _ELEMENT_LAYOUTS[kind][1]
        if element_dim != dim:
            raise NotImplementedError(f"{kind} are {element_dim}D elements; the domain is {dim}D.")
        missing = sorted(term.value for term in terms - _TERMS[kind])
        if missing:
            raise NotImplementedError(f"No {', '.join(missing)} integral for {kind}.")
    checked = [(kind, row, descriptor) for kind, rows in entries.items() if kind in _DOMAINS
               for row, descriptor in rows]
    if not checked or supports.shape[0] == 0:
        return
    device = checked[0][2].points.device
    largest = wp.to_torch(array_view(supports, scalar_t, (supports.shape[0],), "Query supports",
                                     device)).amax()
    flags = torch.stack([_DOMAINS[kind](terms, descriptor.radii, largest)
                         for kind, _, descriptor in checked]).tolist()
    outside = [f"{kind} of body {row}" for (kind, row, _), flag in zip(checked, flags) if flag]
    if outside:
        requested = ", ".join(sorted(term.value for term in terms))
        raise NotImplementedError(f"The {requested} request is outside the evaluated domain at the "
                                  f"largest query support for: {'; '.join(outside)}.")


@wp.func
def kernel_gradient(rows: InteractionRows, particle: int, hit: ElementInteraction,
                    kernel: wp.int32) -> vec2:
    """Integral of grad_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length. Callers
    resolve support with require_terms. Discs use the approved
    tube-map expansion and return NaN below radius 2 h (discs/terms.py).
    """
    if rows.points.shape[1] == 3:
        return triangle_kernel_gradient(hit.query, rows.supports[particle], rows.points,
                                        int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_kernel_gradient(hit.query, rows.supports[particle], rows.points,
                                    int(hit.element), kernel)
    if rows.points.shape[1] == 1:
        element = int(hit.element)
        return disc_kernel_gradient(hit.query, rows.supports[particle], rows.points[element, 0],
                                    rows.radii[element], kernel)
    nan = wp.nan
    return vec2(scalar_t(nan), scalar_t(nan))


@wp.func
def kernel_laplacian(rows: InteractionRows, particle: int, hit: ElementInteraction,
                     kernel: wp.int32) -> scalar_t:
    """Integral of Delta_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length^2. Callers
    resolve support with require_terms, which rejects discs.
    """
    if rows.points.shape[1] == 3:
        return triangle_kernel_laplacian(hit.query, rows.supports[particle], rows.points,
                                         int(hit.element), kernel)
    if rows.points.shape[1] == 2:
        return edge_kernel_laplacian(hit.query, rows.supports[particle], rows.points,
                                     int(hit.element), kernel)
    return scalar_t(wp.nan)
