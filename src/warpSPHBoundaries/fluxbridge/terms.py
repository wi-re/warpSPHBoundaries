"""Shared entry points for analytic terms over live element interactions."""

import warp as wp
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from .discs import terms as disc_terms
from .discs.terms import disc_kernel_gradient
from .math.kernel_layers import LAYERED_KERNELS
from .polygons import terms as edge_terms
from .polygons.terms import edge_kernel_gradient, edge_kernel_laplacian
from .triangles import terms as triangle_terms
from .triangles.terms import triangle_kernel_gradient, triangle_kernel_laplacian
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows
from .types.terms import Term
from .types.views import array_view

# Each discretization's evaluated requests, and the Warp launch of its
# support-domain check where a term has one.
_TERMS = {"triangles": triangle_terms.TERMS, "polygons": edge_terms.TERMS,
          "discs": disc_terms.TERMS}
_DOMAINS = {"discs": disc_terms.check_domain}


@wp.kernel(enable_backward=False)
def _largest_support(supports: wp.array(dtype=scalar_t), largest: wp.array(dtype=scalar_t)):
    wp.atomic_max(largest, 0, supports[wp.tid()])


def require_terms(groups, terms, kernel, domain, supports):
    """Reject a term request the roster's discretizations cannot evaluate.

    Call once before the first step. `groups` are the roster's placed
    `ElementGroups`, `terms` the operation's `Term` requests, `kernel` the
    case's Core `KernelFunctions`, `domain` the Core domain the terms are
    evaluated in and `supports` the support of every query row. Bodies are
    rigid and disc radii fixed; the caller keeps supports constant, so the
    decision holds for the run. Support domains are checked in Warp, one
    launch per discretization over all its elements, and their flags are
    read once here, at setup.
    """
    terms = frozenset(terms)
    if not all(isinstance(term, Term) for term in terms):
        raise TypeError("Term requests must be fluxbridge.Term members.")
    kinds = tuple(groups)
    if not terms or not kinds:
        return
    kernel = KernelFunctions(kernel)
    if kernel not in LAYERED_KERNELS:
        raise NotImplementedError(f"No analytic boundary terms for the {kernel.name} kernel.")
    for kind in kinds:
        dimension = groups[kind].dimension
        if dimension != domain.dim:
            raise NotImplementedError(f"{kind} are {dimension}D elements; the domain is {domain.dim}D.")
        missing = sorted(term.value for term in terms - _TERMS[kind])
        if missing:
            raise NotImplementedError(f"No {', '.join(missing)} integral for {kind}.")
    checked = [kind for kind in kinds if kind in _DOMAINS]
    if not checked or supports.shape[0] == 0:
        return
    device = groups[checked[0]].device
    supports = array_view(supports, scalar_t, (supports.shape[0],), "Query supports", device)
    with torchWarpStream(device):
        largest = wp.zeros(1, dtype=scalar_t, device=device)
        wp.launch(_largest_support, supports.shape[0], inputs=[supports], outputs=[largest],
                  device=device)
        flags = wp.zeros(len(checked), dtype=wp.int32, device=device)
        for slot, kind in enumerate(checked):
            _DOMAINS[kind](terms, groups[kind], largest, slot, flags)
        outside = [kind for kind, flag in zip(checked, wp.to_torch(flags).tolist()) if flag]
    if outside:
        requested = ", ".join(sorted(term.value for term in terms))
        raise NotImplementedError(f"The {requested} request is outside the evaluated domain of "
                                  f"{', '.join(outside)} at the largest query support.")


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
