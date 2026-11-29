"""Shared entry points for analytic terms over live element interactions."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from .triangles.terms import triangle_kernel_gradient
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows

# Discretizations and kernels with an implemented kernel-gradient integral.
KERNEL_GRADIENT = {"triangles": (KernelFunctions.Wendland2, KernelFunctions.Wendland4)}


def require_kernel_gradient(kinds, kernel, dim):
    """Reject a kernel-gradient request that has no analytic implementation."""
    kernel = KernelFunctions(kernel)
    if dim != 2:
        raise NotImplementedError("The kernel-gradient integral is implemented in 2D only.")
    missing = sorted(kind for kind in kinds if kernel not in KERNEL_GRADIENT.get(kind, ()))
    if missing:
        raise NotImplementedError(
            f"No {kernel.name} kernel-gradient integral for {', '.join(missing)}")


@wp.func
def kernel_gradient(rows: InteractionRows, particle: int, hit: ElementInteraction,
                    kernel: wp.int32) -> vec2:
    """Integral of grad_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length. Callers
    resolve support with require_kernel_gradient.
    """
    if rows.points.shape[1] == 3:
        return triangle_kernel_gradient(hit.query, rows.supports[particle], rows.points,
                                        int(hit.element), kernel)
    nan = wp.nan
    return vec2(scalar_t(nan), scalar_t(nan))
