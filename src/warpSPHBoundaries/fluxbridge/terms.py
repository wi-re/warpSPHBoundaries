"""Shared entry points for analytic terms over live element interactions."""

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from .discs.terms import disc_kernel_gradient
from .polygons.terms import edge_kernel_gradient
from .triangles.terms import triangle_kernel_gradient
from .types.geometry import vec2
from .types.interactions import ElementInteraction, InteractionRows

# Discretizations with an implemented kernel-gradient integral.
KERNEL_GRADIENT_KINDS = ("triangles", "polygons", "discs")
# Core's kernels intended for simulation: Wendland and piecewise splines.
KERNEL_GRADIENT_KERNELS = (
    KernelFunctions.Wendland2, KernelFunctions.Wendland4, KernelFunctions.Wendland6,
    KernelFunctions.CubicSpline, KernelFunctions.QuarticSpline,
    KernelFunctions.QuinticSpline, KernelFunctions.B7,
)


def require_kernel_gradient(kinds, kernel, dim):
    """Reject a kernel-gradient request that has no analytic implementation."""
    kernel = KernelFunctions(kernel)
    if dim != 2:
        raise NotImplementedError("The kernel-gradient integral is implemented in 2D only.")
    if kernel not in KERNEL_GRADIENT_KERNELS:
        raise NotImplementedError(f"No {kernel.name} kernel-gradient integral")
    missing = sorted(kind for kind in kinds if kind not in KERNEL_GRADIENT_KINDS)
    if missing:
        raise NotImplementedError(f"No kernel-gradient integral for {', '.join(missing)}")


@wp.func
def kernel_gradient(rows: InteractionRows, particle: int, hit: ElementInteraction,
                    kernel: wp.int32) -> vec2:
    """Integral of grad_x W(x - y, h_i) over the element's solid within the support.

    `kernel` is Core's KernelFunctions value. Units are 1/length. Callers
    resolve support with require_kernel_gradient. Discs use the approved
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
