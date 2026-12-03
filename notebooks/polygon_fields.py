"""Notebook-only closed-contour diagnostics, imported after Core precision is selected."""
import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.edges.angular_moments import hessian_component_flux, viscosity_flux
from warpSPHBoundaries.fluxbridge.edges.affine_trace import affine_gradient_flux
from warpSPHBoundaries.fluxbridge.edges.spatial_moments import first_mass_flux
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval, segment_kernel_flux
from warpSPHBoundaries.fluxbridge.edges.laplacian import (
    laplacian_flux, laplacian_moment, quadratic_laplacian_component_flux, quadratic_laplacian_trace_flux,
)
from warpSPHBoundaries.fluxbridge.edges.occupancy import occupancy_edge_chart, occupancy_interval, signed_chord_angle
from warpSPHBoundaries.fluxbridge.edges.surface_moments import cutoff_tangent
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def contour(vertices: wp.array(dtype=vec2), xs: wp.array(dtype=scalar_t), ys: wp.array(dtype=scalar_t),
            kernel: int, term: int, component: int, out: wp.array2d(dtype=scalar_t)):
    j, i = wp.tid()
    q = vec2(xs[i], ys[j])
    one = scalar_t(1)
    total = scalar_t(0)
    deficit = scalar_t(0)
    winding = int(0)
    boundary = bool(False)
    angle = scalar_t(0)
    # Symmetric tensor component order xx, xy, yy.
    row = component // 2
    col = (component + 1) // 2
    occupancy_weight = int(0)
    if term == 0 or (term == 7 and row == col):
        occupancy_weight = 1
    elif term == 8 and row == col:
        occupancy_weight = 2
    elif term == 5:
        occupancy_weight = 4
    for edge in range(vertices.shape[0]):
        a = vertices[edge]
        b = vertices[(edge + 1) % vertices.shape[0]]
        d, lo, hi = occupancy_edge_chart(q, a, b, one)
        if occupancy_weight != 0:
            deficit += occupancy_interval(d, lo, hi, kernel)
            angle += signed_chord_angle(d, lo, hi)
            if d == scalar_t(0) and lo <= scalar_t(0) and hi >= scalar_t(0):
                boundary = True
            if a[1] <= q[1] and q[1] < b[1] and d > scalar_t(0):
                winding += 1
            elif b[1] <= q[1] and q[1] < a[1] and d < scalar_t(0):
                winding -= 1
        if term == 5:
            total += quadratic_laplacian_trace_flux(d, lo, hi, kernel)
        elif term == 1:
            total -= segment_kernel_flux(q, a, b, one, kernel)[component]
        elif term == 2:
            total += laplacian_flux(d, lo, hi, kernel)
        elif term != 0:
            tangent = wp.normalize(b-a)
            normal = vec2(tangent[1], -tangent[0])
            if term == 3:
                mt = laplacian_moment(d, lo, hi, kernel, 1, 0)
                mn = laplacian_moment(d, lo, hi, kernel, 0, 1)
                # Integral of the radial unit vector over the occupied directions.
                # An edge through the query supplies -2n, each endpoint supplies -n.
                if d == scalar_t(0) and lo <= scalar_t(0) and hi >= scalar_t(0):
                    rays = int(lo < scalar_t(0)) + int(hi > scalar_t(0))
                    mn -= scalar_t(rays) * kernel_interval(scalar_t(0), scalar_t(0), one, kernel)
                total += tangent[component]*mt + normal[component]*mn
            elif term == 4:
                mt = -d * cutoff_tangent(d, lo, hi, kernel)
                mn = d * laplacian_flux(d, lo, hi, kernel) - kernel_interval(d*d, lo, hi, kernel)
                total += tangent[component]*mt + normal[component]*mn
            elif term == 6:
                total += normal[component]*first_mass_flux(d, lo, hi, kernel)
            elif term == 7:
                total += affine_gradient_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 8:
                total += quadratic_laplacian_component_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 9:
                total += hessian_component_flux(d, lo, hi, kernel, tangent, normal, row, col)
            elif term == 10 or term == 11:
                total += viscosity_flux(d, lo, hi, kernel, term == 10, tangent, normal, row, col)
    total *= eval_C_d(2, kernel)
    if occupancy_weight != 0:
        fraction = scalar_t(winding)
        if boundary:
            fraction = angle / (scalar_t(2)*wp.atan2(scalar_t(0), scalar_t(-1)))
        total += scalar_t(occupancy_weight)*(fraction - deficit)
    out[j, i] = total


def evaluate(vertices, xs, ys, kernel, term, component, device):
    dtype = np.float32 if scalar_t is wp.float32 else np.float64
    with wp.ScopedDevice(device):
        args = [wp.array(vertices.astype(dtype), dtype=vec2),
                wp.array(xs.astype(dtype), dtype=scalar_t), wp.array(ys.astype(dtype), dtype=scalar_t),
                KernelFunctions[kernel].value, term, component]
        out = wp.empty((len(ys), len(xs)), dtype=scalar_t)
        wp.launch(contour, out.shape, inputs=args, outputs=[out])
        return out.numpy()
