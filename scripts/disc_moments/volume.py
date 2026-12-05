"""Benchmark adapter for exact unit-support disc volume moments."""
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.discs.volume import (
    FIRST_LAPLACIAN, FIRST_MASS, GRADIENT_XX, GRADIENT_YY, LAPLACIAN_TRACE,
    LAPLACIAN_XX, LAPLACIAN_YY, MORRIS, OCCUPANCY, RADIAL_SECOND, disc_volume_moment,
)
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


def measurement_kernel(name, term):
    """Bind a smoothing kernel and scalar request to one output per interaction."""
    kernel = KernelFunctions[name].value
    degree = kernel_layers(kernel).degree
    # Degrees relative to W after differentiation, normal factors and the
    # angular contraction. The centred measure already contains (1+z)/2.
    degree_gain = {OCCUPANCY: 2, FIRST_MASS: 4, MORRIS: 1,
                   GRADIENT_XX: 4, GRADIENT_YY: 4, RADIAL_SECOND: 0, FIRST_LAPLACIAN: 2,
                   LAPLACIAN_XX: 4, LAPLACIAN_YY: 4, LAPLACIAN_TRACE: 3}
    if degree < 1 or term not in degree_gain:
        raise ValueError(f"Unsupported disc volume request {name}, {term}")
    polynomial = wp.types.vector(length=degree + degree_gain[term] + 1, dtype=scalar_t)

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), output: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        output[i, 0] = disc_volume_moment(chart[i, 0],chart[i, 1],wp.static(kernel),wp.static(term),polynomial())

    return measure
