"""Compile the combined disc gradient and Laplacian diagnostic per profile."""
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.discs.factored import WIDTH, disc_flux

def measurement_kernel(name):
    """One compiled timed entry per profile, with its exact coefficient width."""
    kernel = KernelFunctions[name].value
    vector = wp.types.vector(length=WIDTH[name], dtype=scalar_t)

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        g,l = disc_flux(chart[i,0],chart[i,1],wp.static(kernel),vector(),True)
        out[i,0] = g
        out[i,1] = l

    return measure
