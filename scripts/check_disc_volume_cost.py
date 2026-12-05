"""Isolate polynomial width and runtime selectors on the same B7 occupancy batch."""
import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from check_disc_moments import GAPS, RADII, ROOT, measure_fields
from disc_moments.volume import measurement_kernel
from warpSPHBoundaries.fluxbridge.discs.volume import OCCUPANCY, disc_volume_moment


def occupancy_control(width, runtime_kernel, runtime_term, unroll_limit=None):
    # Width nine is sufficient for B7 occupancy. Every timing row below uses that request.
    coefficients = wp.types.vector(length=width, dtype=scalar_t)

    options = {"max_unroll": unroll_limit} if unroll_limit else None

    @wp.kernel(enable_backward=False, module="unique", module_options=options,
               name="measure_unrolled" if unroll_limit else None)
    def measure(chart: wp.array2d(dtype=scalar_t), term: int, output: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        kernel = wp.static(KernelFunctions.B7.value)
        if wp.static(runtime_kernel):
            kernel = int(chart[i, 2])
        request = int(0)
        if wp.static(runtime_term):
            request = term
        output[i, 0] = disc_volume_moment(chart[i, 0], chart[i, 1], kernel, request, coefficients())

    return measure


if __name__ == "__main__":
    folder = ROOT / "results/disc-inventory/term-specialization/controls"
    controls = []
    for width, kernel, term in ((9, False, False), (16, False, False), (17, False, False),
                                (17, True, False), (17, False, True), (9, True, True), (16, True, True), (17, True, True)):
        label = f"width-{width}-kernel-{'runtime' if kernel else 'fixed'}-term-{'runtime' if term else 'fixed'}"
        controls.append((label, occupancy_control(width, kernel, term)))
    controls.append(("width-17-unrolled", occupancy_control(17, True, True, unroll_limit=17)))
    for label, entry in controls:
        measure_fields("cuda:0", folder / label, ["B7"], entry, label,
                       [4096, 65536, 1048576], 5, width=1, extra_inputs=(0,))

    measure_fields("cuda:0", folder / "specialized", ["B7"], measurement_kernel("B7", OCCUPANCY),
                   "specialized", [4096, 65536, 1048576], 5, width=1)

    path = f"cuda-0/{scalar_t.__name__}/B7.npz"
    with np.load(folder/"specialized"/path) as run:
        revised = run["fields"]
        valid = RADII[:, None] + GAPS >= 0
        if not np.isfinite(revised[valid]).all() or not np.any((revised[valid] > 0) & (revised[valid] < 1)):
            raise ValueError("Specialized occupancy has nonfinite values or no partial-lens signal")
    for run_path in sorted(folder.glob("width-*/"+path)):
        with np.load(run_path) as run:
            grid = run["fields"]
            if not np.array_equal(np.isfinite(grid[:,:,0]), valid):
                raise ValueError(f"Nonfinite mask differs in {run_path}")
            print(f"{run_path.relative_to(folder).parts[0]}: max absolute occupancy change "
                  f"{np.max(abs(grid[valid]-revised[valid])):.6g}")
