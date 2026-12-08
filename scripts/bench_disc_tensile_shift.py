"""Time one C4 tensile-gradient evaluation per query in the cylinder wake wall band."""

from pathlib import Path

import torch
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import get_torch_precision, scalar_t

from benchmark_special_functions import time_evaluations
from warpSPHBoundaries.fluxbridge.discs.terms import disc_tensile_gradient
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def measure(positions: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    query = vec2(positions[i, 0], positions[i, 1])
    value = disc_tensile_gradient(query, scalar_t(.0625), vec2(), scalar_t(.25),
                                  wp.static(KernelFunctions.Wendland4.value))
    out[i, 0] = value[0]
    out[i, 1] = value[1]


if __name__ == '__main__':
    device = wp.get_device('cuda:0')
    sizes = [4096, 65536, 1048576]
    rng = torch.Generator(device=str(device)).manual_seed(3921)
    gaps, angles = torch.rand((2, max(sizes)), dtype=get_torch_precision(), device=str(device),
                              generator=rng)
    angles *= 2*torch.pi
    positions = (.25 + (2*gaps-1)*.0625)[:, None]*torch.stack((angles.cos(), angles.sin()), dim=1)
    folder = Path(__file__).resolve().parents[1] / 'results/cylinder-integrated-shift' / scalar_t.__name__
    folder.mkdir(parents=True, exist_ok=True)
    wp.synchronize_device(device)
    inputs = wp.from_torch(positions)
    values = torch.empty_like(positions)
    wp.launch(measure, len(positions), inputs=[inputs], outputs=[wp.from_torch(values)], device=device)
    wp.synchronize_device(device)
    radial_product = (values*positions).sum(dim=1)
    near_wall = (gaps-.5).abs() < .125
    if (not values.isfinite().all() or (radial_product > 0).any()
            or (radial_product[near_wall] >= 0).any()):
        raise ValueError("Nonfinite or outward tensile gradient in the wake wall band")
    time_evaluations(inputs, device, sizes, 7, folder, [('disc_tensile_gradient', measure, 2)])
