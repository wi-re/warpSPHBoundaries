"""Measure one scalar per query against a finite solid cylinder on its axis."""
import argparse
import csv

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_cylinder_axis import KERNELS
from check_straight_moments import ROOT
from straight_moments.edge_resources import capture
from cylinder_moments.capped_axis import capped_axis_gradient_z, capped_axis_occupancy

OUT = ROOT / "results/capped-cylinder"
RADII = np.arange(41) / 32
POSITIONS = np.arange(-104, 105) / 64
HALF_LENGTH = 5/8


@wp.kernel(enable_backward=False)
def occupancy(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_axis_occupancy(inputs[i, 0], inputs[i, 1], inputs[i, 2], kernel)


@wp.kernel(enable_backward=False)
def axial_gradient(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_axis_gradient_z(inputs[i, 0], inputs[i, 1], inputs[i, 2], kernel)


TERMS = {"occupancy": occupancy, "axial-gradient": axial_gradient}


def measure(device_name):
    device = wp.get_device(device_name)
    prec = scalar_t.__name__
    directory = OUT / device_name.replace(":", "-") / prec
    radius, position = np.meshgrid(RADII, POSITIONS, indexing="ij")
    points = np.column_stack((radius.ravel(), (-HALF_LENGTH-position).ravel(), (HALF_LENGTH-position).ravel()))
    inputs = wp.array(points, dtype=scalar_t, device=device)
    output = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    pool = points[(points[:, 0] > 0) & (points[:, 1] < 1) & (points[:, 2] > -1)]
    sizes = [4096, 65536, 1048576] if device.is_cuda else [4096, 16384, 65536]
    indices = np.random.default_rng(701).integers(len(pool), size=max(sizes))
    batch = wp.array(pool[indices], dtype=scalar_t, device=device)
    receipt = (OUT / "maple.log").read_text()
    if "PASS capped cylinder axis reference" not in receipt or "Error," in receipt:
        raise ValueError("Maple reference is incomplete")
    controls = [line.split()[1:] for line in receipt.splitlines() if line.startswith("CONTROL ")]
    for name in KERNELS:
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=True)
        selected = getattr(KernelFunctions, name).value
        cases = [row for row in controls if row[0] == name]
        if len(cases) != 7:
            raise ValueError(f"Missing length and tangency controls for {name}")
        control_points = wp.array([[float(x) for x in row[2:5]] for row in cases], dtype=scalar_t, device=device)
        control_out = wp.empty((len(cases), 1), dtype=scalar_t, device=device)
        comparisons = []
        for field_index, (term, entry) in enumerate(TERMS.items()):
            wp.launch(entry, len(points), inputs=[inputs, selected], outputs=[output], device=device)
            np.save(folder / (term+".npy"), output.numpy().reshape(radius.shape))
            wp.launch(entry, len(cases), inputs=[control_points, selected], outputs=[control_out], device=device)
            for row, actual in zip(cases, control_out.numpy()[:, 0], strict=True):
                comparisons.append([term, row[1], *row[2:5], row[5+field_index], float(actual)])
        with (folder / "controls.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["term", "case", "radius", "lower", "upper", "maple", "value"])
            writer.writerows(comparisons)
        time_evaluations(batch, device, sizes, 5, folder,
                         [(k, v, 1) for k, v in TERMS.items()], (selected,))

    if device.is_cuda:
        for term, entry in TERMS.items():
            target = directory / term
            target.mkdir(exist_ok=True)
            capture(entry, device, 256, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    measure(parser.parse_args().device)
