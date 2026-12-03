"""Compare coaxial cylinder terms to independent Maple shell integrals."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_straight_moments import ROOT, adjacent, typed
from cylinder_moments.axis import cylinder_axis_laplacian, cylinder_axis_occupancy


KERNELS = ("Wendland2", "Wendland4", "Wendland6", "CubicSpline",
           "QuarticSpline", "QuinticSpline", "B7")
TERMS = ("occupancy", "laplacian")


@wp.kernel(enable_backward=False)
def occupancy(inputs: wp.array2d(dtype=scalar_t), kernel: int, output: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    output[i, 0] = cylinder_axis_occupancy(inputs[i, 0], inputs[i, 1], kernel)


@wp.kernel(enable_backward=False)
def laplacian(inputs: wp.array2d(dtype=scalar_t), kernel: int, output: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    output[i, 0] = cylinder_axis_laplacian(inputs[i, 0], inputs[i, 1], kernel)


def cases(precision):
    nominal = [(i / 32, 1.0) for i in range(33)]
    nominal += [(x, 2.0) for x in (0.125, 0.375, 1.125, 1.75, 2.0, 2.25)]
    nominal += [(x / 8, 0.125) for x in (0.125, 0.375, 0.625, 0.875, 1.0, 1.125)]
    points = {tuple(typed(x, precision) for x in point) for point in nominal}
    for fraction in (1 / 7, 1 / 5, 1 / 3, 3 / 7, 1 / 2, 3 / 5, 2 / 3, 5 / 7, 1.0):
        centre = typed(fraction, precision)
        points.update((adjacent(centre, direction, precision), 1.0) for direction in (-1, 1))
        points.add((centre, 1.0))
    points.update((2.0 ** -p, 1.0) for p in (8, 12, 20, 30, 40))
    points.update((typed(1 - 2.0 ** -p, precision), 1.0) for p in (4, 8, 12, 16, 20))
    return sorted(points)


def rational(value):
    numerator, denominator = value.as_integer_ratio()
    return f"{numerator}/{denominator}"


def maple_reference(points, output):
    source = output / "reference.mpl"
    maple = os.environ.get("MAPLE", str(Path.home() / "maple2026/bin/maple"))
    lines = ['read "maple/cylinder_axis_reference.mpl":', 'Digits:=100:']
    for name in KERNELS:
        for index, (radius, support) in enumerate(points):
            lines.append(f'mass,lap:=CylinderAxisReference("{name}",{rational(radius)},{rational(support)}): '
                         f'printf("ROW {name},{index},%.46g,%.46g\\n",mass,lap):')
    source.write_text("\n".join(lines) + "\n")
    with (output / "maple.log").open("w") as log:
        subprocess.run([maple, "-q", str(source)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    raw = (output / "maple.log").read_text()
    rows = [row[4:] for row in raw.splitlines() if row.startswith("ROW ")]
    if "Error," in raw or len(rows) != len(points) * len(KERNELS):
        raise RuntimeError(f"Maple returned {len(rows)} rows. See {output / 'maple.log'}")
    (output / "reference.csv").write_text("kernel,index,occupancy,laplacian\n" + "\n".join(rows) + "\n")


def measure(points, reference_path, output, device):
    inputs = wp.array(points, dtype=scalar_t, ndim=2, device=device)
    values = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    with reference_path.open() as source:
        reference = {(row["kernel"], int(row["index"])): row for row in csv.DictReader(source)}
    summaries = {}
    with (output / "signed-errors.csv").open("w") as dest:
        writer = csv.writer(dest)
        writer.writerow(("kernel", "radius", "support", "term", "value", "reference", "error",
                         "relative", "normalized_absolute"))
        for name in KERNELS:
            selected = getattr(KernelFunctions, name).value
            summary = {}
            for term, evaluate in zip(TERMS, (occupancy, laplacian)):
                wp.launch(evaluate, len(points), inputs=[inputs, selected], outputs=[values], device=device)
                result = values.numpy()[:, 0]
                max_abs, max_rel, peak = 0.0, 0.0, 0.0
                wrong_sign, nonfinite, mass_outside_unit_interval = 0, 0, 0
                for index, ((radius, support), value) in enumerate(zip(points, result)):
                    value = float(value)
                    exact = float(reference[name, index][term])
                    error = value - exact
                    scale = support * support if term == "laplacian" else 1.0
                    relative = abs(error / exact) if exact else None
                    normalized = abs(error) * scale
                    peak = max(peak, abs(exact) * scale)
                    max_abs = max(max_abs, normalized)
                    if relative is not None:
                        max_rel = max(max_rel, relative)
                    if value * exact < 0:
                        wrong_sign += 1
                    if not math.isfinite(value):
                        nonfinite += 1
                    if term == "occupancy" and not 0.0 <= value <= 1.0:
                        mass_outside_unit_interval += 1
                    writer.writerow((name, radius, support, term, value, exact, error, relative, normalized))
                summary[term] = dict(
                    unit_support_peak=peak, max_unit_support_absolute=max_abs,
                    max_error_percent_of_peak=100.0 * max_abs / peak,
                    max_pointwise_relative=max_rel, wrong_sign=wrong_sign,
                    nonfinite=nonfinite, mass_outside_unit_interval=mass_outside_unit_interval,
                )
            summaries[name] = summary
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


def bench(output, device, sizes, repeats):
    if not device.is_cuda:
        raise ValueError("cylinder throughput requires CUDA")
    # Fill the batch with a regular mix of partial cuts within each kernel
    # knot and complete containment.
    points = [((0.5 + i % 257) * (1.05 / 257), 1.0) for i in range(max(sizes))]
    inputs = wp.array(points, dtype=scalar_t, ndim=2, device=device)
    for name in KERNELS:
        target = output / name
        target.mkdir(parents=True, exist_ok=True)
        selected = getattr(KernelFunctions, name).value
        time_evaluations(inputs, device, sizes, repeats, target,
                         [("occupancy", occupancy, 1), ("laplacian", laplacian, 1)], (selected,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference", "measure", "bench"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2048, 32768, 131072, 1048576])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    precision = "float32" if scalar_t == wp.float32 else "float64"
    output = args.output or ROOT / "results" / "cylinder-axis" / f"{args.device.replace(':', '-')}-{precision}"
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "bench":
        bench(output, wp.get_device(args.device), args.sizes, args.repeats)
        return
    points = cases(precision)
    if args.action == "reference":
        maple_reference(points, output)
    else:
        reference_path = args.reference or output / "reference.csv"
        measure(points, reference_path, output, wp.get_device(args.device))


if __name__ == "__main__":
    main()
