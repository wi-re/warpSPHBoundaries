"""Measure assembled unit-support Wendland2 terms on a meridional cylinder chart.

Generate the independent references from the checkout root:
    mkdir -p results/capped-wendland2
    maple -q maple/capped_wendland2_reference.mpl > results/capped-wendland2/maple.log
    python scripts/check_capped_wendland2.py reference

Run measure separately at warpSPHCore_PRECISION=float32 and float64 on cpu
and cuda:0. CUDA runs also time finite and unresolved chart interactions on
the same fixed input batches, with their counts reported separately.
After both CUDA chart runs, repeat measure with --common-finite in each
precision for timings on their shared finite, physically bounded chart subset.
Use --cpu-timing for a separate single-threaded CPU diagnostic on the attempted
workload, with smaller batches.
"""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import mpmath as mp
import numpy as np

from capped_flux_euler_reference import read


OUT = Path(__file__).resolve().parents[1] / "results/capped-wendland2"
TERMS = ("occupancy", "gradient-x", "laplacian")
KERNEL = "Wendland2"


def reference():
    log = OUT / "maple.log"
    points = {}
    for line in log.read_text().splitlines():
        if line.startswith("GEOMETRY "):
            _, name, *point = line.split()
            if name in points or len(point) != 4:
                raise ValueError(f"Invalid Maple control geometry {line}")
            points[name] = point
    lower, _ = read(log, 32)
    higher, _ = read(log, 48)
    expected = {(name, KERNEL, term) for name in points for term in TERMS}
    if not expected or lower.keys() != higher.keys() or higher.keys() != expected:
        raise ValueError("Missing assembled Maple controls")
    delta = max(abs(higher[key] - lower[key]) for key in expected)
    if delta > mp.mpf("1e-21"):
        raise ArithmeticError("Maple Euler references did not converge")
    sources = {name: "Maple full Euler" for name in points}
    sources.update(ball="Maple spherical slices", plane="Maple spherical slices",
                   disjoint="Exact empty intersection", coaxial="Maple exact coaxial")
    radius, distance, lo, hi = points["mixed"]
    points["mixed-reflected"] = [radius, distance, str(-Fraction(hi)), str(-Fraction(lo))]
    sources["mixed-reflected"] = "Axial reflection of mixed Maple reference"
    with (OUT / "reference.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("term", "case", "radius", "distance", "lower", "upper", "reference",
                         "reference_delta", "source"))
        for case, point in points.items():
            for term in TERMS:
                key = ("mixed" if case == "mixed-reflected" else case, KERNEL, term)
                writer.writerow((term, case, *point, mp.nstr(higher[key], 35),
                                 mp.nstr(abs(higher[key] - lower[key]), 6), sources[case]))
    print(f"{len(expected)} independent references, maximum 32/48-digit change {mp.nstr(delta, 6)}")


def measure(device_name, sizes, repeats, ptxas, common_finite=False, cpu_timing=False):
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t

    from benchmark_special_functions import time_evaluations
    from check_capped_cylinder_rim import HALF_LENGTH, OFFSETS, POSITIONS, RADIUS
    from cylinder_moments.capped_wendland2 import (
        capped_wendland2_gradient_x, capped_wendland2_laplacian, capped_wendland2_occupancy,
    )
    from straight_moments.edge_resources import capture

    @wp.kernel(enable_backward=False)
    def occupancy(inputs: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        out[i, 0] = capped_wendland2_occupancy(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3])

    @wp.kernel(enable_backward=False)
    def gradient_x(inputs: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        out[i, 0] = capped_wendland2_gradient_x(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3])

    @wp.kernel(enable_backward=False)
    def laplacian(inputs: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        out[i, 0] = capped_wendland2_laplacian(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3])

    entries = dict(zip(TERMS, (occupancy, gradient_x, laplacian), strict=True))
    device = wp.get_device(device_name)
    directory = OUT / device_name.replace(":", "-") / scalar_t.__name__
    folder = directory / KERNEL
    folder.mkdir(parents=True, exist_ok=True)
    d, z = np.meshgrid(OFFSETS, POSITIONS, indexing="ij")
    lower, upper = -HALF_LENGTH - z, HALF_LENGTH - z
    near_xy = np.maximum(d - RADIUS, 0)
    near_z = np.maximum(np.maximum(lower, -upper), 0)
    intersects = near_xy**2 + near_z**2 < 1
    side = (d - RADIUS)**2 + near_z**2 < 1
    cap = near_xy**2 + np.minimum(lower**2, upper**2) < 1
    active = intersects & side & cap & (d > 0) & (z != 0)
    points = np.column_stack((np.full(d.size, RADIUS), d.ravel(), lower.ravel(), upper.ravel()))
    if common_finite:
        for precision in ("float32", "float64"):
            chart = directory.parent / precision / KERNEL
            for term in entries:
                grid = np.load(chart / f"{term}.npy")
                active &= np.isfinite(grid)
                if term == "occupancy":
                    active &= (grid >= 0) & (grid <= 1)
                if term == "gradient-x":
                    active &= (grid >= 0) & (grid <= 1.5)
        target = folder / "common-finite"
        target.mkdir(exist_ok=True)
        np.save(target / "chart-pool.npy", active)
        pool = np.flatnonzero(active.ravel())
        sampled = np.random.default_rng(402).choice(pool, size=max(sizes), replace=True)
        batch = wp.array(points[sampled], dtype=scalar_t, device=device)
        checked = wp.empty((len(pool), 1), dtype=scalar_t, device=device)
        pool_inputs = wp.array(points[pool], dtype=scalar_t, device=device)
        for term, entry in entries.items():
            wp.launch(entry, len(pool), inputs=[pool_inputs], outputs=[checked], device=device)
            if not np.isfinite(checked.numpy()).all():
                raise ValueError(f"Saved chart coverage does not match the current {term} evaluator")
        metadata = dict(timing_pool=len(pool), timing_sizes=sizes,
                        timing_sample_finite={term: sizes for term in entries},
                        timing_selection="Off-axis asymmetric side+cap rows finite in both CUDA precisions for all "
                                         "terms, with occupancy in [0,1] and gradient in [0,1.5] in both.")
        (target / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n")
        time_evaluations(batch, device, sizes, repeats, target, [(term, entry, 1) for term, entry in entries.items()])
        return
    inputs = wp.array(points, dtype=scalar_t, device=device)
    output = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    np.save(folder / "chart-intersects.npy", intersects)

    with (OUT / "reference.csv").open() as stream:
        references = list(csv.DictReader(stream))
    controls = {row["case"]: [float(Fraction(row[k])) for k in ("radius", "distance", "lower", "upper")]
                for row in references}
    probes = wp.array(list(controls.values()), dtype=scalar_t, device=device)
    probe_values = wp.empty((len(controls), 1), dtype=scalar_t, device=device)
    counts = {}
    masks = {}
    with (folder / "controls.csv").open("w") as stream, mp.workdps(48):
        columns = (*references[0], "value", "absolute_error", "relative_error", "status")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for term, entry in entries.items():
            wp.launch(entry, len(points), inputs=[inputs], outputs=[output], device=device)
            grid = output.numpy().reshape(d.shape)
            finite = np.isfinite(grid)
            masks[term] = finite
            np.save(folder / f"{term}.npy", grid)
            np.save(folder / f"{term}-finite.npy", finite)
            counts[term] = dict(finite=int(finite.sum()), nan=int(np.isnan(grid).sum()),
                                infinite=int(np.isinf(grid).sum()),
                                intersecting_finite=int((intersects & finite).sum()))
            if term == "occupancy":
                counts[term]["outside_physical_range"] = int(((grid < 0) | (grid > 1)).sum())
            if term == "gradient-x":
                # The positive half of the support maximizes the integral of x*K1.
                # Its value is the centre-plane trace 2*pi*integral(r*W(r), 0..1) = 3/2.
                counts[term]["outside_physical_range"] = int(((grid < 0) | (grid > 1.5)).sum())
            wp.launch(entry, len(controls), inputs=[probes], outputs=[probe_values], device=device)
            actual = dict(zip(controls, probe_values.numpy()[:, 0], strict=True))
            for row in references:
                if row["term"] != term:
                    continue
                value = float(actual[row["case"]])
                status = "finite" if np.isfinite(value) else "nan" if np.isnan(value) else "infinite"
                ref = mp.mpf(row["reference"])
                error = mp.nstr(abs(mp.mpf(value) - ref), 10) if status == "finite" else ""
                relative = mp.nstr(abs(mp.mpf(value) - ref) / abs(ref), 10) if error and ref else ""
                writer.writerow(dict(row, value=value, absolute_error=error, relative_error=relative, status=status))
            print(f"{device_name} {scalar_t.__name__} {term}: {counts[term]}")

    metadata = dict(chart_points=d.size, chart_shape=list(d.shape), chart_intersecting=int(intersects.sum()),
                    offsets=OFFSETS.tolist(), positions=POSITIONS.tolist(), radius=RADIUS, half_length=HALF_LENGTH,
                    terms=counts)
    if (device.is_cuda or cpu_timing) and sizes:
        # This pool is selected by dyadic geometry alone, identically on all devices and precisions.
        pool = np.flatnonzero(active.ravel())
        sampled = np.random.default_rng(402).choice(pool, size=max(sizes), replace=True)
        batch = wp.array(points[sampled], dtype=scalar_t, device=device)
        timing_metadata = dict(timing_pool=len(pool), timing_sizes=sizes,
                               timing_sample_finite={term: [int(masks[term].ravel()[sampled[:n]].sum()) for n in sizes]
                                                     for term in entries})
        if device.is_cuda:
            metadata.update(timing_metadata)
    (folder / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if (device.is_cuda or cpu_timing) and sizes:
        timing_folder = folder / "cpu-diagnostic" if cpu_timing else folder
        if cpu_timing:
            timing_folder.mkdir(exist_ok=True)
            timing_metadata["timing_note"] = "Single-threaded Warp CPU diagnostic of attempted interactions."
            (timing_folder / "coverage.json").write_text(json.dumps(timing_metadata, indent=2) + "\n")
        time_evaluations(batch, device, sizes, repeats, timing_folder,
                         [(term, entry, 1) for term, entry in entries.items()])
        if device.is_cuda:
            for term, entry in entries.items():
                target = directory / term
                target.mkdir(exist_ok=True)
                capture(entry, device, 256, target, ptxas=ptxas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference", help="evaluate exported exact Maple controls at 32 and 48 digits")
    run = commands.add_parser("measure", help="emit chart fields, control errors and CUDA timings")
    run.add_argument("--device", default="cpu")
    run.add_argument("--sizes", type=int, nargs="+")
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--ptxas")
    timing = run.add_mutually_exclusive_group()
    timing.add_argument("--skip-timing", action="store_true")
    timing.add_argument("--common-finite", action="store_true")
    timing.add_argument("--cpu-timing", action="store_true")
    args = parser.parse_args()
    if args.command == "reference":
        reference()
    else:
        sizes = args.sizes or ([1, 256, 1024, 4096] if args.cpu_timing else [1, 4096, 65536, 1048576])
        if args.repeats <= 0 or any(size <= 0 for size in sizes):
            parser.error("sizes and repetitions must be positive")
        if args.common_finite and not args.device.startswith("cuda"):
            parser.error("--common-finite requires a CUDA device with saved charts in both precisions")
        if args.cpu_timing and args.device != "cpu":
            parser.error("--cpu-timing requires the CPU device")
        measure(args.device, [] if args.skip_timing else sizes, args.repeats, args.ptxas,
                args.common_finite, args.cpu_timing)


if __name__ == "__main__":
    main()
