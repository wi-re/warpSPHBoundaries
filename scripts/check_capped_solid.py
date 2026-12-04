"""Measure the three assembled capped-solid operators against Maple and time complete CUDA calls."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path

import mpmath as mp
import numpy as np

from capped_flux_euler_reference import read
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_capped_cylinder_rim import HALF_LENGTH, OFFSETS, POSITIONS, RADIUS
from cylinder_moments.capped_solid import OCCUPANCY, GRADIENT, LAPLACIAN, capped_solid
from straight_moments.edge_resources import capture


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "capped-solid"
TERMS = ("occupancy", "gradient-x", "laplacian")
KERNEL = "Wendland2"


def evaluate_reference(path):
    low, _ = read(path, 42)
    high, _ = read(path, 60)
    if len(high) != len(TERMS) or high.keys() != low.keys():
        raise ValueError(f"Incomplete physical references in {path}")
    rows = []
    for (case, kernel, term), value in high.items():
        if abs(value - low[case, kernel, term]) > mp.mpf("1e-20"):
            raise ArithmeticError(f"Physical reference failed to converge for {case}, {kernel}, {term}")
        rows.append((case, kernel, term, mp.nstr(value, 38)))
    return rows


def reference(jobs):
    from check_capped_cylinder import KERNELS
    directory = OUT / "reference-panels"
    directory.mkdir(parents=True, exist_ok=True)
    geometry, panels = {}, {}
    finished = False
    with (OUT / "maple.log").open() as stream:
        for line in stream:
            if "Error," in line:
                raise ValueError("Incomplete capped-solid Maple derivation")
            if line.startswith("GEOMETRY "):
                _, case, *point = line.split()
                geometry[case] = point
            elif line.startswith(("EULER ", "REQUEST ")):
                _, case, kernel, _ = line.split(maxsplit=3)
                panels.setdefault((case, kernel), []).append(line)
            elif line.startswith("PASS capped solid controls"):
                finished = True
    expected = {(case, k) for case in ("whole", "tangent", "mixed", "large") for k in KERNELS}
    expected.update((case, KERNEL) for case in ("near-wall", "near-axis"))
    if not finished or set(panels) != expected:
        raise ValueError("Missing Maple geometry or kernel")
    paths = []
    for (case, kernel), lines in panels.items():
        path = directory / f"{case}-{kernel}.log"
        path.write_text("".join(lines) + "PASS exported case\n")
        paths.append(path)
    with ProcessPoolExecutor(jobs) as pool:
        groups = list(pool.map(evaluate_reference, paths))
    with (OUT / "reference.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "kernel", "term", "radius", "distance", "lower", "upper", "reference"])
        for group in groups:
            for case, kernel, term, value in group:
                writer.writerow((case, kernel, term, *geometry[case], value))


def controls_for(kernel):
    rows = []
    def add(case, geometry, term, value, source):
        rows.append(dict(zip(("radius", "distance", "lower", "upper"), geometry, strict=True),
                         term=term, case=case, reference=value, source=source))
    if kernel == KERNEL:
        with (RESULTS / "capped-wendland2/reference.csv").open() as stream:
            for row in csv.DictReader(stream):
                add(row["case"], [row[k] for k in ("radius", "distance", "lower", "upper")],
                    row["term"], row["reference"], row["source"])
        with (RESULTS / "capped-weighted-side/reference.csv").open() as stream:
            for row in csv.DictReader(stream):
                for term in TERMS:
                    add("sweep-" + row["case"], [row[k] for k in ("radius", "distance", "lower", "upper")],
                        term, row[term], "Maple full Euler")
    with (OUT / "reference.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["kernel"] == kernel:
                add(row["case"], [row[k] for k in ("radius", "distance", "lower", "upper")],
                    row["term"], row["reference"], "Maple full Euler")
    return rows


@wp.kernel(enable_backward=False)
def occupancy(inputs: wp.array2d(dtype=scalar_t), profile: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_solid(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3], profile, wp.static(OCCUPANCY))

@wp.kernel(enable_backward=False)
def gradient_x(inputs: wp.array2d(dtype=scalar_t), profile: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_solid(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3], profile, wp.static(GRADIENT))

@wp.kernel(enable_backward=False)
def laplacian(inputs: wp.array2d(dtype=scalar_t), profile: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_solid(inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3], profile, wp.static(LAPLACIAN))


def measure(device_name, kernel, sizes, repeats, ptxas):
    selected = KernelFunctions[kernel].value
    entries = dict(zip(TERMS, (occupancy, gradient_x, laplacian), strict=True))
    device = wp.get_device(device_name)
    directory = OUT / device_name.replace(":", "-") / scalar_t.__name__
    folder = directory / kernel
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
    inputs = wp.array(points, dtype=scalar_t, device=device)
    output = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    np.save(folder / "chart-intersects.npy", intersects)

    references = controls_for(kernel)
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
            wp.launch(entry, len(points), inputs=[inputs, selected], outputs=[output], device=device)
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
            if term == "gradient-x" and kernel == "Wendland2":
                # The positive half of the support maximizes the integral of x*K1.
                # Its value is the centre-plane trace 2*pi*integral(r*W(r), 0..1) = 3/2.
                counts[term]["outside_physical_range"] = int(((grid < 0) | (grid > 1.5)).sum())
            wp.launch(entry, len(controls), inputs=[probes, selected], outputs=[probe_values], device=device)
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
    if device.is_cuda and sizes:
        # This pool is selected by dyadic geometry alone, identically on all devices and precisions.
        pool = np.flatnonzero(active.ravel())
        sampled = np.random.default_rng(402).choice(pool, size=max(sizes), replace=True)
        batch = wp.array(points[sampled], dtype=scalar_t, device=device)
        timing_metadata = dict(timing_pool=len(pool), timing_sizes=sizes,
                               timing_sample_finite={term: [int(masks[term].ravel()[sampled[:n]].sum()) for n in sizes]
                                                     for term in entries})
        metadata.update(timing_metadata)
    (folder / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if device.is_cuda and sizes:
        time_evaluations(batch, device, sizes, repeats, folder, [(term, entry, 1) for term, entry in entries.items()], (selected,))
        if kernel == KERNEL:
            for term, entry in entries.items():
                target = directory / term
                target.mkdir(exist_ok=True)
                capture(entry, device, 256, target, ptxas=ptxas)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference", help="evaluate Maple controls at 42 and 60 digits").add_argument("--jobs", type=int, default=4)
    run = commands.add_parser("measure", help="emit chart fields, control errors and CUDA timings")
    run.add_argument("--device", default="cpu")
    run.add_argument("--sizes", type=int, nargs="+")
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--ptxas")
    run.add_argument("--skip-timing", action="store_true")
    from check_capped_cylinder import KERNELS
    run.add_argument("--kernel", choices=KERNELS, action="append")
    args = parser.parse_args()
    if args.command == "reference":
        reference(args.jobs)
    else:
        sizes = args.sizes or [4096, 65536, 1048576]
        if args.repeats <= 0 or any(size <= 0 for size in sizes):
            parser.error("sizes and repetitions must be positive")
        for kernel in args.kernel or KERNELS:
            measure(args.device, kernel, [] if args.skip_timing else sizes, args.repeats, args.ptxas)


if __name__ == "__main__":
    main()
