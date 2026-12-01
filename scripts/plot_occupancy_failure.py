"""Compare Wendland6 occupancy on the oblique-28 sweep triangle."""

import argparse
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from check_straight_moments import ROOT, load_adapter, normalized_geometry
from plot_straight_edge_fields import residual_steps


KERNEL = "Wendland6"
CASE = "oblique-28"
OUTPUT = ROOT / "results/straight-moments/occupancy-failure"


def measure(args, case):
    os.environ["warpSPHCore_PRECISION"] = args.precision
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve() / "warp-cache"))
    import numpy as np
    import warp as wp
    from warpSPHBoundaries.fluxbridge.types.geometry import vec2
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t

    # A binary step retains the archived query and the exact coordinate axes.
    x = np.arange(-192, 321) / 128
    y = np.arange(-256, 257) / 128
    samples = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    count = len(samples)
    dtype = np.float32 if args.precision == "float32" else np.float64
    vertices = np.array(case["triangle"], dtype=dtype)
    device = wp.get_device(args.device)
    points = wp.array(np.broadcast_to(vertices, (count, 3, 2)).copy(), dtype=vec2, device=device)
    queries = wp.array(samples.astype(dtype), dtype=vec2, device=device)
    supports = wp.full(count, case["h"], dtype=scalar_t, device=device)
    kernels = wp.full(count, KernelFunctions[KERNEL].value, dtype=wp.int32, device=device)
    out = wp.empty(count, dtype=scalar_t, device=device)
    if args.elementary:
        from straight_moments.occupancy_adapter import triangles
        operation = triangles
    else:
        with load_adapter(args.candidate) as archive:
            operation = archive.probe_triangles_paired
    launch = dict(kernel=operation, dim=count,
                  inputs=[points, queries, supports, kernels], outputs=[out], device=device)
    wp.launch(**launch)
    wp.synchronize_device(device)
    times = []
    for _ in range(3):
        start = perf_counter()
        wp.launch(**launch)
        wp.synchronize_device(device)
        times.append(perf_counter() - start)
    field = out.numpy().reshape(len(y), len(x))
    seconds = median(times)
    suffix = "-elementary" if args.elementary else ""
    np.savez_compressed(args.output / f"{args.device.replace(':', '-')}-{args.precision}{suffix}.npz",
                        x=x, y=y, occupancy=field, seconds=seconds)
    print(f"{args.device} {args.precision}: {count:,} triangle queries in {seconds*1000:.2f} ms warmed")


def maple_occupancy(args, case, records):
    lines = ['read "maple/moment_reference.mpl":']
    for precision in (180, 220):
        lines.append(f"Digits := {precision}:")
        for record in records:
            geom = normalized_geometry(dict(case, query=[record["x"], record["y"]]))
            lines.append('printf("ROW %.50e\\n",evalf(MomentReference:-Moment('
                         f'{geom},[0,0],1,"{KERNEL}","W",[0,0]))):')
    prefix = "elementary-" if args.elementary else ""
    program = args.output / f"{prefix}reference.mpl"
    program.write_text("\n".join([*lines, "quit:"]) + "\n")
    result = subprocess.run([args.maple, "-q", str(program.resolve())], cwd=ROOT,
                            capture_output=True, text=True)
    log = result.stdout + result.stderr
    log_path = args.output / f"{prefix}maple.log"
    log_path.write_text(log)
    values = [Decimal(line.split()[1]) for line in result.stdout.splitlines() if line.startswith("ROW ")]
    if (result.returncode or "Error," in log or len(values) != 2 * len(records)
            or not all(v.is_finite() for v in values)):
        raise RuntimeError(f"Incomplete Maple spot checks. See {log_path}")
    for record, low, high in zip(records, values[:len(records)], values[len(records):], strict=True):
        record.update(maple=high, maple_precision_delta=abs(high - low),
                      fp32_error=float(Decimal(record["fp32"]) - high),
                      fp64_error=float(Decimal(record["fp64"]) - high))


def read_fields(args, suffix=""):
    import numpy as np

    device = args.device.replace(":", "-")
    with np.load(args.output / f"{device}-float32{suffix}.npz") as low, np.load(args.output / f"{device}-float64{suffix}.npz") as high:
        x, y = low["x"], low["y"]
        a, b = low["occupancy"], high["occupancy"]
        if not np.array_equal(x, high["x"]) or not np.array_equal(y, high["y"]):
            raise ValueError("Comparison requires matching queries")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("Nonfinite occupancy in the grid")
    return x, y, a, b


def largest_step(diff):
    import numpy as np

    differences = [np.abs(np.diff(diff, axis=axis)) for axis in (0, 1)]
    direction = int(differences[1].max() > differences[0].max())
    p = np.unravel_index(np.argmax(differences[direction]), differences[direction].shape)
    return p, (p[0] + (direction == 0), p[1] + (direction == 1))


def plot(args, case):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    import numpy as np

    if args.elementary:
        plot_comparison(args, case)
        return
    x, y, a, b = read_fields(args)
    diff = a.astype(np.float64) - b
    jumps = residual_steps(a, b)
    peak = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
    p, q = largest_step(diff)
    sweep = (np.where(y == case["query"][1])[0].item(), np.where(x == case["query"][0])[0].item())
    spots = [("Archived query", sweep), ("Peak absolute error", peak), ("Jump start", p), ("Jump end", q)]
    records = [dict(sample=name, x=float(x[j]), y=float(y[i]), fp32=float(a[i, j]), fp64=float(b[i, j]))
               for name, (i, j) in spots]
    maple_occupancy(args, case, records)
    with (args.output / "diagnostic-spots.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained")
    fig.suptitle(f"{KERNEL} occupancy on the oblique-28 triangle · {args.device.upper()} · {len(x)} × {len(y)} queries")
    maximum = np.abs(diff).max()
    panels = [(b, "Occupancy $\\lambda$ (FP64)", "viridis", None),
              (diff, "Signed error (FP32 − FP64)", "RdBu_r",
               SymLogNorm(linthresh=1e-7, vmin=-maximum, vmax=maximum)),
              (np.ma.masked_equal(jumps, 0), "Largest adjacent change in error", "magma",
               LogNorm(vmin=1e-8, vmax=jumps.max()))]
    outline = np.array([*case["triangle"], case["triangle"][0]])
    half = (x[1] - x[0]) / 2
    extent = (x[0] - half, x[-1] + half, y[0] - half, y[-1] + half)
    for ax, (data, title, cmap, norm) in zip(axes, panels, strict=True):
        img = ax.imshow(data, origin="lower", extent=extent, interpolation="nearest", cmap=cmap, norm=norm)
        ax.plot(*outline.T, color="#536471", lw=1.0)
        for (_, (i, j)), marker in zip(spots, ("s", "*", "o", "o"), strict=True):
            ax.scatter(x[j], y[i], marker=marker, s=64 if marker == "*" else 24,
                       facecolors="none", edgecolors="#09aa96", linewidths=1)
        ax.set(title=title, xlabel="$x/h$", ylabel="$y/h$", aspect="equal")
        fig.colorbar(img, ax=ax, shrink=0.76, pad=0.02)
    axes[0].text(0.02, 0.04, "□ Archived query   ☆ Peak error\n○ Largest jump (two adjacent samples)",
                 transform=axes[0].transAxes, color="white", fontsize=8)
    image = args.output / "wendland6-occupancy-failure.png"
    fig.savefig(image, dpi=150)
    plt.close(fig)
    print(image)


def plot_comparison(args, case):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import numpy as np

    x, y, original, ref = read_fields(args)
    bx, by, elementary, elementary_ref = read_fields(args, "-elementary")
    if not np.array_equal(x, bx) or not np.array_equal(y, by):
        raise ValueError("Both contractions must use the same grid")
    variants = [("Archived evaluator", original), ("Elementary recurrence", elementary)]
    residuals = [(np.abs(field.astype(np.float64) - ref), residual_steps(field, ref)) for _, field in variants]
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 9), layout="constrained")
    fig.suptitle(f"Wendland6 occupancy · oblique-28 triangle · {args.device.upper()} · {len(x)} × {len(y)} queries")
    outline = np.array([*case["triangle"], case["triangle"][0]])
    half = (x[1] - x[0]) / 2
    extent = (x[0] - half, x[-1] + half, y[0] - half, y[-1] + half)
    norm = LogNorm(1e-8, max(field.max() for pair in residuals for field in pair))
    records = [dict(sample="Archived query", x=case["query"][0], y=case["query"][1])]
    labels = ("Absolute FP32 error", "Largest adjacent change in error")
    for column, ((label, field), pair) in enumerate(zip(variants, residuals, strict=True)):
        for row, (diagnostic, values) in enumerate(zip(labels, pair, strict=True)):
            ax = axes[row, column]
            img = ax.imshow(np.ma.masked_equal(values, 0), origin="lower", extent=extent,
                            interpolation="nearest", cmap="magma", norm=norm)
            i, j = np.unravel_index(np.argmax(values), values.shape)
            locations = [(i, j)] if row == 0 else largest_step(field.astype(np.float64) - ref)
            for index, (iy, ix) in enumerate(locations, 1):
                records.append(dict(sample=f"{label} · {diagnostic} · {index}", x=float(x[ix]), y=float(y[iy])))
            ax.plot(*outline.T, color="#76928d", lw=0.9)
            ax.scatter(*case["query"], marker="s", facecolors="none", edgecolors="#13cbb0", s=25)
            ax.scatter([x[ix] for iy, ix in locations], [y[iy] for iy, ix in locations], marker="*",
                       facecolors="none", edgecolors="#13cbb0", s=56)
            ax.set(title=f"{label}\n{diagnostic} · peak {values[i, j]:.2e}", xlabel="$x/h$", ylabel="$y/h$", aspect="equal")
    fig.colorbar(img, ax=axes, shrink=0.76, label="Occupancy units · common scale")
    for record in records:
        j = np.where(x == record["x"])[0].item()
        i = np.where(y == record["y"])[0].item()
        record.update(fp32=float(original[i, j]), fp64=float(ref[i, j]),
                      elementary_fp32=float(elementary[i, j]), elementary_fp64=float(elementary_ref[i, j]))
    maple_occupancy(args, case, records)
    with (args.output / "elementary-spots.csv").open("w", newline="") as f:
        for record in records:
            record["elementary_fp32_error"] = float(Decimal(record["elementary_fp32"]) - record["maple"])
            record["elementary_fp64_error"] = float(Decimal(record["elementary_fp64"]) - record["maple"])
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    image = args.output / "wendland6-elementary-occupancy-comparison.png"
    fig.savefig(image, dpi=160)
    plt.close(fig)
    print(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "plot"))
    parser.add_argument("--reference", type=Path, required=True, help="Archived sweep-32.json")
    parser.add_argument("--candidate", type=Path, help="Archived occupancy/sweep_adapter.py")
    parser.add_argument("--precision", choices=("float32", "float64"))
    parser.add_argument("--elementary", action="store_true", help="Measure or compare the shared elementary evaluator")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=str(Path.home() / "maple2026/bin/maple"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.mode == "measure" and (args.precision is None or (args.candidate is None and not args.elementary)):
        parser.error("Measurement needs --precision and either --elementary or an archived --candidate")
    archive = json.loads(args.reference.read_text())
    case = next(case for case in archive["cases"] if case["id"] == CASE)
    args.output.mkdir(parents=True, exist_ok=True)
    (measure if args.mode == "measure" else plot)(args, case)


if __name__ == "__main__":
    main()
