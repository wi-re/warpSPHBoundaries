"""Map the rejected Wendland6 occupancy evaluator on the oblique-28 sweep triangle."""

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
    with load_adapter(args.candidate) as archive:
        launch = dict(kernel=archive.probe_triangles_paired, dim=count,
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
    np.savez_compressed(args.output / f"{args.device.replace(':', '-')}-{args.precision}.npz",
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
    program = args.output / "reference.mpl"
    program.write_text("\n".join([*lines, "quit:"]) + "\n")
    result = subprocess.run([args.maple, "-q", str(program.resolve())], cwd=ROOT,
                            capture_output=True, text=True)
    log = result.stdout + result.stderr
    (args.output / "maple.log").write_text(log)
    values = [Decimal(line.split()[1]) for line in result.stdout.splitlines() if line.startswith("ROW ")]
    if (result.returncode or "Error," in log or len(values) != 2 * len(records)
            or not all(v.is_finite() for v in values)):
        raise RuntimeError(f"Incomplete Maple spot checks. See {args.output / 'maple.log'}")
    for record, low, high in zip(records, values[:len(records)], values[len(records):], strict=True):
        record.update(maple=high, maple_precision_delta=abs(high - low),
                      fp32_error=float(Decimal(record["fp32"]) - high),
                      fp64_error=float(Decimal(record["fp64"]) - high))


def plot(args, case):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    import numpy as np

    device = args.device.replace(":", "-")
    with np.load(args.output / f"{device}-float32.npz") as low, np.load(args.output / f"{device}-float64.npz") as high:
        x, y = low["x"], low["y"]
        a, b = low["occupancy"], high["occupancy"]
        if not np.array_equal(x, high["x"]) or not np.array_equal(y, high["y"]):
            raise ValueError("Comparison requires matching queries")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("Nonfinite occupancy in the grid")
    diff = a.astype(np.float64) - b
    jumps = residual_steps(a, b)
    peak = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
    differences = [np.abs(np.diff(diff, axis=axis)) for axis in (0, 1)]
    direction = int(differences[1].max() > differences[0].max())
    p = np.unravel_index(np.argmax(differences[direction]), differences[direction].shape)
    q = (p[0] + (direction == 0), p[1] + (direction == 1))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "plot"))
    parser.add_argument("--reference", type=Path, required=True, help="Archived sweep-32.json")
    parser.add_argument("--candidate", type=Path, help="Archived occupancy/sweep_adapter.py")
    parser.add_argument("--precision", choices=("float32", "float64"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=str(Path.home() / "maple2026/bin/maple"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.mode == "measure" and (args.candidate is None or args.precision is None):
        parser.error("Measurement needs --candidate and --precision")
    archive = json.loads(args.reference.read_text())
    case = next(case for case in archive["cases"] if case["id"] == CASE)
    args.output.mkdir(parents=True, exist_ok=True)
    (measure if args.mode == "measure" else plot)(args, case)


if __name__ == "__main__":
    main()
