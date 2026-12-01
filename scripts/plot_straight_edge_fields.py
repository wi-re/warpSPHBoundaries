"""Plot normalized straight-edge fields and locate precision-dependent jumps."""

import argparse
import csv
from fractions import Fraction
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from check_straight_edge_fragments import INNER_RADII
from check_straight_moments import KERNELS, ROOT


FIELDS = (
    ("angle", "", "Occupancy angle"),
    *(("trace", k, f"{k} tangential trace") for k in KERNELS),
    *(("inner", k, f"{k} inner Laplacian") for k in INNER_RADII),
)
BERNSTEIN_FIELDS = tuple(("bernstein", k, f"{k} Bernstein trace") for k in KERNELS if k.startswith("Wendland"))


def field_key(kind, kernel):
    return f"{kind}-{kernel}" if kernel else kind


def measure(args):
    # Core selects scalar_t on import. Plotting dependencies stay in the driver.
    os.environ["warpSPHCore_PRECISION"] = args.precision
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve() / "warp-cache"))
    import numpy as np
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t

    from straight_moments.affine_trace import tangent_kernel_trace, wendland_tangent_bernstein
    from straight_moments.laplacian import inner_spline_laplacian_flux
    from warpSPHBoundaries.fluxbridge.edges.occupancy import signed_chord_angle

    @wp.func
    def line_coordinates(row: int, column: int, dx: scalar_t, dy: scalar_t,
                         row_offset: scalar_t, length: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
        x = (scalar_t(column) + scalar_t(0.5)) * dx - scalar_t(1)
        y = (scalar_t(row) + row_offset) * dy
        return y, -x, length - x

    @wp.kernel(enable_backward=False)
    def angle_grid(dx: scalar_t, dy: scalar_t, row_offset: scalar_t, length: scalar_t,
                   out: wp.array2d(dtype=scalar_t)):
        row, column = wp.tid()
        height, lower, upper = line_coordinates(row, column, dx, dy, row_offset, length)
        out[row, column] = signed_chord_angle(height, lower, upper)

    @wp.kernel(enable_backward=False)
    def trace_grid(dx: scalar_t, dy: scalar_t, row_offset: scalar_t, length: scalar_t, kernel: wp.int32,
                   out: wp.array2d(dtype=scalar_t)):
        row, column = wp.tid()
        height, lower, upper = line_coordinates(row, column, dx, dy, row_offset, length)
        out[row, column] = tangent_kernel_trace(height, lower, upper, kernel)

    @wp.kernel(enable_backward=False)
    def bernstein_grid(dx: scalar_t, dy: scalar_t, row_offset: scalar_t, length: scalar_t, kernel: wp.int32,
                       out: wp.array2d(dtype=scalar_t)):
        row, column = wp.tid()
        height, lower, upper = line_coordinates(row, column, dx, dy, row_offset, length)
        out[row, column] = wendland_tangent_bernstein(height, lower, upper, kernel)

    @wp.func
    def clipped_inner_flux(height: scalar_t, lower: scalar_t, upper: scalar_t,
                           kernel: wp.int32, radius: scalar_t) -> scalar_t:
        distance = wp.abs(height)
        if distance >= radius:
            return scalar_t(0)
        chord = wp.sqrt((radius - distance) * (radius + distance))
        return inner_spline_laplacian_flux(
            height, wp.max(lower, -chord), wp.min(upper, chord), kernel
        )

    @wp.kernel(enable_backward=False)
    def inner_grid(dx: scalar_t, dy: scalar_t, row_offset: scalar_t, length: scalar_t, kernel: wp.int32,
                   radius: scalar_t, out: wp.array2d(dtype=scalar_t)):
        row, column = wp.tid()
        height, lower, upper = line_coordinates(row, column, dx, dy, row_offset, length)
        out[row, column] = clipped_inner_flux(height, lower, upper, kernel, radius)

    @wp.kernel(enable_backward=False)
    def knot_slice(heights: wp.array(dtype=scalar_t), half_length: scalar_t,
                   kernel: wp.int32, radius: scalar_t, out: wp.array(dtype=scalar_t)):
        row = wp.tid()
        out[row] = clipped_inner_flux(heights[row], -half_length, half_length, kernel, radius)

    device = wp.get_device(args.device)
    folder = args.output / f"{args.device.replace(':', '-')}-{args.precision}"
    folder.mkdir(parents=True, exist_ok=True)
    nx, ny = args.nx, args.ny
    dx = (args.length + 2) / nx
    # An odd grid includes both boundaries and the exact y = 0 row.
    # An even grid places samples at cell centers.
    dy = 2 / (ny - ny % 2)
    row_offset = -(ny - 1) / 2
    out = wp.empty((ny, nx), dtype=scalar_t, device=device)
    coordinates = [dx, dy, row_offset, args.length]
    data = {
        "x": -1 + (np.arange(nx) + 0.5) * dx,
        "y": (row_offset + np.arange(ny)) * dy,
        "length": args.length,
    }
    timings = []
    kernels = {"angle": angle_grid, "trace": trace_grid, "inner": inner_grid, "bernstein": bernstein_grid}
    for kind, kernel, title in FIELDS + BERNSTEIN_FIELDS:
        inputs = list(coordinates)
        kernel_func = kernels[kind]
        if kernel:
            inputs.append(KernelFunctions[kernel].value)
        if kind == "inner":
            # Experimental rounded knot clipping is part of the measured launch.
            inputs.append(float(INNER_RADII[kernel]))
        wp.launch(kernel_func, (ny, nx), inputs=inputs, outputs=[out], device=device)
        wp.synchronize_device(device)
        wall, events = [], []
        if device.is_cuda:
            markers = [wp.Event(device, enable_timing=True) for _ in range(2)]
        for _ in range(args.repeats):
            start = perf_counter()
            if device.is_cuda:
                wp.record_event(markers[0])
            wp.launch(kernel_func, (ny, nx), inputs=inputs, outputs=[out], device=device)
            if device.is_cuda:
                wp.record_event(markers[1])
            wp.synchronize_device(device)
            wall.append(perf_counter() - start)
            if device.is_cuda:
                events.append(wp.get_event_elapsed_time(*markers) / 1000)
        key = field_key(kind, kernel)
        # Transfer after timing. Host arrays are for figures and diagnostics only.
        data[key] = out.numpy().copy()
        if not np.isfinite(data[key]).all():
            raise RuntimeError(f"Nonfinite output in {title}")
        wall_median = median(wall)
        timings.append({
            "field": key, "length": args.length, "nx": nx, "ny": ny,
            "queries": nx * ny, "wall_ms": 1000 * wall_median,
            "cuda_event_ms": 1000 * median(events) if events else "",
            "million_per_second": nx * ny / wall_median / 1e6,
        })
    for kernel, radius in INNER_RADII.items():
        # Both precisions evaluate the same FP32-representable query heights.
        knot = np.float32(radius)
        above, below = [], []
        lo = hi = knot
        for _ in range(8):
            lo = np.nextafter(lo, np.float32(-np.inf))
            hi = np.nextafter(hi, np.float32(np.inf))
            below.append(lo)
            above.append(hi)
        heights = np.asarray([*reversed(below), knot, *above], dtype=np.float32)
        device_heights = wp.array(heights.astype(np.float64 if args.precision == "float64" else np.float32),
                                  dtype=scalar_t, device=device)
        samples = wp.empty(len(heights), dtype=scalar_t, device=device)
        wp.launch(knot_slice, len(heights),
                  inputs=[device_heights, args.length / 2, KernelFunctions[kernel].value, float(radius)],
                  outputs=[samples], device=device)
        data[f"knot-heights-{kernel}"] = heights
        data[f"knot-values-{kernel}"] = samples.numpy().copy()
    name = f"length-{args.length:g}"
    np.savez_compressed(folder / f"{name}.npz", **data)
    with (folder / f"{name}-timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)
    print(f"{folder / name}: {nx * ny:,} queries per field")


def draw_boundary(ax, length, radius):
    import numpy as np

    theta = np.linspace(-np.pi / 2, np.pi / 2, 100)
    kwargs = {"color": "#364654", "alpha": 0.68, "linestyle": ":", "linewidth": 0.75}
    ax.plot(-radius * np.cos(theta), radius * np.sin(theta), **kwargs)
    ax.plot(length + radius * np.cos(theta), radius * np.sin(theta), **kwargs)
    ax.plot([0, length], [radius, radius], **kwargs)
    ax.plot([0, length], [-radius, -radius], **kwargs)


def draw_panel(fig, ax, data, field, title, vmin, vmax, diagnostic):
    kind, kernel, _ = field
    length = float(data["length"])
    cmap = "magma" if diagnostic else "RdBu_r"
    y = data["y"]
    half_row = (y[1] - y[0]) / 2
    img = ax.imshow(data[field_key(kind, kernel)], origin="lower",
                    extent=(-1, length + 1, y[0] - half_row, y[-1] + half_row),
                    vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto", interpolation="nearest")
    if kind != "angle":
        radius = float(INNER_RADII[kernel]) if kind == "inner" else 1
        draw_boundary(ax, length, radius)
    ax.plot([0, length], [0, 0], color="#239891" if diagnostic else "#182837", linewidth=1)
    ax.set(xlim=(-1, length + 1), ylim=(-1, 1), title=title, xlabel="$x/h$", ylabel="$y/h$")
    fig.colorbar(img, ax=ax, shrink=0.79, pad=0.022)


def residual_steps(a, b):
    """Return the largest adjacent jump of the precision difference at each cell."""
    import numpy as np

    error = a.astype(np.float64) - b
    result = np.zeros_like(error)
    dx = np.abs(np.diff(error, axis=1))
    dy = np.abs(np.diff(error, axis=0))
    result[:, 1:] = dx
    result[:, :-1] = np.maximum(result[:, :-1], dx)
    result[1:] = np.maximum(result[1:], dy)
    result[:-1] = np.maximum(result[:-1], dy)
    return result


def maple_spots(records, folder, maple):
    """Check only the most prominent steps and their neighboring samples."""
    import numpy as np

    source = ['read "maple/40_straight_edge_fragments.mpl":', "Digits := 100:"]
    for r in records:
        d, x, length = map(Fraction, (r["y"], r["x"], r["length"]))
        values = f"{d},{-x},{length-x}"
        if r["kind"] == "angle":
            expr = f"ChordAngle({values})"
        elif r["kind"] in ("trace", "bernstein"):
            expr = f'TangentTrace({values},"{r["kernel"]}")'
        else:
            expr = f'InnerLaplacian({values},"{r["kernel"]}")'
        control = "0"
        if r["sample"] == "knot":
            rounded_knot = Fraction(float(np.float32(INNER_RADII[r["kernel"]])))
            control = f'InnerLaplacian({values},"{r["kernel"]}",{rounded_knot})'
        source.append(f'printf("ROW %.55e %.55e\\n",evalf({expr}),evalf({control})):')
    program = folder / "maple-spots.mpl"
    program.write_text("\n".join(source + ["quit:"]) + "\n")
    p = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    (folder / "maple-spots.log").write_text(p.stdout + p.stderr)
    values = [tuple(map(float, r.split()[1:])) for r in p.stdout.splitlines() if r.startswith("ROW ")]
    if "Error," in p.stdout + p.stderr or len(values) != len(records):
        raise RuntimeError("Incomplete Maple spot check")
    for r, (value, rounded) in zip(records, values, strict=True):
        r.update(maple=value, fp32_abs_error=abs(r["fp32"] - value),
                 fp64_abs_error=abs(r["fp64"] - value))
        r["maple_rounded_knot"] = rounded if r["sample"] == "knot" else ""
        r["fp32_rounded_knot_abs_error"] = abs(r["fp32"] - rounded) if r["sample"] == "knot" else ""


def compare_bernstein(low, high, folder, records):
    """Compare both contractions on the same axes and against the same FP64 field."""
    import matplotlib.pyplot as plt
    import numpy as np

    x, y, length = low["x"], low["y"], float(low["length"])
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.6), layout="constrained")
    summary = []
    for (kind, kernel, title), pair in zip(BERNSTEIN_FIELDS, axes, strict=True):
        ref = high[field_key("trace", kernel)]
        scale = np.max(np.abs(ref))
        for contraction, ax in zip(("trace", kind), pair, strict=True):
            field = field_key(contraction, kernel)
            value = low[field]
            steps = residual_steps(value, ref)
            absolute = np.abs(value.astype(np.float64) - ref)
            axis = {"x": x, "y": y, "length": length, field: np.log10(np.maximum(steps / scale, 1e-9))}
            basis = "Truncated powers" if contraction == "trace" else "Positive Bernstein contraction"
            draw_panel(fig, ax, axis, (contraction, kernel, title), f"{kernel} · {basis}", -9, -4, True)
            summary.append(dict(kernel=kernel, contraction=contraction,
                                max_abs_difference=float(absolute.max()),
                                max_neighbor_step=float(steps.max()),
                                neighbor_step_over_peak=float(steps.max()/scale)))
            for sample, data in (("trace-peak-error", absolute), ("trace-peak-step", steps)):
                row, col = np.unravel_index(np.argmax(data), data.shape)
                records.append(dict(sample=sample, ulps="", kind=contraction, kernel=kernel,
                                    length=length, x=float(x[col]), y=float(y[row]),
                                    fp32=float(value[row, col]), fp64=float(high[field][row, col])))
    fig.suptitle(f"Wendland tangential trace · L/h = {length:g}\n"
                 "Neighbor jumps of FP32 − FP64 truncated-power reference, log₁₀(panel peak units)")
    fig.savefig(folder / "bernstein-comparison.png", dpi=135)
    plt.close(fig)
    with (folder / "bernstein-comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def plot(args):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.length <= 0:
        raise ValueError("The edge length must be positive")
    name = f"length-{args.length:g}"
    prefix = args.device.replace(":", "-")
    low = np.load(args.output / f"{prefix}-float32" / f"{name}.npz")
    high = np.load(args.output / f"{prefix}-float64" / f"{name}.npz")
    x, y = low["x"], low["y"]
    if (not np.array_equal(x, high["x"]) or not np.array_equal(y, high["y"])):
        raise ValueError("The two precision results must use the same grid")
    folder = args.output / f"plots-{prefix}-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for diagnostic in (False, True):
        fig, axes = plt.subplots(4, 3, figsize=(15, 11.5), layout="constrained")
        for ax, field in zip(axes.flat, FIELDS, strict=True):
            kind, kernel, title = field
            key = field_key(kind, kernel)
            value = low[key]
            reference = high[key]
            scale = float(np.max(np.abs(high[key])))
            if diagnostic:
                steps = residual_steps(value, reference)
                grid = {"x": x, "y": y, "length": low["length"],
                        key: np.log10(np.maximum(steps / scale, 1e-9))}
                draw_panel(fig, ax, grid, field, title, -9, -4, True)
                row, col = np.unravel_index(np.argmax(steps), steps.shape)
                ax.plot(x[col], y[row], marker="o", markersize=5,
                        markeredgecolor="#27d3c6", markerfacecolor="none")
                for i, j in ((row, col), (row - 1, col), (row + 1, col),
                             (row, col - 1), (row, col + 1)):
                    if 0 <= i < len(y) and 0 <= j < len(x):
                        records.append(dict(sample="grid", ulps="", kind=kind, kernel=kernel, length=args.length,
                                            x=float(x[j]), y=float(y[i]), fp32=float(value[i,j]),
                                            fp64=float(reference[i,j])))
            else:
                draw_panel(fig, ax, low, field, title, -scale, scale, False)
        title = "Neighbor jumps of FP32 − FP64, log₁₀(relative to panel peak)" if diagnostic else "Normalized straight-edge fields · FP32"
        fig.suptitle(f"{title}\n{args.device} · L/h = {args.length:g} · {len(x)} × {len(y)} · dotted line marks clipping footprint",
                     fontsize=14)
        fig.savefig(folder / ("precision-jumps.png" if diagnostic else "fields.png"), dpi=135)
        plt.close(fig)
    for kernel in INNER_RADII:
        heights = low[f"knot-heights-{kernel}"]
        for ulps, (height, fp32, fp64) in enumerate(zip(
                heights, low[f"knot-values-{kernel}"], high[f"knot-values-{kernel}"], strict=True), start=-8):
            records.append(dict(sample="knot", ulps=ulps, kind="inner", kernel=kernel, length=args.length,
                                x=args.length / 2, y=float(height), fp32=float(fp32), fp64=float(fp64)))
    on_line = np.flatnonzero(y == 0)
    if len(on_line):
        row = int(on_line[0])
        columns = [int(np.argmin(abs(x - location))) for location in (0, args.length / 2, args.length)]
        for kind, kernel, _ in FIELDS:
            key = field_key(kind, kernel)
            for col in columns:
                records.append(dict(sample="centreline", ulps="", kind=kind, kernel=kernel,
                                    length=args.length, x=float(x[col]), y=0.0,
                                    fp32=float(low[key][row,col]), fp64=float(high[key][row,col])))
    compare_bernstein(low, high, folder, records)
    if args.maple:
        maple_spots(records, folder, args.maple)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    for ax, kernel in zip(axes.flat, INNER_RADII, strict=True):
        rows = [r for r in records if r["sample"] == "knot" and r["kernel"] == kernel]
        offsets = [r["ulps"] for r in rows]
        ax.plot(offsets, [r.get("maple", r["fp64"]) for r in rows], "o-", ms=3, color="#233a52",
                label="Maple" if args.maple else "FP64")
        ax.plot(offsets, [r["fp32"] for r in rows], "x", ms=6, color="#bb412e", label="Warp FP32")
        if args.maple:
            ax.plot(offsets, [r["maple_rounded_knot"] for r in rows], "+", ms=7, color="#19877f",
                    label="Maple · rounded knot")
        ax.axvline(0, linewidth=0.8, linestyle=":", color="#626c74")
        ax.set(title=kernel, xlabel="FP32 steps from rounded knot", ylabel="Inner Laplacian flux")
        ax.grid(alpha=0.15)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(f"Inner Laplacian at the edge midpoint · L/h = {args.length:g}\n"
                 "Sixteen representable neighbors plus the rounded knot", fontsize=14)
    fig.savefig(folder / "knot-slices.png", dpi=150)
    plt.close(fig)
    if len(on_line):
        row = int(on_line[0])
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, (key, title) in zip(axes, (
            ("angle", "Occupancy angle"),
            ("trace-Wendland6", "Wendland6 tangential trace"),
            ("inner-QuinticSpline", "QuinticSpline inner Laplacian"),
        ), strict=True):
            for i, color, style in ((row - 1, "#244d7d", "-"), (row + 1, "#b7422d", "-"),
                                    (row, "#24322d", "--")):
                ax.plot(x, low[key][i], linestyle=style, color=color, label=f"y/h = {y[i]:.6g}")
            ax.axvline(0, color="#696969", linestyle=":", linewidth=0.8)
            ax.axvline(args.length, color="#696969", linestyle=":", linewidth=0.8)
            ax.set(title=title, xlabel="$x/h$")
        axes[0].legend()
        fig.suptitle(f"Exact centreline and neighboring rows · {args.device} FP32 · L/h = {args.length:g}")
        fig.savefig(folder / "centreline.png", dpi=150)
        plt.close(fig)
    with (folder / "diagnostic-spots.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "plot"))
    parser.add_argument("--length", type=float, required=True)
    parser.add_argument("--nx", type=int, default=512)
    parser.add_argument("--ny", type=int, default=513)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("float32", "float64"))
    parser.add_argument("--maple", help="Maple executable for localized plot diagnostics")
    parser.add_argument("--output", type=Path, default=ROOT / "results/straight-moments/fields")
    args = parser.parse_args()
    if (not math.isfinite(args.length) or args.length <= 0 or args.nx < 2 or args.ny < 2
            or args.repeats < 1 or (args.mode == "measure" and args.precision is None)):
        parser.error("Use positive dimensions and length, and supply a precision for measurement")
    (measure if args.mode == "measure" else plot)(args)


if __name__ == "__main__":
    main()
