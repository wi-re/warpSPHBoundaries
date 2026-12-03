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
OCCUPANCY_FIELDS = tuple(("occupancy", k, f"{k} occupancy flux") for k in KERNELS)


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

    from warpSPHBoundaries.fluxbridge.edges.affine_trace import tangent_kernel_trace, wendland_tangent_bernstein
    from straight_moments.laplacian import inner_spline_laplacian_flux
    from warpSPHBoundaries.fluxbridge.edges.occupancy import occupancy_interval, signed_chord_angle
    from warpSPHBoundaries.fluxbridge.types.geometry import vec2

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
    def occupancy_grid(heights: wp.array(dtype=scalar_t), spans: wp.array(dtype=vec2), kernel: wp.int32,
                       out: wp.array2d(dtype=scalar_t)):
        row, column = wp.tid()
        interval = spans[column]
        out[row, column] = occupancy_interval(heights[row], interval[0], interval[1], kernel)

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
    fields = FIELDS + BERNSTEIN_FIELDS
    if args.occupancy or args.inventory:
        # Store binary FP32 chart inputs once. FP64 and Maple use the same heights
        # and tangent endpoints, including the exact edge line and grid nodes.
        x = np.linspace(-1, args.length + 1, nx, dtype=np.float32)
        y = data["y"].astype(np.float32)
        upper = (args.length - x.astype(np.float64)).astype(np.float32)
        data.update(x=x, y=y, upper=upper)
        dtype = np.float32 if args.precision == "float32" else np.float64
        coordinates = [wp.array(y.astype(dtype), dtype=scalar_t, device=device),
                       wp.array(np.column_stack((-x, upper)).astype(dtype), dtype=vec2, device=device)]
        fields = OCCUPANCY_FIELDS
    timings = []
    kernels = {"angle": angle_grid, "trace": trace_grid, "inner": inner_grid, "bernstein": bernstein_grid,
               "occupancy": occupancy_grid}
    if args.inventory:
        from straight_moments import edge_inventory
        inventory_kernel = edge_inventory.grid_kernel()
        fields = edge_inventory.FIELDS
        if args.term:
            fields = [entry for entry in fields if entry[0] == args.term]
    for kind, kernel, title in fields:
        inputs = list(coordinates)
        if args.inventory:
            profile_id = KernelFunctions[kernel or "Wendland2"].value
            term_id = edge_inventory.KINDS.index(kind)
            kernel_func = edge_inventory.grid_kernel(term_id, profile_id) if args.mode == "field-resources" else inventory_kernel
            inputs.extend([profile_id, term_id])
        else:
            kernel_func = kernels[kind]
        if kernel and not args.inventory:
            inputs.append(KernelFunctions[kernel].value)
        if kind == "inner":
            # Experimental rounded knot clipping is part of the measured launch.
            inputs.append(float(INNER_RADII[kernel]))
        wp.launch(kernel_func, (ny, nx), inputs=inputs, outputs=[out], device=device)
        wp.synchronize_device(device)
        if args.mode == "resources":
            from straight_moments.edge_resources import capture
            capture(kernel_func, device, 256, folder, args.ptxas)
            return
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
        if args.mode == "field-resources":
            from straight_moments.edge_resources import capture
            resource_dir = folder / "field-resources" / key
            resource_dir.mkdir(parents=True, exist_ok=True)
            actual = out.numpy()
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite specialized output in {key}")
            with np.load(folder / f"length-{args.length:g}.npz") as stored:
                if not all(np.array_equal(stored[k], data[k]) for k in ("x", "y", "upper")):
                    raise ValueError("Use the grid dimensions of the stored field measurements")
                maximum_change = float(np.max(np.abs(actual.astype(np.float64) - stored[key])))
            capture(kernel_func, device, 256, resource_dir, args.ptxas, {
                "grid": [nx, ny], "wall_ms": 1000 * median(wall), "cuda_event_ms": 1000 * median(events),
                "million_per_second": nx * ny / median(wall) / 1e6,
                "max_absolute_change_from_shared_grid": maximum_change,
            })
            continue
        # Transfer after timing. Host arrays are for figures and diagnostics only.
        if not args.timings_only:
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
    for kernel, radius in (() if args.occupancy or args.inventory else INNER_RADII.items()):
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
    if args.mode == "field-resources":
        return
    name = f"length-{args.length:g}"
    if args.timings_only:
        name += f"-{nx}x{ny}"
        if args.term:
            name += f"-{args.term}"
    else:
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


def largest_step(diff):
    import numpy as np

    differences = [np.abs(np.diff(diff, axis=axis)) for axis in (0, 1)]
    direction = int(differences[1].max() > differences[0].max())
    p = np.unravel_index(np.argmax(differences[direction]), differences[direction].shape)
    return p, (p[0] + (direction == 0), p[1] + (direction == 1))


def maple_spots(records, folder, maple):
    """Check only the most prominent steps and their neighboring samples."""
    import numpy as np

    source = ['read "maple/40_straight_edge_fragments.mpl":', "Digits := 100:"]
    if records[0]["kind"] == "occupancy":
        source = ['read "maple/moment_reference.mpl":', "Digits := 180:"]
    for r in records:
        d, x, length = map(Fraction, (r["y"], r["x"], r["length"]))
        values = f"{d},{-x},{length-x}"
        if r["kind"] == "angle":
            expr = f"ChordAngle({values})"
        elif r["kind"] in ("trace", "bernstein"):
            expr = f'TangentTrace({values},"{r["kernel"]}")'
        elif r["kind"] == "occupancy":
            upper = Fraction(r["upper"])
            expr = f'MomentReference:-OccupancyFlux({d},{-x},{upper},"{r["kernel"]}")'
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


def plot_occupancy(args, low, high, folder):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, SymLogNorm
    import numpy as np

    x, y, upper = low["x"], low["y"], low["upper"]
    if not np.array_equal(upper, high["upper"]):
        raise ValueError("The two precisions must use the same upper endpoints")
    length = float(low["length"])
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    extent = (x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy)
    # With nonnegative W the exact flux has the height's sign throughout
    # the support footprint. This stays true when the FP64 recurrence errs.
    closest = np.maximum(np.maximum(-x, -upper), 0).astype(np.float64)
    active = (y[:, None].astype(np.float64)**2 + closest**2 < 1) & (y[:, None] != 0)
    records, summary, focus, cuts = [], [], {}, {}
    showcased = ("Wendland6", "B7")
    overview, overview_axes = plt.subplots(2, 4, figsize=(15, 6), layout="constrained")
    step_norm = LogNorm(1e-8, 1e-4)
    sign_cmap = ListedColormap(["white", "#e3e8e9", "#af282f"])
    sign_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], sign_cmap.N)

    def record(sample, kernel, i, j, value, reference):
        result = dict(sample=sample, ulps="", kind="occupancy", kernel=kernel, length=length,
                      x=float(x[j]), y=float(y[i]), upper=float(upper[j]),
                      fp32=float(value[i, j]), fp64=float(reference[i, j]))
        records.append(result)
        return result

    def panel(ax, values, cmap, norm):
        img = ax.imshow(values, origin="lower", extent=extent, interpolation="nearest",
                        cmap=cmap, norm=norm, aspect="auto")
        draw_boundary(ax, length, 1)
        ax.plot([0, length], [0, 0], color="#168c87", lw=0.8)
        ax.set(xlim=(x[0], x[-1]), ylim=(-1, 1), xlabel="$x/h$", ylabel="$y/h$")
        return img

    for ax, (kind, kernel, _) in zip(overview_axes.flat[:-1], OCCUPANCY_FIELDS, strict=True):
        key = field_key(kind, kernel)
        value, reference = low[key], high[key]
        diff = value.astype(np.float64) - reference
        steps = residual_steps(value, reference)
        wrong = (np.sign(y[:, None]) * value < 0) & active
        peak = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
        jump = largest_step(diff)
        record("peak-error", kernel, *peak, value, reference)
        for point in jump:
            record("peak-jump", kernel, *point, value, reference)
        if np.any(wrong):
            worst_sign = np.unravel_index(np.argmax(np.where(wrong, np.abs(value), 0)), wrong.shape)
            record("peak-wrong-sign", kernel, *worst_sign, value, reference)
        ax.set_title(kernel)
        image = panel(ax, np.ma.masked_equal(steps, 0), "magma", step_norm)
        summary.append(dict(kernel=kernel, max_absolute_difference=float(np.abs(diff[peak])),
                            max_adjacent_jump=float(steps.max()), wrong_sign_queries=int(wrong.sum()),
                            active_queries=int(active.sum())))
        if kernel not in showcased:
            continue
        target_x = 6.625 if kernel == "Wendland6" and length == 8 else length / 2
        column = int(np.argmin(abs(x - target_x)))
        row = int(np.argmin(abs(y + 0.875)))
        cut = [record("grazing-slice", kernel, i, column, value, reference)
               for i in np.flatnonzero(y <= -0.65)]
        control = next((entry for entry in cut if entry["y"] == float(y[row])), None)
        if control and kernel == "Wendland6" and length == 8 and control["x"] == 6.625 and control["y"] == -0.875:
            control["sample"] = "drivenSquare-13491"
        cuts[kernel] = cut, control
        focus[kernel] = (reference, diff, steps, wrong, (row, column))

    overview_axes.flat[-1].set_axis_off()
    overview.colorbar(image, ax=overview_axes, label="Largest adjacent jump in FP32 − FP64", shrink=0.75)
    overview.suptitle(f"Signed occupancy flux · all seven kernels · L/h = {length:g} · {args.device}")
    overview.savefig(folder / "occupancy-jumps.png", dpi=145)
    plt.close(overview)

    fig, axes = plt.subplots(2, 4, figsize=(17, 6.9), layout="constrained", sharex=True, sharey=True)
    limit = max(max(abs(values[1]).max() for values in focus.values()), 1e-8)
    for row, (kernel, (reference, diff, steps, wrong, control)) in enumerate(focus.items()):
        images = [panel(axes[row, 0], reference, "RdBu_r", SymLogNorm(1e-7, vmin=-0.5, vmax=0.5)),
                  panel(axes[row, 1], diff, "RdBu_r", SymLogNorm(1e-8, vmin=-limit, vmax=limit)),
                  panel(axes[row, 2], np.ma.masked_equal(steps, 0), "magma", step_norm),
                  panel(axes[row, 3], active.astype(np.uint8) + wrong, sign_cmap, sign_norm)]
        titles = ("Signed flux · FP64", "Signed FP32 − FP64", "Adjacent jump in residual", "Wrong FP32 sign · red")
        i, j = control
        for ax, title in zip(axes[row], titles, strict=True):
            ax.set_title(f"{kernel}\n{title}")
            ax.plot(x[j], y[i], marker="D", ms=4, mfc="white", mec="#19292d", linestyle="none")
    for column, img in enumerate(images[:3]):
        ticks = [-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1] if column == 0 else None
        fig.colorbar(img, ax=axes[:, column], location="bottom", shrink=0.9, pad=0.045, ticks=ticks)
    fig.suptitle(f"Signed occupancy flux on one edge · L/h = {length:g} · {args.device} · {len(x)} × {len(y)} queries\n"
                 "Diamonds mark the grazing slices. Red marks a sign opposite to the exact flux.")
    fig.savefig(folder / "occupancy-diagnostics.png", dpi=150)
    plt.close(fig)

    if args.maple:
        maple_spots(records, folder, args.maple)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, (kernel, (cut, control)) in zip(axes, cuts.items(), strict=True):
        if not cut:
            continue
        height = [entry["y"] for entry in cut]
        reference = "maple" if args.maple else "fp64"
        ax.plot(height, [entry[reference] for entry in cut], color="#183753", lw=2,
                label="Maple" if args.maple else "Warp FP64")
        ax.plot(height, [entry["fp32"] for entry in cut], color="#b64131", marker=".", ms=2, lw=0.8,
                label="Warp FP32")
        title = f"{kernel} · x/h = {cut[0]['x']:g}"
        if control:
            ax.axvline(control["y"], color="#687075", ls=":", lw=1)
            ax.plot(control["y"], control["fp32"], "D", ms=4, mfc="white", mec="#b64131")
            ax.plot(control["y"], control[reference], "D", ms=4, mfc="white", mec="#183753")
            if control["sample"] == "drivenSquare-13491":
                title += " · drivenSquare 13491"
        ax.axhline(0, color="#798083", lw=0.7)
        ax.set(title=title, xlabel="$y/h$", ylabel="Signed occupancy flux")
        ax.set_yscale("symlog", linthresh=1e-10)
        ax.grid(alpha=0.18)
        ax.legend()
    fig.suptitle(f"Grazing slices through the marked queries · L/h = {length:g} · {args.device}")
    fig.savefig(folder / "occupancy-grazing-slices.png", dpi=150)
    plt.close(fig)
    for filename, rows in (("occupancy-summary.csv", summary), ("occupancy-spots.csv", records)):
        with (folder / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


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
    if args.inventory:
        from straight_moments.edge_inventory import plot_inventory
        plot_inventory(args, low, high, folder)
        return
    if args.occupancy:
        plot_occupancy(args, low, high, folder)
        print(folder)
        return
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
    parser.add_argument("mode", choices=("measure", "plot", "overview", "resources", "field-resources"))
    parser.add_argument("--length", type=float, required=True)
    parser.add_argument("--nx", type=int, default=512)
    parser.add_argument("--ny", type=int, default=513)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("float32", "float64"))
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--inventory", action="store_true", help="Measure or plot basic per-edge term families")
    views.add_argument("--occupancy", action="store_true", help="Measure or plot the full signed occupancy flux")
    parser.add_argument("--timings-only", action="store_true", help="Record inventory scaling rates without storing fields")
    parser.add_argument("--term", help="Limit timing or resource measurements to one inventory row")
    parser.add_argument("--maple", help="Maple executable for localized plot diagnostics")
    parser.add_argument("--ptxas", help="Offline CUDA assembler for the resource report")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode in ("resources", "field-resources") and (not args.inventory or not args.device.startswith("cuda") or not args.precision):
        parser.error("resources requires --inventory, --precision and a CUDA device")
    if args.timings_only and (not args.inventory or args.mode != "measure"):
        parser.error("--timings-only applies to inventory measurement")
    if args.term:
        from straight_moments.edge_inventory import KINDS
        if not (args.timings_only or args.mode == "field-resources") or args.term not in KINDS:
            parser.error("--term requires an inventory row name and --timings-only or field-resources")
    if args.output is None:
        args.output = ROOT / "results/straight-moments" / ("inventory" if args.inventory else "occupancy-fields" if args.occupancy else "fields")
    if (not math.isfinite(args.length) or args.length <= 0 or args.nx < 2 or args.ny < 2
            or args.repeats < 1 or (args.mode == "measure" and args.precision is None)):
        parser.error("Use positive dimensions and length, and supply a precision for measurement")
    if args.mode == "overview":
        if not args.inventory:
            parser.error("overview requires --inventory")
        from straight_moments.edge_heatmaps import render_overview
        render_overview(args)
    else:
        (measure if args.mode in ("measure", "resources", "field-resources") else plot)(args)


if __name__ == "__main__":
    main()
