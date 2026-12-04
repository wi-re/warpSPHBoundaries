"""Plot the measured wall-SDF accuracy, stencil failure, and CUDA cost."""

import argparse
import csv
from fractions import Fraction
import json
from math import ceil, hypot
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter


ROOT = Path(__file__).resolve().parents[1]
DIVISORS = (2, 4, 8, 16, 32, 64)
DX = 2 / 128
SHAPES = {"box": ("Obstacle box", "#167A86"), "naca2412": ("NACA 2412", "#B64431")}
PRECISIONS = ("float32", "float64")
INK = "#19293D"
SECONDARY = "#475971"
SURFACE = "#F5F8FC"
GRID = "#DCE5EF"
STENCIL = "#6956AC"
FORWARD_Y = re.compile(r"^forward y Reference\(gap=([^,]+), nx=([^,]+), ny=([^,]+),", re.M)


def read_sweep(root):
    sweep = {}
    for shape in SHAPES:
        for precision in PRECISIONS:
            data = []
            for divisor in DIVISORS:
                directory = root / precision / shape / f"dx-over-{divisor}"
                summary = json.loads((directory / "summary.json").read_text())
                with (directory / "throughput.csv").open(newline="") as stream:
                    large = max(csv.DictReader(stream), key=lambda row: int(row["endpoint_evaluations"]))
                data.append(summary["accuracy"]["all"] | {
                    "memory_mib": summary["grid_bytes"] / 2**20,
                    "bake_ms": summary["bake_cuda_ms"],
                    "query_rate": float(large["million_endpoints_per_s"]),
                })
            sweep[shape, precision] = data
    return sweep


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": SECONDARY, "axes.edgecolor": GRID, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
        "axes.titleweight": "bold", "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })


def heading(fig, title, subtitle, *, subtitle_y=0.900):
    fig.text(0.055, 0.954, title, fontsize=23, fontweight="bold", va="top")
    fig.text(0.055, subtitle_y, subtitle, fontsize=11, color=SECONDARY, va="top")


def legend(fig, y, *, connect_float32):
    handles = [Line2D([], [], color=color, lw=2.8, label=name) for name, color in SHAPES.values()]
    handles += [Line2D([], [], color=SECONDARY, ls="--" if connect_float32 else "None", lw=1.4,
                       marker="o", markerfacecolor="white", label="FP32"),
                Line2D([], [], color=SECONDARY, lw=2, label="FP64")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.050, y), frameon=False,
               ncol=4, columnspacing=2.3, handlelength=2.1)


def trend(ax, sweep, key, title, ylabel, *, log=False, connect_float32=False):
    for shape, (_, color) in SHAPES.items():
        for precision in reversed(PRECISIONS):
            low = precision == "float32"
            values = [row[key] for row in sweep[shape, precision]]
            ax.plot(DIVISORS, values, color=color, lw=1.4 if low else 2.25,
                    ls=("--" if connect_float32 else "None") if low else "-",
                    marker="o" if low else None, ms=5.7, mfc="white", mew=1.35, zorder=4 if low else 3)
    ax.set_title(title, loc="left", pad=10)
    ax.set_xlabel("Grid spacing / Δx")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xlim(1.75, 74)
    ax.set_xticks(DIVISORS, [f"1/{d}" for d in DIVISORS])
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, linewidth=0.85)
    ax.tick_params(length=0, pad=5)


def mark_endpoint(ax, sweep, key, label_format, offset):
    value = sweep["naca2412", "float64"][-1][key]
    ax.annotate(label_format.format(value), (64, value), xytext=offset, textcoords="offset points", ha="right",
                color=SHAPES["naca2412"][1], fontsize=9, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.4), zorder=5)


def read_contour(foil):
    payload = (foil / "maple-input.mpl").read_text().split("reportPolygonContacts(", 1)[1]
    contour_text = payload.split("]],", 1)[0] + "]]"
    contour = [tuple(float(Fraction(v)) for v in pair) for pair in
               re.findall(r"\[([-\d/]+),([-\d/]+)\]", contour_text)]
    if len(contour) < 3:
        raise ValueError("The Maple input contains no airfoil contour")
    return contour


def read_stencil(root):
    foil = root / "float64" / "naca2412"
    with (foil / "dx-over-64" / "accuracy.csv").open(newline="") as stream:
        row = max((r for r in csv.DictReader(stream) if r["impulse_error"]),
                  key=lambda r: float(r["impulse_error"]))
    contour = read_contour(foil)
    match = FORWARD_Y.search((root / "stencil-trace.log").read_text())
    if match is None:
        raise ValueError("The forward-y Maple result is missing from the stencil trace")
    return row, contour, tuple(map(float, match.groups()))


def plot_stencil(ax, notes, root):
    row, contour, forward = read_stencil(root)
    x, y = float(row["x"]), float(row["y"])
    points = [((a-x)/DX, (b-y)/DX) for a, b in [*contour, contour[0]]]
    ax.fill(*zip(*points), color="#E7EDF5", zorder=0)
    ax.plot(*zip(*points), color=SECONDARY, lw=1.45)
    gap = float(row["exact_gap"]) / DX
    normal = (float(row["exact_nx"]), float(row["exact_ny"]))
    estimate = (float(row["nx"]), float(row["ny"]))
    upper_gap, upper_nx, upper_ny = forward
    upper_gap /= DX
    h = 1 / 64
    lower = (-gap*normal[0], -gap*normal[1])
    upper = (-upper_gap*upper_nx, h - upper_gap*upper_ny)
    exact_color = SHAPES["box"][1]
    grid_color = SHAPES["naca2412"][1]
    ax.plot([0, upper[0]], [h, upper[1]], ls=(0, (3, 3)), lw=1.2, color=STENCIL)
    for point, color in ((lower, exact_color), (upper, STENCIL)):
        ax.scatter(*point, s=39, facecolor="white", edgecolor=color, linewidth=1.6, zorder=6)
    for direction, color in ((normal, exact_color), (estimate, grid_color)):
        arrow_end = tuple(0.101*v / hypot(*direction) for v in direction)
        ax.annotate("", arrow_end, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=13), zorder=4)
    ax.scatter(0, 0, s=18, color=INK, zorder=7)
    ax.scatter(0, h, s=24, facecolor="white", edgecolor=STENCIL, linewidth=1.4, zorder=7)
    ax.annotate("Forward y sample", (0, h), xytext=(0.14, 0.157), color=STENCIL,
                arrowprops=dict(arrowstyle="-", color=STENCIL, lw=0.9), fontsize=9)
    ax.annotate("Query", (0, 0), xytext=(-0.22, -0.029), color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.9), fontsize=9)
    ax.set(xlim=(-0.48, 0.51), ylim=(-0.20, 0.23), aspect="equal",
           xlabel="x offset / Δx", ylabel="y offset / Δx")
    ax.set_title("Trailing-edge stencil at Δx/64", loc="left", pad=10)
    ax.tick_params(length=0, pad=5)
    ax.grid(color=GRID, linewidth=0.7, zorder=-1)
    ax.set_axisbelow(True)

    notes.set_axis_off()
    notes.text(0, 0.92, f"{float(row['angle_deg']):.0f}°", color=grid_color, fontsize=30, weight="bold",
               transform=notes.transAxes, va="top")
    notes.text(0, 0.72, "Normal error at the interior query", color=SECONDARY, transform=notes.transAxes)
    notes.text(0, 0.59, "The query is nearest the lower wall.\nThe forward y sample is nearest the upper wall.",
               transform=notes.transAxes, linespacing=1.45)
    for index, (label, color) in enumerate((("Maple normal", exact_color), ("Grid normal", grid_color),
                                            ("Forward sample to nearest wall", STENCIL))):
        height = 0.445 - index*0.09
        notes.plot([0.005, 0.070], [height, height], color=color, lw=2, transform=notes.transAxes)
        notes.text(0.09, height, label, va="center", transform=notes.transAxes, fontsize=9)
    actual = hypot(float(row["dvx"]), float(row["dvy"]))
    expected = float(row["exact_impulse"])
    notes.text(0, 0.10, f"Velocity correction  {expected:.2f} → {actual:g}", color=grid_color,
               transform=notes.transAxes, fontweight="bold")
    notes.text(0, 0.022, "Maple to grid, per unit incident speed", color=SECONDARY, transform=notes.transAxes,
               fontsize=9)


def plot_accuracy(root, sweep):
    fig = plt.figure(figsize=(14.3, 10.0))
    heading(fig, "Signed-distance grid accuracy", "Maximum error against Maple over the box and airfoil probes")
    legend(fig, 0.869, connect_float32=False)
    top = fig.add_gridspec(1, 3, left=0.075, right=0.967, bottom=0.526, top=0.783, wspace=0.38)
    gap, angle, impulse = [fig.add_subplot(top[0, i]) for i in range(3)]
    trend(gap, sweep, "max_gap_error_dx", "Signed gap", "Absolute error / Δx", log=True)
    trend(angle, sweep, "max_angle_deg", "Wall normal", "Angular error (degrees)")
    trend(impulse, sweep, "max_impulse_error", "No-penetration impulse", "Velocity-correction error")
    angle.set_ylim(0, 185)
    angle.set_yticks([0, 45, 90, 135, 180])
    angle.axhline(90, color="#A8B4C4", ls=(0, (3, 3)), lw=1.0)
    angle.text(2.05, 93.6, "Opposed beyond 90°", color=SECONDARY, fontsize=8)
    impulse.set_ylim(0, 2.19)
    mark_endpoint(gap, sweep, "max_gap_error_dx", "{:.5f} Δx", (-8, 10))
    mark_endpoint(angle, sweep, "max_angle_deg", "{:.0f}°", (-7, -17))
    mark_endpoint(impulse, sweep, "max_impulse_error", "{:.2f}", (-7, 10))

    lower = fig.add_gridspec(1, 2, left=0.075, right=0.965, bottom=0.086, top=0.411,
                             width_ratios=(1.55, 1), wspace=0.18)
    plot_stencil(fig.add_subplot(lower[0, 0]), fig.add_subplot(lower[0, 1]), root)
    fig.text(0.055, 0.028,
             "Angular and impulse errors use probes with a unique Maple contact normal. "
             "FP32 markers and FP64 lines overlap at most spacings.", color=SECONDARY, fontsize=9)
    fig.savefig(root / "sdf-accuracy.png", dpi=170)
    plt.close(fig)


def plot_cost(root, sweep):
    fig = plt.figure(figsize=(14.3, 5.1))
    heading(fig, "CUDA cost of the signed-distance grid",
            "One scalar grid per body and a warm query with the impulse included", subtitle_y=0.855)
    legend(fig, 0.793, connect_float32=True)
    layout = fig.add_gridspec(1, 3, left=0.075, right=0.967, bottom=0.19, top=0.650, wspace=0.42)
    memory, bake, query = [fig.add_subplot(layout[0, i]) for i in range(3)]
    trend(memory, sweep, "memory_mib", "Storage", "Scalar grid per body (MiB)", log=True, connect_float32=True)
    trend(bake, sweep, "bake_ms", "One-time grid bake", "CUDA time (ms)", log=True, connect_float32=True)
    trend(query, sweep, "query_rate", "Query throughput", "Million queries/s", log=True, connect_float32=True)
    query.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    query.yaxis.set_minor_formatter(NullFormatter())
    query.set_yticks([10_000, 20_000, 40_000, 80_000])
    fig.text(0.055, 0.041,
             "RTX PRO 6000 Blackwell. Throughput uses 1,048,576-query batches and synchronized wall time.",
             color=SECONDARY, fontsize=9)
    fig.savefig(root / "sdf-cost.png", dpi=170)
    plt.close(fig)


def read_contact_sides(root):
    sweep = {}
    for shape in SHAPES:
        for precision in PRECISIONS:
            series = []
            for divisor in DIVISORS:
                directory = root / precision / shape / f"dx-over-{divisor}"
                with (directory / "accuracy.csv").open(newline="") as stream:
                    angles = [(float(row["exact_gap"])/DX, float(row["angle_deg"]))
                              for row in csv.DictReader(stream) if row["angle_deg"]]
                series.append({
                    "exterior": max(a for d, a in angles if d > 0),
                    "exterior_clearance": max(a for d, a in angles if d >= 1/32),
                    "interior": max(a for d, a in angles if d < 0),
                })
            sweep[shape, precision] = series
    return sweep


def plot_contact_sides(root):
    sweep = read_contact_sides(root)
    fig = plt.figure(figsize=(14.3, 5.1))
    heading(fig, "Wall-normal error outside and inside the solid",
            "Maximum angular error grouped by the signed gap from Maple", subtitle_y=0.855)
    legend(fig, 0.793, connect_float32=False)
    layout = fig.add_gridspec(1, 3, left=0.075, right=0.967, bottom=0.19, top=0.650, wspace=0.35)
    panels = (("exterior", "Exterior · d > 0", (-7, 10)),
              ("exterior_clearance", "Exterior · d ≥ Δx/32", (-7, 10)),
              ("interior", "Interior · d < 0", (-7, -17)))
    for i, (key, title, offset) in enumerate(panels):
        ax = fig.add_subplot(layout[0, i])
        trend(ax, sweep, key, title, "Angular error (degrees)" if i == 0 else "")
        ax.set_ylim(-3, 185)
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.axhline(90, color="#A8B4C4", ls=(0, (3, 3)), lw=1.0)
        mark_endpoint(ax, sweep, key, "{:.2f}°" if key == "exterior_clearance" else "{:.0f}°", offset)
    fig.text(0.055, 0.041,
             "The middle panel separates exterior samples with clearance from samples close to the contour. "
             "All panels use unique Maple normals.", color=SECONDARY, fontsize=9)
    fig.savefig(root / "sdf-contact-sides.png", dpi=170)
    plt.close(fig)


def plot_airfoil_regions(root):
    regions = {"leading_edge": ("Leading edge", "#167A86"),
               "mid_chord": ("Mid-chord", "#6956AC"), "trailing_edge": ("Trailing edge", "#B64431")}
    series = {side: {region: [] for region in regions} for side in ("Exterior", "Interior")}
    foil = root / "float64" / "naca2412"
    for divisor in DIVISORS:
        with (foil / f"dx-over-{divisor}" / "accuracy.csv").open(newline="") as stream:
            angles = [(row["region"], float(row["exact_gap"]), float(row["angle_deg"]))
                      for row in csv.DictReader(stream) if row["angle_deg"]]
        for side, sign in (("Exterior", 1), ("Interior", -1)):
            for region in regions:
                values = sorted(a for name, d, a in angles if name == region and sign*d > 0)
                series[side][region].append((values[-1], values[ceil(0.95*len(values)) - 1]))

    fig = plt.figure(figsize=(13, 5.7))
    heading(fig, "Where the NACA 2412 normal errors occur",
            "FP64 wall-normal errors against Maple, grouped by probe location and side of the airfoil",
            subtitle_y=0.862)
    legend_items = [Line2D([], [], color=color, lw=2.6, label=label) for label, color in regions.values()]
    legend_items += [Line2D([], [], color=SECONDARY, lw=2, label="Maximum"),
                     Line2D([], [], color=SECONDARY, lw=1.6, ls="--", label="95th percentile")]
    fig.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(0.050, 0.806), ncol=5,
               frameon=False, handlelength=2.3, columnspacing=2)
    layout = fig.add_gridspec(1, 2, left=0.089, right=0.965, bottom=0.195, top=0.677, wspace=0.28)
    for index, (side, by_region) in enumerate(series.items()):
        ax = fig.add_subplot(layout[0, index])
        for region, (_, color) in regions.items():
            maxima, percentile = zip(*by_region[region])
            ax.plot(DIVISORS, maxima, color=color, lw=2.2, marker="o", ms=4.5, mfc="white", zorder=3)
            ax.plot(DIVISORS, percentile, color=color, lw=1.6, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set(xlim=(1.75, 75), ylim=(-0.0007, 210), xlabel="Grid spacing / Δx")
        ax.set_title(f"{side} probes", loc="left", pad=11)
        ax.set_xticks(DIVISORS, [f"1/{d}" for d in DIVISORS])
        ax.set_yticks([0, 0.01, 0.1, 1, 10, 100], ["0", "0.01", "0.1", "1", "10", "100"])
        ax.set_ylabel("Angular error (degrees)" if index == 0 else "")
        ax.grid(axis="y", color=GRID, linewidth=0.85)
        ax.tick_params(length=0, pad=5)
    fig.text(0.055, 0.042,
             "Each region uses targeted geometry probes. The percentiles describe those probes.",
             color=SECONDARY, fontsize=9)
    fig.savefig(root / "sdf-airfoil-regions.png", dpi=170)
    plt.close(fig)


def paint_spatial_probes(ax, contour, probes, cmap, norm, *, size):
    ax.fill(*zip(*contour), facecolor="#E9EEF4", edgecolor=SECONDARY, lw=1.0, zorder=2)
    ordered = sorted(probes)
    for marker, interior in (("o", False), ("D", True)):
        angles, x, y = zip(*((a, x, y) for a, x, y, d in ordered if (d < 0) == interior))
        ax.scatter(x, y, c=angles, cmap=cmap, norm=norm, marker=marker,
                   s=size, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)
    ax.set_xlabel("x from leading edge / Δx")
    ax.set_ylabel("y / Δx")


def plot_airfoil_spatial(root):
    foil = root / "float64" / "naca2412"
    outline = read_contour(foil)
    leading_x = min(x for x, _ in outline)
    contour = [((x-leading_x)/DX, y/DX) for x, y in outline]
    span = max(y for _, y in contour) - min(y for _, y in contour)
    bins = (0, 0.01, 0.1, 1, 5, 15, 45, 90, 180)
    cmap = ListedColormap(("#B5DCE8", "#78BACC", "#4E99B5", "#687DAE",
                           "#825F9F", "#A84D82", "#BE464C", "#841E31"))
    norm = BoundaryNorm(bins, cmap.N)

    fig = plt.figure(figsize=(14.3, 9.2))
    heading(fig, "Where the normal errors sit on the airfoil",
            f"NACA 2412 · chord 0.5 length units = 32 Δx · vertical span {span:.2f} Δx · FP64")
    handles = [Line2D([], [], color="none", marker=marker, markerfacecolor=SECONDARY,
                      markeredgecolor="white", markersize=7, label=label)
               for marker, label in (("o", "Exterior probe"), ("D", "Interior probe"))]
    handles.append(Line2D([], [], color=SECONDARY, ls="--", label="Trailing-edge zoom"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.051, 0.863), frameon=False,
               ncol=3, columnspacing=2.1, handlelength=2)
    layout = fig.add_gridspec(2, 2, left=0.067, right=0.976, top=0.777, bottom=0.182,
                             width_ratios=(2.35, 1), hspace=0.49, wspace=0.24)
    zoom_x, zoom_y = (29.5, 33.4), (-1.30, 1.47)
    for i, divisor in enumerate((8, 64)):
        with (foil / f"dx-over-{divisor}" / "accuracy.csv").open(newline="") as stream:
            probes = [(float(r["angle_deg"]), (float(r["x"]) - leading_x)/DX,
                       float(r["y"])/DX, float(r["exact_gap"]))
                      for r in csv.DictReader(stream) if r["angle_deg"]]
        full = fig.add_subplot(layout[i, 0])
        zoom = fig.add_subplot(layout[i, 1])
        paint_spatial_probes(full, contour, probes, cmap, norm, size=16)
        paint_spatial_probes(zoom, contour, probes, cmap, norm, size=31)
        full.set_title(f"Δx/{divisor} grid · full airfoil", loc="left", pad=10)
        zoom.set_title(f"Δx/{divisor} grid · trailing edge", loc="left", pad=10)
        full.set(xlim=(-1.5, 33.8), ylim=(-3.7, 3.9))
        zoom.set(xlim=zoom_x, ylim=zoom_y)
        full.set_xticks((0, 4, 8, 12, 16, 20, 24, 28, 32))
        zoom.set_xticks((30, 31, 32, 33))
        full.add_patch(Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0],
                                 fill=False, edgecolor=SECONDARY, linewidth=1.15, linestyle="--", zorder=4))
        if i == 0:
            full.annotate("", (32, -3.08), xytext=(0, -3.08),
                          arrowprops=dict(arrowstyle="<->", color=SECONDARY, lw=1))
            full.text(16, -2.97, "32 Δx chord", ha="center", va="bottom", fontsize=9, color=SECONDARY)
        if divisor == 64:
            angle, x, y, gap = max(p for p in probes if p[-1] < 0)
            zoom.scatter(x, y, s=110, facecolor="none", edgecolor=INK, linewidth=1.25, zorder=5)
            zoom.annotate(f"{angle:.0f}° inside", (x, y), xytext=(0.05, 0.91), textcoords="axes fraction",
                          arrowprops=dict(arrowstyle="-", color=INK, lw=0.85), fontsize=9, zorder=6,
                          bbox=dict(facecolor="white", edgecolor="none", pad=1.8))

    bar_axis = fig.add_axes((0.29, 0.088, 0.46, 0.024))
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_axis,
                           orientation="horizontal", ticks=bins, spacing="uniform")
    colorbar.set_label("Normal error against Maple (degrees)", labelpad=4)
    colorbar.ax.set_xticklabels([f"{edge:g}°" for edge in bins])
    colorbar.ax.tick_params(length=0, pad=3)
    fig.text(0.055, 0.026, "Markers show sampled positions. Both views use equal x and y scales.",
             fontsize=9, color=SECONDARY)
    fig.savefig(root / "sdf-airfoil-spatial.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "step13-sdf-grid")
    args = parser.parse_args()
    style()
    sweep = read_sweep(args.results)
    plot_accuracy(args.results, sweep)
    plot_cost(args.results, sweep)
    plot_contact_sides(args.results)
    plot_airfoil_regions(args.results)
    plot_airfoil_spatial(args.results)


if __name__ == "__main__":
    main()
