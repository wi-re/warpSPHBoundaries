"""Render term-by-kernel overviews from the measured edge inventory CSVs."""
import csv
import os

from plot_straight_edge_fields import field_key
from straight_moments.edge_inventory import GEOMETRY, KERNELS, PROFILES


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw_map(folder, name, title, subtitle, values, unit, limits, palette, context):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter

    fig = plt.figure(figsize=(9.6, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[13, 1.3, 0.42], hspace=0.14)
    cmap = plt.get_cmap(palette).copy()
    cmap.set_bad("#eef1f4")
    norm = LogNorm(*limits, clip=True)
    fig.suptitle(f"{title}\n{context}", fontsize=15, fontweight="bold")

    def cell_label(value):
        if np.isnan(value):
            return "—"
        if value == 0:
            return "0"
        if value >= 10000:
            return f"{value / 1000:.3g}k"
        if value >= 100:
            return f"{value:,.0f}"
        return f"{value:.2g}"

    def panel(ax, keys, columns, rows, links):
        data = np.array([[values.get(key, np.nan) for key in row] for row in keys])
        im = ax.imshow(np.ma.masked_less_equal(data, 0), norm=norm, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(columns)), columns)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), rows)
        ax.tick_params(length=0, pad=5, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i, j), value in np.ndenumerate(data):
            rgba = im.to_rgba(value) if value > 0 else (1, 1, 1, 1)
            lightness = np.dot(rgba[:3], [0.2126, 0.7152, 0.0722])
            ax.text(j, i, cell_label(value), ha="center", va="center", fontsize=9,
                    color="#171e24" if lightness > 0.51 else "white", url=links[i][j])
        return im

    axes = fig.add_subplot(grid[0])
    axes.set_title(subtitle, fontsize=10, loc="left", pad=15)
    keys = [[field_key(kind, kernel) for kernel in KERNELS] for kind, _ in PROFILES]
    links = [[f"{kernel}-{1 + i // 5}.png" for kernel in KERNELS] for i in range(len(PROFILES))]
    im = panel(axes, keys, [k.removesuffix("Spline") for k in KERNELS],
               [label for _, label in PROFILES], links)
    panel(fig.add_subplot(grid[1]), [[kind for kind, _ in GEOMETRY]],
          [label for _, label in GEOMETRY], ["Geometry only"], [["geometry-1.png"] * len(GEOMETRY)])
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[2]), orientation="horizontal", extend="both")
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: cell_label(v)))
    bar.set_label(unit)
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{name}.{ext}", dpi=145)
    plt.close(fig)


def render_overview(args):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")

    device = args.device.replace(":", "-")
    length = f"length-{args.length:g}"
    folder = args.output / f"plots-{device}-{length}"
    summary = read_rows(folder / "summary.csv")
    spots = read_rows(folder / "spots.csv")
    rates = {}
    timings = {}
    dimensions = set()
    for precision in ("float32", "float64"):
        rows = read_rows(args.output / f"{device}-{precision}" / f"{length}-timing.csv")
        timings[precision] = {r["field"]: r for r in rows}
        rates[precision] = {r["field"]: float(r["million_per_second"]) for r in rows}
        dimensions.update((r["nx"], r["ny"]) for r in rows)
    if len(dimensions) != 1:
        raise ValueError("The overview requires matched timing grids")
    nx, ny = dimensions.pop()
    context = f"{args.device}   ·   {nx} × {ny} queries   ·   edge length {args.length:g} h"
    report = [f"# Straight-edge heatmaps on {args.device}", "", context, "",
              "Rows are edge terms and columns are kernels. Geometry-only terms appear once below each matrix. "
              "Open a linked heatmap and select a number to see its spatial field. Gray cells show zero (0) or a missing measurement (—).", ""]
    fields = {r["field"]: float(r["max_abs_over_peak"]) * 100 for r in summary}
    gap_map = ("precision-gap", "Peak FP32–FP64 disagreement",
             "Maximum absolute grid difference divided by the peak magnitude of that field in FP64.",
             fields, "Percent of maximum |FP64| on this grid", (1e-6, 1), "magma")
    maps = []
    errors = {}
    for r in spots:
        if r.get("fp32_error"):
            key = field_key(r["kind"], r["kernel"])
            errors[key] = max(errors.get(key, 0), float(r["fp32_error"]))
    if errors:
        peaks = {r["field"]: float(r["peak_fp64"]) for r in summary}
        sampled = {key: 100 * error / peaks[key] for key, error in errors.items() if peaks[key] > 0}
        maps.append(("maple-peak", "FP32 error against Maple",
                     "Maximum over sampled points, divided by each field’s FP64 grid peak.",
                     sampled, "Percent of maximum |FP64| on this grid", (1e-6, 1), "magma"))
    maps.append(gap_map)
    if errors:
        maps.append(("maple-error", "Absolute FP32 error against Maple",
                     "Maximum absolute difference at the checked coordinates, in each term’s unit-support units.",
                     errors, "Absolute sampled error", (1e-10, 1e-2), "magma"))
    for precision, label in (("float32", "FP32"), ("float64", "FP64")):
        maps.append((f"throughput-{label.lower()}", f"{label} throughput",
                     "Median warmed rate over the full grid, including support misses.",
                     rates[precision], "Million query–edge evaluations per second", (1, 1e5), "viridis"))

    speed_ratio = {key: rate / rates["float64"][key] for key, rate in rates["float32"].items()}
    maps.insert(0, ("speed-ratio", "FP32 / FP64 throughput", "Ratio of warmed wall-time rates on the same grid, including support misses.",
                    speed_ratio, "Speed ratio (×)", (0.5, 100), "viridis"))
    if errors:
        worst = {}
        for r in spots:
            key = field_key(r["kind"], r["kernel"])
            if r.get("fp32_error") and (key not in worst or float(r["fp32_error"]) > float(worst[key]["fp32_error"])):
                worst[key] = r
        local = {key: 100 * float(r["fp32_error"]) / abs(float(r["maple"]))
                 for key, r in worst.items() if float(r["maple"])}
        maps.insert(1, ("maple-local", "FP32 error at the sampled point", "At the largest sampled absolute error in each field. A zero Maple value has no relative error.",
                        local, "Percent of |Maple value at that point|", (1e-6, 100), "magma"))
    for name, title, subtitle, values, unit, limits, palette in maps:
        draw_map(folder, name, title, subtitle, values, unit, limits, palette, context)
        report.extend([f"## {title}", "", f"[![{title}]({name}.png)]({name}.svg)", ""])
    if not errors:
        report.extend(["Maple comparisons are pending.", ""])
    report.extend(["## Spatial fields", ""])
    for page in range(0, len(PROFILES), 5):
        first, last = PROFILES[page][1], PROFILES[min(page + 4, len(PROFILES) - 1)][1]
        links = " · ".join(f"[{k}]({k}-{1 + page // 5}.png)" for k in KERNELS)
        report.append(f"- {first} through {last} — {links}")
    report.extend(["- [Geometry-only fields](geometry-1.png)", "",
                   "[Grid measurements](summary.csv) · [Maple samples](spots.csv) · "
                   + " · ".join(f"[{p} timings](../{device}-{p}/{length}-timing.csv)" for p in rates)])
    from straight_moments.edge_report import write_html
    write_html(folder, args, context, maps, spots, summary, timings)
    report[2:2] = ["[Open the HTML report](index.html)", ""]
    (folder / "index.md").write_text("\n".join(report) + "\n")
