"""Measure the assembled planar moment components on the notebook's normalized grids."""
import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
from statistics import median
import subprocess
import shutil
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
from polygon_explorer import KERNELS, PRESETS, TERMS, maple_expression, validated_vertices

SHAPES = {"triangle": "Oblique triangle · sweep 28", "polygon": "Concave loop · reentrant corner"}
COMPONENTS = {label: ids for label, ids in TERMS.items() if ids[0] != 3}
VISCOSITY = {label: ids for label, ids in COMPONENTS.items() if ids[0] in (10, 11)}
QUADRATIC = {label: ids for label, ids in COMPONENTS.items() if ids[0] in (5, 8)}


def components(args):
    if args.viscosity:
        return VISCOSITY
    return QUADRATIC if args.quadratic else COMPONENTS


def vertices(shape):
    points, area = validated_vertices(PRESETS[SHAPES[shape]])
    return points if area > 0 else points[::-1].copy()


def grid(points, size):
    return [np.linspace(lo-1, hi+1, size, dtype=np.float32)
            for lo, hi in zip(points.min(axis=0), points.max(axis=0))]


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(args):
    import warp as wp
    from polygon_fields import contour, scalar_t, vec2
    from warpSPHCore.enumTypes import KernelFunctions
    dtype = np.float32 if scalar_t is wp.float32 else np.float64
    folder = args.output / f"{args.device.replace(':','-')}-{dtype.__name__}"
    folder.mkdir(parents=True, exist_ok=True)
    rates = []
    with wp.ScopedDevice(args.device):
        is_cuda = wp.get_device().is_cuda
        for shape in SHAPES:
            points = vertices(shape)
            edges = wp.array(np.stack((points, np.roll(points, -1, axis=0)), axis=1).astype(dtype), dtype=vec2)
            for size in args.sizes:
                x, y = [wp.array(a.astype(dtype), dtype=scalar_t) for a in grid(points, size)]
                out = wp.empty((size, size), dtype=scalar_t)
                for label, (term, component) in components(args).items():
                    for kernel in KERNELS:
                        inputs = [edges, x, y, KernelFunctions[kernel].value, term, component, False, shape == "triangle"]
                        wp.launch(contour, out.shape, inputs=inputs, outputs=[out])
                        if is_cuda:
                            wp.synchronize_device()
                            times = []
                            for _ in range(5):
                                start = perf_counter()
                                wp.launch(contour, out.shape, inputs=inputs, outputs=[out])
                                wp.synchronize_device()
                                times.append(perf_counter()-start)
                            elapsed = median(times)
                            rate = size*size/elapsed/1e6
                            rates.append(dict(shape=shape, component=label, kernel=kernel, side=size,
                                              launch_us=elapsed*1e6, million_query_elements_per_s=rate,
                                              million_query_edges_per_s=len(points)*rate))
                        if size == args.sizes[0]:
                            field = out.numpy()
                            if not np.isfinite(field).all():
                                raise ValueError(f"Nonfinite {shape} {label} {kernel}")
                            np.save(folder / f"{shape}-{term}-{component}-{kernel}.npy", field)
        if is_cuda:
            from straight_moments.edge_resources import capture
            capture(contour, wp.get_device(), 256, folder, shutil.which("ptxas"))
    if rates:
        write_rows(folder/"rates.csv", rates)


def compare(args):
    def point(p):
        return "[" + ",".join(str(Fraction(float(v))) for v in p) + "]"
    selected = components(args)
    expressions = {}
    samples = []
    source = ['read "maple/moment_reference.mpl":', 'Digits := 90:']
    for shape in SHAPES:
        points = vertices(shape)
        source.append(f'g := ["polygon",[[{",".join(map(point, points))}]]]:')
        for label, (term, component) in selected.items():
            for kernel in KERNELS:
                for device in ("cpu", "cuda-0"):
                    path = f"{shape}-{term}-{component}-{kernel}.npy"
                    low, high = [np.load(args.output/f"{device}-{dt}"/path) for dt in ("float32", "float64")]
                    x, y = grid(points, high.shape[0])
                    gap = np.abs(low.astype(np.float64)-high)
                    peak = float(np.max(np.abs(high)))
                    if not peak:
                        raise ValueError(f"Zero field peak for {path}")
                    probes = [
                        ("after", "max difference", gap.argmax(), low, high),
                        ("after", "peak magnitude", np.abs(high).argmax(), low, high),
                        ("after", "fixed probe", np.argmin(abs(y-.125))*len(x)+np.argmin(abs(x+.5)), low, high),
                    ]
                    if args.baseline is not None and label in QUADRATIC:
                        prior_low, prior_high = [np.load(args.baseline/f"{device}-{dt}"/path)
                                                for dt in ("float32", "float64")]
                        if prior_low.shape != high.shape or prior_high.shape != high.shape:
                            raise ValueError(f"Before and after grids differ for {path}")
                        prior_gap = np.abs(prior_low.astype(np.float64)-prior_high)
                        probes.append(("before", "max difference", prior_gap.argmax(), prior_low, prior_high))
                    for phase, probe, index, field_low, field_high in probes:
                        j, i = np.unravel_index(index, high.shape)
                        xy = point((x[i], y[j]))
                        expr = maple_expression(f'g,{xy},1,"{kernel}"', term, component)
                        key = (shape, expr)
                        if key not in expressions:
                            expressions[key] = len(expressions)
                            source.append(f'printf("REF %.40e\\n",evalf({expr})):')
                        samples.append(dict(shape=shape, component=label, kernel=kernel, device=device, phase=phase,
                                            probe=probe, x=float(x[i]), y=float(y[j]), peak=peak,
                                            fp32=float(field_low[j,i]), fp64=float(field_high[j,i]),
                                            reference_index=expressions[key]))
    script = args.output / "reference.mpl"
    script.write_text("\n".join(source+["quit:"]))
    run = subprocess.run([args.maple,"-q",str(script.resolve())],cwd=ROOT,capture_output=True,text=True,check=True)
    (args.output/"reference.log").write_text(run.stdout+run.stderr)
    refs = [float(line.split()[1]) for line in run.stdout.splitlines() if line.startswith("REF ")]
    if len(refs) != len(expressions) or "Error," in run.stdout+run.stderr:
        raise RuntimeError("Incomplete Maple matrix")
    for row in samples:
        row["maple"] = refs[row.pop("reference_index")]
        for precision in ("fp32", "fp64"):
            row[f"{precision}_percent_peak"] = 100*abs(row[precision]-row["maple"])/row["peak"]
    write_rows(args.output/"samples.csv", samples)
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    current = [row for row in samples if row["phase"] == "after"]
    levels = [0, .001, .01, .05, .1, max(.2, max(r["fp32_percent_peak"] for r in current))]
    colors = ListedColormap(["#e7f4ef", "#c5e5d9", "#91ceb7", "#5cb39e", "#ffcc84"])
    norm = BoundaryNorm(levels, colors.N)
    matrix = []
    fig, axes = plt.subplots(1, 2, figsize=(14, max(3.8, 0.36*len(selected))), layout="constrained", sharey=True)
    for ax, shape in zip(axes, SHAPES):
        data = np.array([[max(r["fp32_percent_peak"] for r in current if
                              (r["shape"],r["component"],r["kernel"]) == (shape,label,k))
                          for k in KERNELS] for label in selected])
        im = ax.imshow(data, norm=norm, cmap=colors, aspect="auto")
        ax.set_title(SHAPES[shape])
        ax.set_xticks(range(len(KERNELS)), [k.replace("Spline","") for k in KERNELS], rotation=35, ha="right")
        ax.set_yticks(range(len(selected)), selected)
        for (j,i), value in np.ndenumerate(data):
            matrix.append(dict(shape=shape, component=list(selected)[j], kernel=KERNELS[i],
                               fp32_percent_peak=value))
            ax.text(i,j,"<.001" if value < .001 else f"{value:.2g}", ha="center", va="center",
                    fontsize=8, color="#182c26", fontweight="bold" if value >= .1 else "normal")
    write_rows(args.output/"matrix.csv", matrix)
    fig.colorbar(im, ax=axes, label="Absolute error / grid peak (%)", ticks=levels)
    fig.suptitle("Closed-element moments · largest sampled FP32 error against Maple across CPU and CUDA")
    fig.savefig(args.output/"matrix.png", dpi=145)
    plt.close(fig)
    trace_checks(args.output)
    if args.baseline is not None:
        plot_quadratic_change(args.baseline, args.output)


def plot_quadratic_change(baseline, output):
    """Matched pre/post FP32 error fields with one FP64 scale per component."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    runs = (("CPU before", baseline, "cpu"), ("CPU after", output, "cpu"),
            ("CUDA before", baseline, "cuda-0"), ("CUDA after", output, "cuda-0"))

    def fields(root, device, name):
        return tuple(np.load(root/f"{device}-{precision}"/name) for precision in ("float32", "float64"))

    rows = []
    for label, (term, component) in QUADRATIC.items():
        for shape in SHAPES:
            for kernel in KERNELS:
                name = f"{shape}-{term}-{component}-{kernel}.npy"
                candidate = np.load(output/"cpu-float64"/name)
                scale = float(np.max(np.abs(candidate)))
                for launch, root, device in runs:
                    fp32, fp64 = fields(root, device, name)
                    if fp32.shape != candidate.shape or fp64.shape != candidate.shape:
                        raise ValueError(f"Before and after grids differ for {name}")
                    error = 100*np.abs(fp32.astype(np.float64)-fp64)/scale
                    rows.append(dict(shape=shape, component=label, kernel=kernel, launch=launch,
                                     peak=scale, max_percent_peak=float(np.max(error))))
    write_rows(output/"quadratic-before-after.csv", rows)

    fig, axes = plt.subplots(len(QUADRATIC), len(runs), figsize=(11, 8.5),
                             layout="constrained", sharex=True, sharey=True)
    points = vertices("triangle")
    contour = np.vstack((points, points[0]))
    for row, (label, (term, component)) in enumerate(QUADRATIC.items()):
        name = f"triangle-{term}-{component}-Wendland6.npy"
        reference = np.load(output/"cpu-float64"/name)
        x, y = grid(points, reference.shape[0])
        extent = (x[0], x[-1], y[0], y[-1])
        for col, (launch, root, device) in enumerate(runs):
            low, high = fields(root, device, name)
            error = 100*np.abs(low.astype(np.float64)-high)/np.max(np.abs(reference))
            ax = axes[row, col]
            im = ax.imshow(np.maximum(error, 1e-5), origin="lower", extent=extent,
                           norm=LogNorm(vmin=1e-5, vmax=.3), cmap="magma")
            ax.plot(*contour.T, color="white", linewidth=.7)
            ax.text(.96, .94, f"{error.max():.3g}%", color="white", va="top", ha="right",
                    transform=ax.transAxes, fontsize=9)
            if row == 0:
                ax.set_title(launch)
            if col == 0:
                ax.set_ylabel("Trace" if term == 5 else ("$L_{xx}$", "$L_{xy}$", "$L_{yy}$")[component])
    fig.suptitle("Wendland6 quadratic Laplacian on the oblique triangle")
    fig.colorbar(im, ax=axes, label="FP32–FP64 absolute difference / field peak (%)")
    fig.savefig(output/"quadratic-before-after.png", dpi=160)
    plt.close(fig)


def trace_checks(output):
    """The signed projected trace plus the independent scalar field must vanish."""
    rows = []
    for folder in sorted(output.glob("*-float*")):
        for shape in SHAPES:
            for kernel in KERNELS:
                paths = [folder/f"{shape}-{term}-{component}-{kernel}.npy"
                         for term, component in ((10, 0), (10, 2), (11, 0))]
                if not all(path.is_file() for path in paths):
                    continue
                xx, yy, morris = (np.load(path).astype(np.float64) for path in paths)
                peak = float(np.max(np.abs(morris)))
                residual = float(np.max(np.abs(xx+yy+morris)))
                wrong_sign = max(0.0, float(xx.max()), float(yy.max()), float(-morris.min()))
                rows.append(dict(run=folder.name, shape=shape, kernel=kernel, morris_peak=peak,
                                 max_absolute_residual=residual, residual_percent_peak=100*residual/peak,
                                 wrong_sign_percent_peak=100*wrong_sign/peak))
    if rows:
        write_rows(output/"trace.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure","compare"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=[129])
    terms = parser.add_mutually_exclusive_group()
    terms.add_argument("--viscosity", action="store_true", help="measure only projected viscosity and scalar Morris")
    terms.add_argument("--quadratic", action="store_true", help="measure only the quadratic Laplacian")
    parser.add_argument("--output", type=Path, default=ROOT/"results/planar-moment-matrix")
    parser.add_argument("--baseline", type=Path, help="compare quadratic Laplacian grids measured at the same size")
    parser.add_argument("--maple", default=str(Path.home()/"maple2026/bin/maple"))
    args = parser.parse_args()
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve()/"warp-cache"))
    (measure if args.mode=="measure" else compare)(args)
