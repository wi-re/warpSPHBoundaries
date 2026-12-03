"""Compare the Wendland6 normal–normal Laplacian flux on an archived edge grid."""
import argparse
from fractions import Fraction
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELD = "lap_nn-Wendland6"


def archive_grid(before, device, precision):
    with np.load(before / f"{device}-{precision}" / "length-1.npz") as data:
        return tuple(data[key].copy() for key in ("x", "y", "upper", FIELD))


def measure(args):
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    from warpSPHBoundaries.fluxbridge.types.geometry import vec2
    from straight_moments.edge_inventory import KINDS, grid_kernel

    device = args.device.replace(":", "-")
    xs, ys, uppers, _ = archive_grid(args.before, device, scalar_t.__name__)
    dtype = np.float32 if scalar_t is wp.float32 else np.float64
    heights = wp.array(ys.astype(dtype), dtype=scalar_t, device=args.device)
    segments = wp.array(np.column_stack((-xs, uppers)).astype(dtype), dtype=vec2, device=args.device)
    out = wp.empty((len(ys), len(xs)), dtype=scalar_t, device=args.device)
    wp.launch(grid_kernel(), out.shape,
              inputs=[heights, segments, KernelFunctions.Wendland6.value, KINDS.index("lap_nn")],
              outputs=[out], device=args.device)
    actual = out.numpy()
    if not np.isfinite(actual).all():
        raise ValueError("The measured edge field is nonfinite.")
    np.save(args.output / f"edge-nn-{device}-{scalar_t.__name__}.npy", actual)


def compare(args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    source = ['read "maple/49_edge_inventory.mpl":', 'Digits := 100:']
    summary = []
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, layout="constrained", figsize=(8, 5.5))
    for row, device in zip(axes, ("cpu", "cuda-0"), strict=True):
        xs, ys, upper, low_before = archive_grid(args.before, device, "float32")
        x64, y64, upper64, high_before = archive_grid(args.before, device, "float64")
        if not all(np.array_equal(a, b) for a, b in ((xs, x64), (ys, y64), (upper, upper64))):
            raise ValueError(f"Archived input grids differ across precisions on {device}.")
        low_after, high_after = (np.load(args.output / f"edge-nn-{device}-{precision}.npy")
                                  for precision in ("float32", "float64"))
        peak = np.max(np.abs(high_after))
        fields = (("before", low_before, high_before), ("after", low_after, high_after))
        for ax, (phase, low, high) in zip(row, fields, strict=True):
            err = 100 * np.abs(low.astype(np.float64) - high) / peak
            i, j = np.unravel_index(err.argmax(), err.shape)
            d, lo, hi = (str(Fraction(float(v))) for v in (ys[i], -xs[j], upper[j]))
            label = f"{device} {phase}"
            source.append(f'printf("REF {label} %.45e\\n",evalf(EdgeInventory:-Field("lap_nn","Wendland6",{d},{lo},{hi}))):')
            summary.append(f"{label} d={d} lo={lo} hi={hi} FP32={low[i,j]:.17g} FP64={high[i,j]:.17g} "
                           f"peak={peak:.17g} percent_peak={err[i,j]:.10g}")
            im = ax.imshow(np.maximum(err, 1e-5), origin="lower",
                           extent=(xs[0], xs[-1], ys[0], ys[-1]),
                           norm=LogNorm(vmin=1e-5, vmax=.2), cmap="magma")
            ax.plot((0, 1), (0, 0), lw=1, color="white")
            ax.set_title(label.replace("cuda-0", "CUDA").replace("cpu", "CPU"))
            ax.text(.96, .94, f"{err.max():.3g}%", color="white", ha="right", va="top", transform=ax.transAxes)
    fig.supxlabel("Tangential query position / h")
    fig.supylabel("Signed height / h")
    fig.suptitle("Wendland6 normal–normal quadratic Laplacian edge flux")
    fig.colorbar(im, ax=axes, label="FP32–FP64 absolute difference / field peak (%)")
    fig.savefig(args.output / "edge-nn-before-after.png", dpi=175)
    plt.close(fig)
    maple = args.output / "edge-nn-reference.mpl"
    maple.write_text("\n".join(source + ["quit:"]) + "\n")
    run = subprocess.run([args.maple, "-q", str(maple.resolve())], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    log = run.stdout + run.stderr
    (args.output / "edge-nn-reference.log").write_text(log)
    if "Error," in log or len([line for line in run.stdout.splitlines() if line.startswith("REF ")]) != len(summary):
        raise RuntimeError("Incomplete Maple results. See edge-nn-reference.log.")
    (args.output / "edge-nn-probes.txt").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "compare"))
    parser.add_argument("--before", type=Path, default=ROOT / "results/planar-moment-matrix/edge")
    parser.add_argument("--output", type=Path, default=ROOT / "results/planar-w6-final")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=str(Path.home() / "maple2026/bin/maple"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (measure if args.mode == "measure" else compare)(args)
