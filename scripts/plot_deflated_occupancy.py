"""Test the deflated elementary primitive on the saved Wendland6 domain."""

import argparse
from fractions import Fraction
import os
from pathlib import Path
import subprocess

from check_straight_moments import ROOT


def references(heights, points, args):
    source = ['read "maple/moment_reference.mpl":', 'read "maple/grazing_occupancy.mpl":',
              'Digits := 240:', 'W := profiles["Wendland6"]:',
              'H := W[1]*int(expand(s*W[3](s,1/2)),s=r..1):']
    for h in heights:
        source.append(f'b := OccupancyCap:-DeflatedEndpointCoefficients({Fraction(h)},H,r,9):')
        source.append('printf("COEFF"): for c in b do printf(" %.60e",evalf(c)) end do: printf("\\n"):')
    for point in points:
        if point == 0:
            source.append('printf("SEED %.60e %.60e\\n",evalf(1/19),evalf(1/19)):')
            continue
        source.append(f't := {Fraction(point)}:')
        source.append('atan_part := -(arctan(t)-add((-1)^k*t^(2*k+1)/(2*k+1),k=0..8))/t^19:')
        source.append('atanh_part := (arctanh(t)-add(t^(2*k+1)/(2*k+1),k=0..8))/t^19:')
        source.append('printf("SEED %.60e %.60e\\n",evalf(atan_part),evalf(atanh_part)):')
    program = args.output / "deflated-reference.mpl"
    program.write_text("\n".join(source + ["quit:"]) + "\n")
    result = subprocess.run([args.maple, "-q", str(program.resolve())], cwd=ROOT, text=True, capture_output=True)
    log = result.stdout + result.stderr
    (args.output / "deflated-reference.log").write_text(log)
    coefficients = [list(map(float, r.split()[1:])) for r in log.splitlines() if r.startswith("COEFF ")]
    seeds = [list(map(float, r.split()[1:])) for r in log.splitlines() if r.startswith("SEED ")]
    if result.returncode or "Error," in log or len(coefficients) != len(heights) or len(seeds) != len(points):
        raise RuntimeError("Incomplete Maple reference")
    return dict(zip(heights, coefficients, strict=True)), seeds


def measure(axes, points, coefficients, args):
    os.environ["warpSPHCore_PRECISION"] = args.precision
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from straight_moments.deflated_occupancy import deflated_grid
    from straight_moments.odd_remainders import rational_correction, remainder_probe

    device = args.device
    x, y, upper = axes
    correction = wp.array(rational_correction(), dtype=scalar_t, device=device)
    seed_out = wp.empty((len(points), 2), dtype=scalar_t, device=device)
    wp.launch(remainder_probe, len(points), [wp.array(points, dtype=scalar_t, device=device), correction],
              [seed_out], device=device)
    table = [coefficients.get(abs(float(h)), [0]*23) for h in y]
    inputs = [wp.array(a, dtype=scalar_t, device=device) for a in (*axes, table)]
    flux = wp.empty((len(y), len(x)), dtype=scalar_t, device=device)
    wp.launch(deflated_grid, flux.shape, [*inputs, correction], [flux], device=device)
    return seed_out.numpy(), flux.numpy()


def plot(x, y, length, reference, old, value, points, seed_error, args):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from plot_grazing_occupancy import plot_domain

    plot_domain(x, y, length, reference, old, value, None, args,
                label=f"Deflated elementary primitive · {value.dtype}",
                subtitle="Deflated test takes height-dependent coefficients from Maple",
                filename="deflated-domain.png")

    fig, ax = plt.subplots(figsize=(8,3.9), layout="constrained")
    for j, label in enumerate(("atan remainder", "atanh remainder")):
        ax.semilogy(points, np.ma.masked_equal(seed_error[:,j],0), ".", ms=2, label=label)
    ax.set(xlabel="Half-angle magnitude", ylabel="Relative error against Maple",
           title=f"Elementary remainder evaluation · {args.device} {args.precision}")
    ax.grid(alpha=0.18)
    ax.legend()
    fig.savefig(args.output / "deflated-seeds.png", dpi=150)
    plt.close(fig)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--maple", default="maple")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("float32", "float64"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/straight-moments/occupancy-deflation")
    args = parser.parse_args()
    dtype = np.dtype(args.precision)
    with np.load(args.fields) as saved:
        length = float(saved["length"])
        x, y, upper = saved["x"], saved["y"], saved["upper"]
        reference, old = saved["maple"], saved["recurrence"]
    args.output /= f"{args.device.replace(':', '-')}-{args.precision}-length-{length:g}"
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve() / "warp-cache"))
    bits = np.finfo(dtype).nmant + 1
    points = np.unique(np.array([*np.linspace(0, 0.999, 513), *(2.**-k for k in range(1,31)),
                                 *(1-2.**-k for k in range(1,bits+1))], dtype=dtype))
    heights = sorted({abs(float(h)) for h in y if 0 < abs(h) < 1})
    coefficients, seeds = references(heights, points.tolist(), args)
    computed, flux = measure((x, y, upper), points, coefficients, args)
    seed_error = np.abs(computed.astype(np.float64)/seeds-1)
    if not np.isfinite(seed_error).all() or not np.isfinite(flux).all():
        raise RuntimeError("Nonfinite diagnostic output")
    np.savez_compressed(args.output / "deflated-domain.npz", x=x, y=y, upper=upper, maple=reference,
                        recurrence=old, deflated=flux, seed_points=points, seed_relative_error=seed_error)
    plot(x, y, length, reference, old, flux, points, seed_error, args)
    print("Maximum seed relative errors", seed_error.max(axis=0))
    print(args.output / "deflated-domain.png")


if __name__ == "__main__":
    main()
