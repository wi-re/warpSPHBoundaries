"""Measure the retained elementary edge fragments against independent Maple values."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import os
from pathlib import Path
import subprocess

from check_straight_moments import KERNELS, ROOT, adjacent, typed


INNER_RADII = {
    "CubicSpline": Fraction(1, 2),
    "QuarticSpline": Fraction(1, 5),
    "QuinticSpline": Fraction(1, 3),
    "B7": Fraction(1, 7),
}


def in_inner_shell(d, a, b, kernel):
    radius = INNER_RADII.get(kernel)
    return radius is not None and Fraction(d)**2 + max(Fraction(a)**2, Fraction(b)**2) <= radius**2


def examples(precision):
    tiny = 2 ** (-21 if precision == "float32" else -45)
    cases = [
        ("crossing", 0.12, -0.4, 0.75),
        ("reverse-side", -0.09, 0.125, 0.75),
        ("symmetric", 0.1, -0.75, 0.75),
        ("reflected", 0.09, -0.75, -0.125),
        ("inside", 0.03, 0.03125, 0.0625),
        ("inner-crossing", -0.05, -0.075, 0.1),
        ("inner-centre", tiny, -0.1, 0.075),
        ("short", 0.06, 0.125, 0.125 + tiny),
        ("near-centre", tiny, -0.25, 0.375),
        ("centre", 0, -0.25, 0.375),
        ("clipped", 0.6, 0.1, 2),
        ("empty", 0.2, 0.1, 0.1),
        ("miss", 0.4, 1, 2),
        ("far-line", 1.01, -2, 2),
    ]
    for height in (0.5, 0.625, 0.75, 0.875, 0.9375, 0.984375):
        cases.extend([(f"grazing-{height:g}", height, -1, 1),
                      (f"grazing-short-{height:g}", -height, 0.0625, 0.0625 + tiny)])
    for radius in (1 / 7, 1 / 5, 1 / 3, 1 / 2, 1):
        knot = typed(radius, precision)
        cases.extend([(f"knot-{radius:.3g}-below", adjacent(knot, -1, precision), -1, 1),
                      (f"knot-{radius:.3g}-short", adjacent(knot, -1, precision), -tiny, tiny),
                      (f"knot-{radius:.3g}-above", adjacent(knot, 1, precision), -1, 0.75)])
    return [(label, typed(d, precision), typed(a, precision), typed(b, precision))
            for label, d, a, b in cases]


def references(cases, maple, output):
    source = ['read "maple/moment_reference.mpl":', 'read "maple/40_straight_edge_fragments.mpl":', 'Digits := 180:']
    keys = []
    for label, height, lower, upper in cases:
        line = ",".join(str(Fraction(x)) for x in (height, lower, upper))
        for kernel in KERNELS:
            fields = [f"ChordAngle({line})", f'TangentTrace({line},"{kernel}")',
                      f'MomentReference:-OccupancyFlux({line},"{kernel}")']
            if in_inner_shell(height, lower, upper, kernel):
                fields.append(f'InnerLaplacian({line},"{kernel}")')
            source.append('printf("ROW ' + " %.60e" * len(fields) + '\n",'
                          + ",".join(f"evalf({f})" for f in fields) + "):")
            keys.append((label, kernel, len(fields)))
    program = output / "reference.mpl"
    program.write_text("\n".join(source + ["quit:"]) + "\n")
    proc = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    (output / "maple.log").write_text(proc.stdout + proc.stderr)
    rows = [tuple(map(Decimal, row.split()[1:])) for row in proc.stdout.splitlines()
            if row.startswith("ROW ")]
    if "Error," in proc.stdout + proc.stderr or len(rows) != len(keys):
        raise RuntimeError(f"Incomplete Maple result in {output / 'maple.log'}")
    for (label, kernel, width), values in zip(keys, rows, strict=True):
        if len(values) != width or not all(value.is_finite() for value in values):
            raise RuntimeError(f"Invalid Maple result for {label}, {kernel}")
    return {(label, kernel): values for (label, kernel, _), values in zip(keys, rows, strict=True)}


def measure(cases, device):
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t

    from warpSPHBoundaries.fluxbridge.edges.occupancy import occupancy_interval, signed_chord_angle

    from warpSPHBoundaries.fluxbridge.edges.affine_trace import tangent_kernel_trace
    from straight_moments.laplacian import inner_spline_laplacian_flux

    @wp.kernel(enable_backward=False)
    def fragments(heights: wp.array(dtype=scalar_t), lowers: wp.array(dtype=scalar_t),
                  uppers: wp.array(dtype=scalar_t), kernels: wp.array(dtype=wp.int32),
                  splines: wp.array(dtype=wp.bool), out: wp.array2d(dtype=scalar_t)):
        row = wp.tid()
        d = heights[row]
        lower = lowers[row]
        upper = uppers[row]
        kernel = kernels[row]
        out[row, 0] = signed_chord_angle(d, lower, upper)
        out[row, 1] = tangent_kernel_trace(d, lower, upper, kernel)
        out[row, 2] = occupancy_interval(d, lower, upper, kernel)
        if splines[row]:
            out[row, 3] = inner_spline_laplacian_flux(d, lower, upper, kernel)

    rows = [(label, d, a, b, k) for label, d, a, b in cases for k in KERNELS]
    args = [wp.array([r[i] for r in rows], dtype=scalar_t, device=device) for i in range(1, 4)]
    args.append(wp.array([KernelFunctions[r[4]].value for r in rows], dtype=wp.int32, device=device))
    args.append(wp.array([in_inner_shell(*r[1:]) for r in rows], dtype=wp.bool, device=device))
    out = wp.zeros((len(rows), 4), dtype=scalar_t, device=device)
    wp.launch(fragments, len(rows), inputs=args, outputs=[out], device=device)
    flat = out.list()
    return {(r[0], r[4]): flat[4*i:4*i+4] for i, r in enumerate(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("float32", "float64"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/straight-moments")
    args = parser.parse_args()
    os.environ["warpSPHCore_PRECISION"] = args.precision
    output = args.output / f'{args.device.replace(":", "-")}-{args.precision}'
    output.mkdir(parents=True, exist_ok=True)
    cases = examples(args.precision)
    expected = references(cases, args.maple, output)
    observed = measure(cases, args.device)
    intervals = {label: (height, lower, upper) for label, height, lower, upper in cases}
    labels = ("signed_angle", "tangent_trace", "occupancy_flux", "inner_spline_laplacian")
    errors = {label: Decimal(0) for label in labels}
    with (output / "errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "kernel", "quantity", "height", "lower", "upper",
                         "observed", "maple", "absolute_error", "relative_error"))
        for key, reference in expected.items():
            for i, want in enumerate(reference):
                got = Decimal.from_float(float(observed[key][i]))
                if not got.is_finite():
                    raise RuntimeError(f"Nonfinite {labels[i]} on {key}")
                error = abs(got - want)
                errors[labels[i]] = max(errors[labels[i]], error)
                writer.writerow((*key, labels[i], *intervals[key[0]], got, want, error,
                                 error / abs(want) if want else ""))
    for label, error in errors.items():
        print(f"{label} maximum absolute error {error:.6g}")
    print(output / "errors.csv")


if __name__ == "__main__":
    main()
