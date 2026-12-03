"""Measure rounding and Appell error in the analytic cylinder gradient split."""

import argparse
from pathlib import Path

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.cylinder_appell import (
    cylinder_appell_clipped,
    cylinder_appell_whole,
)


@wp.kernel(enable_backward=False)
def evaluate_split(
    geometry: wp.array2d(dtype=scalar_t),
    split: wp.array2d(dtype=scalar_t),
    results: wp.array2d(dtype=scalar_t),
):
    i = wp.tid()
    d, radius = geometry[i, 0], geometry[i, 1]
    near, far = d - radius, d + radius
    a, b = near * near, far * far
    if b >= scalar_t(1):
        width = scalar_t(4) * d * radius
        log_weight, _, _ = cylinder_appell_clipped(a, (scalar_t(1) - a) / width)
    else:
        log_weight, _, _ = cylinder_appell_whole(a / b, b)
    algebraic, weighted = split[i, 0], split[i, 1]
    mean, scale = split[i, 2], split[i, 3]
    results[i, 0] = scale * (algebraic + weighted)
    results[i, 1] = scale * (algebraic + mean * log_weight)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maple_log", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    names, geometry, references, splits = [], [], [], []
    for line in args.maple_log.read_text().splitlines():
        if not line.startswith("ROW "):
            continue
        _, name, d, radius, reference, algebraic, weighted, mean, scale = line.split()
        names.append(name)
        geometry.append([float(d), float(radius)])
        references.append(float(reference))
        splits.append([float(algebraic), float(weighted), float(mean), float(scale)])
    if not names:
        parser.error("the Maple log contains no gradient controls")

    geometry = wp.array2d(geometry, dtype=scalar_t, device=args.device)
    terms = wp.array2d(splits, dtype=scalar_t, device=args.device)
    results = wp.empty((len(names), 2), dtype=scalar_t, device=args.device)
    wp.launch(evaluate_split, dim=len(names), inputs=[geometry, terms, results], device=args.device)

    peak = 1.5
    print("case,reference,ideal_split,appell_split,ideal_abs_error_over_peak,appell_abs_error_over_peak")
    values = iter(results.list())
    for name, reference, ideal, appell in zip(names, references, values, values, strict=True):
        print(f"{name},{reference:.12g},{ideal:.12g},{appell:.12g},"
              f"{abs(ideal-reference)/peak:.7g},{abs(appell-reference)/peak:.7g}")


if __name__ == "__main__":
    main()
