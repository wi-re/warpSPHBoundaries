"""Compare and time the analytic whole-ring Wendland2 gradient split."""

import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_disc_moments import ROOT
from cylinder_moments.gradient_whole import wendland2_gradient_whole
from straight_moments.edge_resources import capture


@wp.kernel(enable_backward=False)
def evaluate(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = wendland2_gradient_whole(coords[i, 0], coords[i, 1])


def whole_points(dtype):
    points = {(r / 256, d / 256) for r in range(257) for d in range(257 - r)}
    for i in range(1, 25):
        gap = 2.0 ** -i
        for j in range(1, 25):
            tiny = gap * 2.0 ** -j
            for offset in (tiny, gap - tiny, gap):
                points.add((1 - gap, offset))
                points.add((offset, 1 - gap))
            points.add((0.75, tiny))
            points.add((tiny, 0.75))
    smallest = float(np.nextafter(dtype(0), dtype(1)))
    margin = float(np.nextafter(dtype(1), dtype(0)))
    subnormal_square = float(np.ldexp(dtype(1), np.finfo(dtype).minexp // 2 - 3))
    underflowing_square = float(np.ldexp(
        dtype(1), np.finfo(dtype).minexp // 2 - np.finfo(dtype).nmant - 2,
    ))
    points.update((
        (smallest, smallest), (subnormal_square, subnormal_square),
        (underflowing_square, underflowing_square), (0.125, smallest), (margin, smallest),
    ))
    representable = {(float(dtype(r)), float(dtype(d))) for r, d in points}
    return sorted((r, d) for r, d in representable if Fraction(r) + Fraction(d) <= 1)


def write_reference(folder, measurements):
    smallest = measurements[np.nanargmin(measurements[:, 2])]
    probes = {
        "largest-negative": tuple(float(v) for v in smallest[:2]),
        "whole": (0.8125, 0.0625),
        "off-side-rim": (0.84375, 0.1484375),
        "cpu-off-side-rim": (0.75390625, 0.2421875),
        "near-axis-2^-10": (0.75, 2.0 ** -10),
        "near-axis-2^-15": (0.75, 2.0 ** -15),
        "near-axis-2^-20": (0.75, 2.0 ** -20),
        "near-axis-2^-24": (0.75, 2.0 ** -24),
    }
    program = ['read "maple/cylinder_wendland2_gradient.mpl":', 'Digits:=90:']
    for label, (r, d) in probes.items():
        if r == 0 or d == 0:
            program.append("v,t:=0,0:")
        else:
            program.append(f"v,t:=op(volumeOracle({Fraction(d)},{Fraction(r)},128)):")
        program.append(f'printf("WHOLE {label} %.48e %.8e\\n",v,t):')
    program.append('printf("WHOLE on-side-tangent %.48e %.8e\\n",evalf(reference),0):')
    executable = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home() / "maple2026/bin/maple")
    log = subprocess.run(
        [executable, "-q"], input="\n".join(program) + "\n", text=True,
        cwd=ROOT, capture_output=True, check=True,
    )
    (folder / "maple.log").write_text(log.stdout + log.stderr)
    probes["on-side-tangent"] = (0.5, 0.5)
    rows = [line.split()[1:] for line in log.stdout.splitlines() if line.startswith("WHOLE ")]
    if [row[0] for row in rows] != list(probes) or "Error," in log.stdout + log.stderr:
        raise ValueError("incomplete Maple run; see maple.log")
    values = {(float(r), float(d)): float(g) for r, d, g in measurements}
    with (folder / "maple-probes.csv").open("w") as output:
        table = csv.writer(output)
        table.writerow(("label", "radius", "distance", "reference", "tail", "value"))
        for label, reference, tail in rows:
            r, d = probes[label]
            table.writerow((label, r, d, reference, tail, values[(r, d)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", action="store_true")
    args = parser.parse_args()
    precision = scalar_t.__name__
    folder = ROOT / "results/cylinder-gradient/whole" / args.device.replace(":", "-") / precision
    folder.mkdir(parents=True, exist_ok=True)

    device = wp.get_device(args.device)
    coords = np.array(whole_points(np.dtype(precision).type), dtype=precision)
    inputs = wp.array(coords, dtype=scalar_t, device=device)
    out = wp.empty((len(coords), 1), dtype=scalar_t, device=device)
    wp.launch(evaluate, len(coords), inputs=[inputs], outputs=[out], device=device)
    measurements = np.column_stack((coords, out.numpy()))
    np.save(folder / "field.npy", measurements)
    values = measurements[:, 2]
    print(f"{len(coords)} controls, {np.count_nonzero(~np.isfinite(values))} nonfinite")
    print("Largest negative (R, d, G):", measurements[np.nanargmin(values)])

    pool = coords[(coords[:, 0] > 0) & (coords[:, 1] > 0)]
    sizes = [4096, 65536, 1048576] if device.is_cuda else [4096, 16384, 65536]
    indices = np.random.default_rng(3921).integers(len(pool), size=max(sizes))
    samples = wp.array(pool[indices], dtype=scalar_t, device=device)
    time_evaluations(samples, device, sizes, 5, folder, [("whole_gradient_split", evaluate, 1)])
    if device.is_cuda:
        capture(evaluate, device, 256, folder)
    if args.maple:
        write_reference(folder, measurements)


if __name__ == "__main__":
    main()
