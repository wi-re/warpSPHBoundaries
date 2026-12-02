"""Check the imaginary dilogarithm against Maple and time random disk inputs."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.dilogarithm import _SMALL_IMAG, _TERMS, dilog_imag

from benchmark_special_functions import time_evaluations
from check_straight_moments import ROOT, adjacent, typed
from special_function_metrics import binary_format, error_ratio, ulp_width


@wp.kernel(enable_backward=False)
def evaluate(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    out[row, 0] = dilog_imag(chart[row, 0], chart[row, 1])


def disk_input(x, y, precision):
    """Use the nearest inward neighbors when rounded rim coordinates overshoot."""
    x, y = typed(x, precision), typed(y, precision)
    while Fraction(x)**2 + Fraction(y)**2 > 1:
        if abs(x) >= abs(y):
            x = math.copysign(adjacent(abs(x), -1, precision), x)
        else:
            y = math.copysign(adjacent(abs(y), -1, precision), y)
    return x, y


def validation_inputs(precision, divisions):
    cases = [(i/divisions, j/divisions) for i in range(-divisions, divisions+1)
             for j in range(-divisions, divisions+1) if i*i+j*j <= divisions*divisions]
    for i in range(8*divisions):
        angle = 2*math.pi*i/(8*divisions)
        cases.append((math.cos(angle), math.sin(angle)))
    near_one = (1, 4, 12, 20, 24) if precision == "float32" else (1, 4, 12, 20, 32, 48, 53)
    for exponent in near_one:
        gap = 2.0**-exponent
        for height in (gap/8, gap, math.sqrt(gap), gap**0.75):
            cases.extend(((1-gap, height), (1-gap, -height)))
    tiny = (24, 48, 96, 100, 101, 120, 126, 140, 149) if precision == "float32" else (
        53, 160, 480, 960, 1000, 1001, 1015, 1022, 1060, 1074)
    real_axis = (-1, -.875, -.5, 0, .25, adjacent(.5, -1, precision), .5,
                 adjacent(.5, 1, precision), .75, .875, adjacent(1., -1, precision))
    for x in real_axis:
        for exponent in tiny:
            y = 2.0**-exponent
            cases.extend(((x, y), (x, -y)))
    # Independent reference controls used in the cylinder tangency formula.
    cases.extend((0, math.sqrt(ratio)) for ratio in (1/16, 1/4, 1/2, 1))
    return list(dict.fromkeys(disk_input(x, y, precision) for x, y in cases))


def evaluation_grid(precision, divisions):
    """Index plotting grids and additional endpoint probes into one set of evaluations."""
    cases = {point: index for index, point in enumerate(validation_inputs(precision, divisions))}

    def add(x, y):
        point = disk_input(x, y, precision)
        return cases.setdefault(point, len(cases))

    lanes = max(2, (divisions + 1) // 2)
    linear = [i / lanes for i in range(-lanes, lanes + 1)]
    rim = [math.sqrt((1-x)*(1+x)) for x in linear]
    min_exponent = -24 if precision == "float32" else -53
    exponents = sorted({min_exponent, *range(-1, min_exponent, -2)})
    levels = [2.0**n for n in exponents]
    charts = {
        "disk": {"label": "Full disk · x, y", "shape": "disk", "x": linear, "y": linear,
                 "vertices": [[add(x, lane*radius) for x, radius in zip(linear, rim)] for lane in linear]},
        "origin": {"label": "Near 0 · log₂ x, y", "shape": "log", "x": levels, "y": levels,
                   "vertices": [[add(x, y) for x in levels] for y in levels]},
        "branch": {"label": "Near 1 · log₂ (1 − x), y", "shape": "log", "x": levels, "y": levels,
                   "reflect_x": True, "vertices": [
                       [add(1-gap, y) if y*y <= gap*(2-gap) else None for gap in levels] for y in levels]},
    }
    return list(cases), charts


def maple_reference(cases, maple, folder):
    program = folder / "reference.mpl"
    lines = []
    for x, y in cases:
        digits = 60 - math.floor(math.log10(abs(y))) if y else 60
        lines.append(f"Digits := {digits}: z := ({Fraction(x)})+I*({Fraction(y)}):"
                     ' printf("ROW %.45e\\n", evalf(Im(polylog(2,z)))):')
    program.write_text("\n".join([*lines, "quit:", ""]))
    proc = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT, check=True,
                          capture_output=True, text=True)
    (folder / "maple.log").write_text(proc.stdout + proc.stderr)
    expected = [Decimal(line.split()[1]) for line in proc.stdout.splitlines() if line.startswith("ROW ")]
    if len(expected) != len(cases) or any(not v.is_finite() for v in expected) or "Error," in proc.stdout + proc.stderr:
        raise RuntimeError(f"Incomplete Maple output in {folder / 'maple.log'}")
    with (folder / "maple-values.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "maple"))
        writer.writerows((*case, value) for case, value in zip(cases, expected, strict=True))
    return expected


def load_reference(cases, path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if [(float(r["x"]), float(r["y"])) for r in rows] != cases:
        raise ValueError("The supplied Maple reference does not match the typed disk inputs")
    expected = [Decimal(r["maple"]) for r in rows]
    if any(not v.is_finite() for v in expected):
        raise ValueError("The supplied Maple reference contains a nonfinite value")
    return expected


def source_work(x, y):
    """Count binary arithmetic, log and atan2 in the selected formula."""
    if y == 0:
        return 0, 0, 0, 0
    horner = 15 + 7*(_TERMS-1)
    if abs(y) < _SMALL_IMAG:
        return (4, 1, 0, int(x != 1)) if x > .5 else (horner+4, 1, 0, 1)
    if x > .5:
        return horner + (20 if x == 1 else 23), 2, 2, 1
    return horner+15, 1, 1, 1


def accuracy(cases, expected, device, folder, precision):
    inputs = wp.array(cases, dtype=scalar_t, device=device)
    out = wp.empty((len(cases), 1), dtype=scalar_t, device=device)
    wp.launch(evaluate, len(cases), inputs=[inputs], outputs=[out], device=device)
    measured = out.list()
    mantissa, normal_exp = binary_format(precision)
    normal_min = Fraction(2)**normal_exp
    half_subnormal = Fraction(2)**(normal_exp-mantissa-1)
    max_ulp, max_normal_rel, failures = 0., 0., 0
    with (folder / "accuracy.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "actual", "maple", "absolute_error", "relative_error", "ulp_error",
                         "estimated_ops", "logs", "atan2", "divisions", "status"))
        for (x, y), got, reference in zip(cases, measured, expected, strict=True):
            if not math.isfinite(got):
                writer.writerow((x, y, got, reference, None, None, None, *source_work(x, y), "nonfinite output"))
                failures += 1
                continue
            ref = Fraction(reference)
            magnitude = abs(ref)
            absolute = abs(Fraction.from_float(got) - ref)
            relative = error_ratio(absolute, magnitude) if ref else None
            ulps = error_ratio(absolute, ulp_width(magnitude, mantissa, normal_exp))
            max_ulp = max(max_ulp, ulps)
            if magnitude >= normal_min:
                max_normal_rel = max(max_normal_rel, relative)
            absolute_decimal = Decimal(absolute.numerator) / Decimal(absolute.denominator)
            status = "pass"
            if ref == 0 and got != 0:
                status = "nonzero on real axis"
            elif magnitude > half_subnormal and (got == 0 or (got < 0) != (ref < 0)):
                status = "wrong sign or lost nonzero result"
            elif ulps > 8:
                status = "over ULP limit"
            failures += status != "pass"
            writer.writerow((x, y, got, reference, absolute_decimal, relative, ulps, *source_work(x, y), status))
    print(f"{len(cases)} inputs, max error {max_ulp:.4f} ULP, max relative error on normal results {max_normal_rel:.4g}")
    return failures


def random_disk(count, precision):
    rng = random.Random(104729)
    chart = []
    while len(chart) < count:
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        if x*x+y*y <= 1:
            chart.append((typed(x, precision), typed(y, precision)))
    return chart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--reference", type=Path, help="Reuse a Maple CSV from the same precision and grid")
    parser.add_argument("--divisions", type=int, default=48)
    parser.add_argument("--sizes", type=int, nargs="+", default=tuple(2**i for i in range(22)))
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.divisions < 1 or args.repeats < 1 or min(args.sizes) < 1:
        parser.error("Divisions, repetitions and batch sizes must be positive")
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    device = wp.get_device(args.device)
    folder = args.output or ROOT/"results"/"dilogarithm"/f"{str(device).replace(':','-')}-{precision}"
    folder.mkdir(parents=True, exist_ok=True)
    cases, charts = evaluation_grid(precision, args.divisions)
    expected = load_reference(cases, args.reference) if args.reference else maple_reference(cases, args.maple, folder)
    (folder / "run.json").write_text(json.dumps({
        "device": str(device), "device_name": device.name, "precision": precision,
        "repeats": args.repeats, "warp": wp.__version__, "charts": charts,
        "accuracy_limit": {"metric": "ulp", "value": 8},
        "random_seed": 104729,
        "workload": "Uniform random x, y on the unit disk",
    }, separators=(",", ":")) + "\n")
    with wp.ScopedDevice(device):
        failures = accuracy(cases, expected, device, folder, precision)
        workload = random_disk(max(args.sizes), precision)
        count = min(len(workload), 65536)
        work = [source_work(x, y) for x, y in workload[:count]]
        (folder / "benchmark-work.json").write_text(json.dumps({
            "sample_count": count,
            "mean": dict(zip(("estimated_ops","logs","atan2","divisions"),
                             map(statistics.mean, zip(*work, strict=True)), strict=True)),
        }, indent=2) + "\n")
        inputs = wp.array(workload, dtype=scalar_t, device=device)
        del workload
        time_evaluations(inputs, device, args.sizes, args.repeats, folder, (("ImLi2", evaluate, 1),))
    if failures:
        raise SystemExit(f"{failures} accuracy violations in {folder / 'accuracy.csv'}")


if __name__ == "__main__":
    main()
