"""Evaluate the normalized cylinder and cap Carlson charts against Maple."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import subprocess

import mpmath as mp
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.elliptic import (
    _RJ_LIMIT, _RJ_SMALL_CYLINDER, _rj_cap, _rj_cylinder,
    carlson_rc_roots, carlson_rj_cap, carlson_rj_cylinder,
)

from benchmark_special_functions import time_evaluations
from check_straight_moments import ROOT, adjacent, typed
from special_function_metrics import binary_format, error_ratio, ulp_width


@wp.kernel(enable_backward=False)
def cylinder(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rj_cylinder(chart[i, 0], chart[i, 1])


@wp.kernel(enable_backward=False)
def cap(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rj_cap(chart[i, 2], chart[i, 1], chart[i, 0])


@wp.kernel(enable_backward=False)
def root_rc(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rc_roots(chart[i, 0], chart[i, 1])


@wp.kernel(enable_backward=False)
def trace_cylinder(chart: wp.array2d(dtype=scalar_t), counts: wp.array(dtype=wp.int32)):
    i = wp.tid()
    _unused, rounds = _rj_cylinder(chart[i, 0], chart[i, 1])
    counts[i] = rounds


@wp.kernel(enable_backward=False)
def trace_cap(chart: wp.array2d(dtype=scalar_t), counts: wp.array(dtype=wp.int32)):
    i = wp.tid()
    _unused, rounds = _rj_cap(chart[i, 2], chart[i, 1], chart[i, 0])
    counts[i] = rounds


FUNCTIONS = {
    "cylinder": ("RJCylinder", "CylinderRJ", cylinder, trace_cylinder, "Uniform independent q and r in (0, 1)"),
    "cap": ("RJCap", "CapRJ", cap, trace_cap, "Ordered uniform triples 0 < X < P < Y < 1"),
    "rc": ("RC", "RootRC", root_rc, None, "Ordered uniform roots 0 < a < b < 1"),
}
ULP_LIMIT = 12
SEED = 104729


def evaluation_grid(kind, precision, divisions):
    cases, charts = {}, {}
    linear = [typed(i/divisions, precision) for i in range(divisions+1)]
    powers = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 55, 64, 80, 100, 126]
    powers += [140, 149] if precision == "float32" else [160, 220, 320, 512, 750, 1022, 1060, 1074]
    log = [2.0**-k for k in sorted(powers, reverse=True)]

    def add(x, y, extra=0.):
        point = (x, y, typed(extra, precision))
        return cases.setdefault(point, len(cases))

    def add_chart(key, label, levels, log_axes, fraction=None):
        triangle = fraction is not None or kind == "rc"
        vertices = [
            [add(x, y, fraction*x if fraction is not None else 0.) for x in (levels[:j+1] if triangle else levels)]
            for j, y in enumerate(levels)
        ]
        charts[key] = {"label": label, "shape": "triangle" if triangle else "rect",
                       "log": log_axes, "x": levels, "y": levels, "vertices": vertices}
        if fraction is not None:
            charts[key]["slice_ratio"] = fraction

    if kind == "cap":
        for fraction in (0., .5, 1.):
            for key, label, levels, log_axes in (
                ("linear", "Linear P, Y", linear, False), ("log", "Log₂ P, Y", log, True),
            ):
                add_chart(f"{key}-{fraction:g}", f"{label} · X/P = {fraction:g}", levels, log_axes, fraction)
        for p in log:
            for y in (p, math.sqrt(p), 1.):
                for fraction in (.125, .875):
                    add(p, typed(y, precision), fraction*p)
        close = adjacent(1., -1, precision)
        add(close, 1., close)
    else:
        axes = "q, r" if kind == "cylinder" else "a, b"
        add_chart("linear", "Linear "+axes, linear, False)
        add_chart("log", "Log₂ "+axes, log, True)
        if kind == "cylinder":
            for q in log:
                for direction in (-1, 0, 1):
                    r = _RJ_SMALL_CYLINDER if not direction else adjacent(_RJ_SMALL_CYLINDER, direction, precision)
                    add(q, r)
            for r in log:
                add(0., r)
                add(r, 0.)
                add(adjacent(1., -1, precision), r)
        else:
            for root in log[:-1]:
                add(root, adjacent(root, 1, precision))
                add(adjacent(root, -1, precision), root)
                add(0., root)
            for b in (2., 4.):
                add(0., b)
                add(adjacent(b, -1, precision), b)
                add(b, b)
    return list(cases), charts


def reference_digits(point):
    scales = [v for v in point if v > 0]
    scales.extend(1-v for v in point if 0 < v < 1)
    return 75 - math.floor(math.log10(min(scales, default=1.)))


def maple_reference(cases, kind, maple, folder):
    lines = ['read "maple/carlson_third_reference.mpl":']
    procedure = FUNCTIONS[kind][1]
    for point in cases:
        coordinates = point if kind == "cap" else point[:2]
        digits = reference_digits(coordinates)
        args = ",".join(str(Fraction(v)) for v in coordinates)
        lines.append(
            f'Digits:={digits}: referenceValue:={procedure}({args}): '
            'if referenceValue=infinity then printf("ROW Infinity\\n") '
            'else printf("ROW %.50e\\n",evalf(referenceValue)) end if:'
        )
    program = folder / "reference.mpl"
    program.write_text("\n".join([*lines, "quit:", ""]))
    proc = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT,
                          capture_output=True, check=True, text=True)
    (folder / "maple.log").write_text(proc.stdout + proc.stderr)
    if "Error," in proc.stdout + proc.stderr:
        raise RuntimeError(f"Maple reported an error in {folder / 'maple.log'}")
    values = [Decimal(line[4:].strip()) for line in proc.stdout.splitlines() if line.startswith("ROW ")]
    if len(values) != len(cases) or any(value.is_nan() for value in values):
        raise RuntimeError(f"Incomplete Maple output in {folder / 'maple.log'}")
    return values


def evaluate_maple_reductions(cases, kind):
    """Evaluate the independently checked Legendre identities in mpmath."""
    values = []
    for point in cases:
        with mp.workdps(reference_digits(point)):
            a, b, c = map(mp.mpf, point)
            if kind == "rc":
                if b == 0:
                    value = mp.inf
                elif a == b:
                    value = 1/b
                else:
                    value = mp.acos(a/b)/mp.sqrt(b*b-a*a)
            elif kind == "cylinder":
                q, r = a, b
                m = 1-q
                if not q or not r:
                    value = mp.inf
                elif r == 1:
                    value = 3*(mp.ellipk(m)-mp.ellipe(m))/m if m else 3*mp.pi/4
                else:
                    value = 3*(mp.ellipk(m)-mp.ellippi(1-1/r, m))/((1-r)*mp.sqrt(r))
            else:
                p, y, x = a, b, c
                if p == 0:
                    value = mp.inf
                elif x == 1:
                    value = mp.mpf(1)
                else:
                    s = mp.sqrt(1-x)
                    phi = mp.asin(s)
                    if p == 1:
                        value = 3*(phi-s*mp.sqrt(x))/(2*s**3)
                    else:
                        m, n = (1-y)/(1-x), (1-p)/(1-x)
                        value = 3*(mp.ellippi(n, phi, m)-mp.ellipf(phi, m))/(s*(1-p))
            values.append(Decimal(mp.nstr(value, 51)) if value != mp.inf else Decimal("Infinity"))
    return values


def save_reference(cases, values, folder):
    with (folder / "maple-values.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "extra", "maple"))
        writer.writerows((*coordinates, value) for coordinates, value in zip(cases, values, strict=True))


def load_reference(cases, path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    points = [tuple(float(row[name]) for name in ("x", "y", "extra")) for row in rows]
    if points != cases:
        raise ValueError("The saved Maple values use a different binary input grid")
    return [Decimal(row["maple"]) for row in rows]


def read_rounds(chart, trace, count, device):
    if trace is None:
        return [None] * count
    output = wp.empty(count, dtype=wp.int32, device=device)
    wp.launch(trace, count, inputs=[chart], outputs=[output], device=device)
    return output.list()


def source_work(kind, point, rounds):
    """Estimate formula operations with each elementary call counted once."""
    x, y, _ = point
    if kind == "rc":
        if y == 0:
            return 0
        if x == y:
            return 1
        return 9
    if rounds == 0:
        # The small-r cylinder relation uses the existing RF evaluator.
        return None if kind == "cylinder" and x and y else 0
    # Count the circular correction formula even when its roots round equal.
    return (85 if kind == "cylinder" else 100) + 38*(rounds-1)


def evaluate_accuracy(cases, reference, kind, folder, device, precision):
    _, _, kernel, trace, _ = FUNCTIONS[kind]
    chart = wp.array(cases, dtype=scalar_t, device=device)
    output = wp.empty((len(cases), 1), dtype=scalar_t, device=device)
    wp.launch(kernel, len(cases), inputs=[chart], outputs=[output], device=device)
    counts = read_rounds(chart, trace, len(cases), device)
    mantissa, normal_exp = binary_format(precision)
    overflow = (2-Fraction(2)**(-mantissa-1))*Fraction(2)**(1-normal_exp)
    failures, max_ulp = 0, 0.
    with (folder / "accuracy.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y", "extra", "actual", "maple", "relative_error", "ulp_error",
                         "rounds", "estimated_ops", "status"))
        for point, expected, got, rounds in zip(cases, reference, output.list(), counts, strict=True):
            relative, ulps = None, None
            want_infinite = expected.is_infinite()
            if want_infinite or Fraction(expected) >= overflow:
                status = ("expected singularity" if want_infinite else "expected overflow") if got == math.inf else "incorrect infinite result"
            elif not math.isfinite(got):
                status = "nonfinite output"
            else:
                want = Fraction(expected)
                error = abs(Fraction.from_float(got)-want)
                relative = error_ratio(error, want)
                ulps = error_ratio(error, ulp_width(want, mantissa, normal_exp))
                max_ulp = max(max_ulp, ulps)
                status = "pass" if ulps <= ULP_LIMIT else "over ULP limit"
            if rounds == _RJ_LIMIT:
                status = "duplication limit reached"
            failures += status not in ("pass", "expected singularity", "expected overflow")
            writer.writerow((*point, got, expected, relative, ulps, rounds, source_work(kind, point, rounds), status))
    print(f"{len(cases)} inputs · max finite error {max_ulp:.4f} ULP · {failures} failed checks")
    return failures


def random_workload(kind, count, precision):
    rng = random.Random(SEED)
    points = []
    for _ in range(count):
        if kind == "cap":
            x, p, y = sorted(typed(1-rng.random(), precision) for _ in range(3))
            points.append((p, y, x))
        elif kind == "rc":
            a, b = sorted(typed(1-rng.random(), precision) for _ in range(2))
            points.append((a, b, 0.))
        else:
            points.append((typed(1-rng.random(), precision), typed(1-rng.random(), precision), 0.))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function", choices=FUNCTIONS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--oracle", choices=("mpmath", "maple"), default="mpmath",
                        help="Evaluate the checked Maple reductions in mpmath or directly in Maple")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--divisions", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", default=tuple(2**n for n in range(22)))
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.divisions, args.repeats, *args.sizes) < 1:
        parser.error("Divisions, repetitions and batch sizes must be positive")
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    device = wp.get_device(args.device)
    kind = args.function
    name, _, kernel, trace, workload_label = FUNCTIONS[kind]
    run_id = f"{kind}-{str(device).replace(':','-')}-{precision}"
    folder = args.output or ROOT / "results" / "carlson-third" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    cases, charts = evaluation_grid(kind, precision, args.divisions)
    if args.reference:
        reference = load_reference(cases, args.reference)
    else:
        reference = (maple_reference(cases, kind, args.maple, folder) if args.oracle == "maple"
                     else evaluate_maple_reductions(cases, kind))
        save_reference(cases, reference, folder)
    with wp.ScopedDevice(device):
        failures = evaluate_accuracy(cases, reference, kind, folder, device, precision)
        workload = random_workload(kind, max(args.sizes), precision)
        chart = wp.array(workload, dtype=scalar_t, device=device)
        count = min(len(workload), 65536)
        counts = read_rounds(chart, trace, count, device)
        estimates = [source_work(kind, point, rounds) for point, rounds in zip(workload[:count], counts, strict=True)]
        means = {"ops": mean(estimate for estimate in estimates if estimate is not None)}
        if trace is not None:
            means["rounds"] = mean(counts)
        (folder / "benchmark-work.json").write_text(json.dumps({"sample_count": count, "mean": means})+"\n")
        del workload
        time_evaluations(chart, device, args.sizes, args.repeats, folder, ((name, kernel, 1),))
    (folder / "run.json").write_text(json.dumps({
        "device": str(device), "device_name": device.name, "precision": precision, "warp": wp.__version__,
        "repeats": args.repeats, "accuracy_limit": {"metric": "ulp", "value": ULP_LIMIT},
        "workload": workload_label, "random_seed": SEED, "charts": charts,
        "reference_method": "Saved values from Maple identities" if args.reference else
                            f"Maple identities evaluated in {args.oracle}",
    }, separators=(",", ":"))+"\n")
    if failures:
        raise SystemExit(f"{failures} accuracy violations in {folder / 'accuracy.csv'}")


if __name__ == "__main__":
    main()
