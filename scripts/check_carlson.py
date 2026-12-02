"""Compare standalone Warp elliptic endpoints with Maple and time both pairs."""

import argparse
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.elliptic import (
    _DUPLICATION_LIMIT,
    _duplication_done,
    _duplication_step,
    carlson_rf_rd,
    legendre_fe,
)

from check_straight_moments import ROOT, adjacent, typed


@wp.kernel(enable_backward=False)
def carlson_pair(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    rf, rd = carlson_rf_rd(chart[row, 0], chart[row, 1])
    out[row, 0] = rf
    out[row, 1] = rd


@wp.kernel(enable_backward=False)
def legendre_pair(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    f, e = legendre_fe(chart[row, 2], chart[row, 0], chart[row, 1])
    out[row, 0] = f
    out[row, 1] = e


@wp.kernel(enable_backward=False)
def carlson_first(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    rf, _ = carlson_rf_rd(chart[row, 0], chart[row, 1])
    out[row, 0] = rf


@wp.kernel(enable_backward=False)
def carlson_second(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    _, rd = carlson_rf_rd(chart[row, 0], chart[row, 1])
    out[row, 0] = rd


@wp.kernel(enable_backward=False)
def legendre_first(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    f, _ = legendre_fe(chart[row, 2], chart[row, 0], chart[row, 1])
    out[row, 0] = f


@wp.kernel(enable_backward=False)
def legendre_second(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    _, e = legendre_fe(chart[row, 2], chart[row, 0], chart[row, 1])
    out[row, 0] = e


@wp.func
def duplication_rounds(x: scalar_t, y: scalar_t, z: scalar_t) -> int:
    rounds = int(0)
    for _ in range(wp.static(_DUPLICATION_LIMIT)):
        if _duplication_done(x, y, z):
            break
        x, y, z, _root_z, _shifted_z = _duplication_step(x, y, z)
        rounds += 1
    return rounds


@wp.kernel(enable_backward=False)
def count_rounds(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=wp.int32)):
    row = wp.tid()
    x, y = chart[row, 0], chart[row, 1]
    if y == scalar_t(0):
        out[row, 0] = 0
        out[row, 1] = 0
    elif y < scalar_t(0.5):
        out[row, 0] = duplication_rounds(x, y, scalar_t(1))
        out[row, 1] = duplication_rounds(x, scalar_t(1), y)
    else:
        rounds = duplication_rounds(x, y, scalar_t(1))
        out[row, 0] = rounds
        out[row, 1] = rounds


FUNCTIONS = ("RF", "RD", "F", "E")
PAIRS = (("carlson_pair", carlson_pair, 2), ("legendre_pair", legendre_pair, 2))
ISOLATED = tuple((name, kernel, 1) for name, kernel in zip(
    FUNCTIONS, (carlson_first, carlson_second, legendre_first, legendre_second), strict=True))


def logarithmic_levels(precision):
    exponents = [i / 2 for i in range(33)] + list(range(18, 34, 2)) + list(range(40, 65, 8))
    exponents += list(range(80, 129, 16))
    exponents += ([144, 149] if precision == "float32" else
                  [160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1022, 1074])
    return sorted({typed(2.0 ** -exponent, precision) for exponent in exponents})


def charts(precision, divisions=16, dense_corner=False, log_levels=()):
    grid = [(i/divisions, j/divisions) for j in range(1, divisions + 1) for i in range(j+1)]
    cases = grid + [(0.0, 0.0)]
    for y in (adjacent(0.5, -1, precision), adjacent(0.5, 1, precision),
              adjacent(1.0, -1, precision)):
        cases.extend([(0, y), (y/2, y), (y, y)])
    exponents = (8, 16, 24, 48, 96, 126, 149) if precision == "float32" else (
        8, 16, 48, 96, 192, 384, 768, 1022, 1074)
    ratios = (0, 0.5, 1)
    if dense_corner:
        exponents = sorted({4, 6, 12, 32, 64, 128, *exponents})
        ratios = (0, 0.125, 0.25, 0.5, 0.75, 0.875, 1)
    for exponent in exponents:
        y = math.ldexp(1.0, -exponent)
        cases.extend((ratio*y, y) for ratio in ratios)
    for j, y in enumerate(log_levels):
        cases.extend((x, y) for x in log_levels[:j+1])
        cases.append((0, y))
    rounded = [(typed(x, precision), typed(y, precision)) for x, y in cases]
    results = [(x, y, typed(math.sqrt(1-x), precision)) for x, y in rounded]
    results.append((1, 1, math.ldexp(1.0, -20 if precision == "float32" else -40)))
    return list(dict.fromkeys(results)), results[:len(grid)]


def maple_references(chart, maple, output):
    source = ['read "maple/carlson_reference.mpl":']
    for x, y, sine in chart:
        # Resolve both the distance from unit amplitude and the complement
        # before Maple evaluates F, E and their difference.
        smallest = min((value for value in (x, y) if value > 0), default=1.0)
        digits = 80 - math.floor(math.log10(smallest))
        args = ",".join(str(Fraction(v)) for v in (x, y, sine))
        source.extend((
            f"Digits:={digits}:",
            f"values:=CarlsonEndpoint({args}):",
            'printf("ROW %s\\n", StringTools:-Join([seq('
            'ifelse(values[j]=infinity,"Infinity",sprintf("%.45e",evalf(values[j]))),j=1..4)]," ")):',
        ))
    program = output / "reference.mpl"
    program.write_text("\n".join(source + ["quit:", ""]))
    proc = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    (output / "maple.log").write_text(proc.stdout + proc.stderr)
    rows = [tuple(map(Decimal, line.split()[1:])) for line in proc.stdout.splitlines()
            if line.startswith("ROW ")]
    if "Error," in proc.stdout + proc.stderr or len(rows) != len(chart) or any(len(r) != 4 for r in rows):
        raise RuntimeError(f"Incomplete Maple output in {output / 'maple.log'}")
    return rows


def source_work(name, y, rounds):
    """Count scalar formula operations with the other output eliminated."""
    if y == 0:
        return rounds, 0, 0, 0
    # Two arithmetic operations for the spread check. Each step uses three
    # square roots. The RD accumulation adds three operations and two divides.
    checks = 2 * min(rounds + 1, _DUPLICATION_LIMIT)
    if name in ("RF", "F"):
        return rounds, checks + 13*rounds + 26 + (name == "F"), 8, 3*rounds + 1
    if name == "RD":
        return rounds, checks + 18*rounds + 49, 2*rounds + 12, 3*rounds + 1
    e_work, e_divides, e_sqrts = (12, 3, 1) if y < 0.5 else (6, 1, 0)
    return (rounds, checks + 18*rounds + 26 + 49 + e_work,
            2*rounds + 8 + 12 + e_divides, 3*rounds + 2 + e_sqrts)


def trace_rounds(inputs, count, device):
    counts = wp.empty((count, 2), dtype=wp.int32, device=device)
    wp.launch(count_rounds, count, inputs=[inputs], outputs=[counts], device=device)
    return counts.list()


def check_accuracy(chart, expected, device, output, epsilon, evaluations=PAIRS):
    inputs = wp.array(chart, dtype=scalar_t, device=device)
    columns = []
    for _, kernel, width in evaluations:
        out = wp.empty((len(chart), width), dtype=scalar_t, device=device)
        wp.launch(kernel, len(chart), inputs=[inputs], outputs=[out], device=device)
        values = out.list()
        columns.extend(values[index::width] for index in range(width))
    rounds = trace_rounds(inputs, len(chart), device) if evaluations is ISOLATED else None

    maxima = [Decimal(0)] * 4
    header = "x,y,sine,function,actual,maple,relative_error"
    if rounds is not None:
        header += ",rounds,estimated_ops,estimated_divides,estimated_sqrts"
    rows = [header]
    for i, (args, values, reference) in enumerate(zip(chart, zip(*columns, strict=True), expected, strict=True)):
        for index, (got, want) in enumerate(zip(values, reference, strict=True)):
            measured = Decimal.from_float(got)
            if not want.is_finite() or want.is_zero():
                error = Decimal(0) if measured == want else Decimal("Infinity")
            else:
                error = abs(measured - want) / abs(want) if measured.is_finite() else Decimal("Infinity")
            maxima[index] = max(maxima[index], error)
            name = FUNCTIONS[index]
            work = source_work(name, args[1], rounds[2*i + index//2]) if rounds is not None else ()
            rows.append(",".join(map(str, (*args, name, got, want, error, *work))))
    (output / "accuracy.csv").write_text("\n".join(rows) + "\n")
    for name, error in zip(FUNCTIONS, maxima, strict=True):
        print(f"{name} max relative error on {len(chart)} charts: {error:.4g}")
    if any(error > 12 * epsilon for error in maxima):
        raise SystemExit(f"Elliptic endpoint accuracy exceeded 12 machine epsilons. See {output / 'accuracy.csv'}")


def random_chart(count):
    rng = random.Random(104729)
    precision = scalar_t.__name__
    chart = []
    for _ in range(count):
        a, b = rng.random(), rng.random()
        x, y = typed(min(a, b), precision), typed(max(a, b), precision)
        chart.append((x, y, typed(math.sqrt(1-x), precision)))
    return chart


def benchmark(grid, device, sizes, repeats, output, evaluations=PAIRS):
    rows = ["function,endpoint_evaluations,wall_ms,million_endpoints_per_s,cuda_event_ms"]
    block = 256
    if device.is_cuda:
        start_event = wp.Event(device, enable_timing=True)
        end_event = wp.Event(device, enable_timing=True)
    capacity = max(sizes)
    if evaluations is ISOLATED:
        samples = random_chart(capacity)
    else:
        samples = (grid * ((capacity + len(grid) - 1) // len(grid)))[:capacity]
    inputs = wp.array(samples, dtype=scalar_t, device=device)
    if evaluations is ISOLATED:
        count = min(65536, capacity)
        rounds = trace_rounds(inputs, count, device)
        averages = {}
        for index, name in enumerate(FUNCTIONS):
            work = (source_work(name, row[1], rounds[2*i + index//2])
                    for i, row in enumerate(samples[:count]))
            averages[name] = [statistics.mean(column) for column in zip(*work, strict=True)]
        (output / "benchmark-work.json").write_text(json.dumps({
            "sample_count": count, "mean_work": averages,
        }, indent=2) + "\n")
    del samples
    for label, kernel, width in evaluations:
        out = wp.empty((capacity, width), dtype=scalar_t, device=device)
        for count in sizes:
            command = wp.launch(kernel, count, inputs=[inputs], outputs=[out], device=device,
                                record_cmd=True, block_dim=block)
            command.launch()
            wp.synchronize_device(device)
            elapsed = []
            device_times = []
            for _ in range(repeats):
                if device.is_cuda:
                    wp.record_event(start_event)
                start = time.perf_counter()
                command.launch()
                if device.is_cuda:
                    wp.record_event(end_event)
                wp.synchronize_device(device)
                elapsed.append(time.perf_counter() - start)
                if device.is_cuda:
                    device_times.append(wp.get_event_elapsed_time(start_event, end_event))
            seconds = statistics.median(elapsed)
            event_ms = f"{statistics.median(device_times):.6f}" if device_times else ""
            rows.append(f"{label},{count},{1000*seconds:.6f},{count/seconds/1e6:.4f},{event_ms}")
    (output / "throughput.csv").write_text("\n".join(rows) + "\n")
    if device.is_cuda:
        sys.path.insert(0, str(ROOT.parent / "warpSPH" / "scripts" / "bench"))
        from chain_resources import resources

        attributes = {name: resources(kernel, str(device), block) for name, kernel, _ in evaluations}
        (output / "resources.json").write_text(json.dumps(attributes, indent=2) + "\n")
    print("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--isolated", action="store_true", help="Measure four one-output kernels")
    parser.add_argument("--divisions", type=int, help="Subdivisions of each axis of the reference chart")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    sizes = args.sizes or (tuple(2**n for n in range(22)) if args.isolated
                           else (1, 1024, 16384, 131072, 524288, 2097152))
    divisions = args.divisions if args.divisions is not None else (96 if args.isolated else 16)
    if min(sizes) < 1 or args.repeats < 1 or divisions < 1:
        parser.error("Batch sizes, repetitions, and chart subdivisions must be positive")
    precision, bits = {wp.float32: ("float32", 23), wp.float64: ("float64", 52)}[scalar_t]
    device = wp.get_device(args.device)
    output = ROOT / "results" / "carlson"
    if args.isolated:
        output = output / "isolated"
    output = output / f"{str(device).replace(':', '-')}-{precision}"
    output.mkdir(parents=True, exist_ok=True)
    log_levels = logarithmic_levels(precision) if args.isolated else []
    chart, grid = charts(precision, divisions, dense_corner=args.isolated, log_levels=log_levels)
    (output / "run.json").write_text(json.dumps({
        "device": str(device), "device_name": device.name, "precision": precision,
        "divisions": divisions, "regular_charts": len(grid), "accuracy_charts": len(chart),
        "linear_levels": [typed(i/divisions, precision) for i in range(divisions+1)],
        "log_levels": log_levels,
        "repeats": args.repeats, "isolated": args.isolated, "warp": wp.__version__,
    }, indent=2) + "\n")
    expected = maple_references(chart, args.maple, output)
    evaluations = ISOLATED if args.isolated else PAIRS
    with wp.ScopedDevice(device):
        check_accuracy(chart, expected, device, output, Decimal(2) ** -bits, evaluations)
        benchmark(grid, device, sizes, args.repeats, output, evaluations)


if __name__ == "__main__":
    main()
