"""Compare standalone Warp elliptic endpoints with Maple and time both pairs."""

import argparse
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import statistics
import subprocess
import sys
import time

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.elliptic import carlson_rf_rd, legendre_fe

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


def charts(precision):
    grid = [(i/16, j/16) for j in range(1, 17) for i in range(j+1)]
    cases = grid + [(0.0, 0.0)]
    for y in (adjacent(0.5, -1, precision), adjacent(0.5, 1, precision),
              adjacent(1.0, -1, precision)):
        cases.extend([(0, y), (y/2, y), (y, y)])
    exponents = (8, 16, 24, 48, 96, 126, 149) if precision == "float32" else (
        8, 16, 48, 96, 192, 384, 768, 1022, 1074)
    for exponent in exponents:
        y = math.ldexp(1.0, -exponent)
        cases.extend([(0, y), (y/2, y), (y, y)])
    rounded = [(typed(x, precision), typed(y, precision)) for x, y in cases]
    results = [(x, y, typed(math.sqrt(1-x), precision)) for x, y in rounded]
    results.append((1, 1, math.ldexp(1.0, -20 if precision == "float32" else -40)))
    return list(dict.fromkeys(results)), [(*xy, typed(math.sqrt(1-xy[0]), precision)) for xy in grid]


def maple_references(chart, maple, output):
    source = ['read "maple/carlson_reference.mpl":']
    for x, y, sine in chart:
        # Resolve both the small complementary argument and F-E in Maple.
        digits = 80 - math.floor(math.log10(y)) if y else 80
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


def check_accuracy(chart, expected, device, output, epsilon):
    inputs = wp.array(chart, dtype=scalar_t, device=device)
    out = wp.empty((len(chart), 2), dtype=scalar_t, device=device)
    actual = []
    for kernel in (carlson_pair, legendre_pair):
        wp.launch(kernel, len(chart), inputs=[inputs], outputs=[out], device=device)
        values = out.list()
        actual.append(list(zip(values[::2], values[1::2], strict=True)))

    maxima = [Decimal(0)] * 4
    rows = ["x,y,sine,function,actual,maple,relative_error"]
    names = ("RF", "RD", "F", "E")
    for args, rf_rd, fe, reference in zip(chart, *actual, expected, strict=True):
        for index, (got, want) in enumerate(zip((*rf_rd, *fe), reference, strict=True)):
            measured = Decimal.from_float(got)
            if not want.is_finite() or want.is_zero():
                error = Decimal(0) if measured == want else Decimal("Infinity")
            else:
                error = abs(measured - want) / abs(want) if measured.is_finite() else Decimal("Infinity")
            maxima[index] = max(maxima[index], error)
            rows.append(",".join(map(str, (*args, names[index], got, want, error))))
    (output / "accuracy.csv").write_text("\n".join(rows) + "\n")
    for name, error in zip(names, maxima, strict=True):
        print(f"{name} max relative error on {len(chart)} charts: {error:.4g}")
    if any(error > 12 * epsilon for error in maxima):
        raise SystemExit(f"Elliptic endpoint accuracy exceeded 12 machine epsilons. See {output / 'accuracy.csv'}")


def benchmark(grid, device, sizes, repeats, output):
    rows = ["function,endpoint_evaluations,wall_ms,million_endpoints_per_s,cuda_event_ms"]
    kernels = (carlson_pair, legendre_pair)
    block = 256
    if device.is_cuda:
        start_event = wp.Event(device, enable_timing=True)
        end_event = wp.Event(device, enable_timing=True)
    for count in sizes:
        samples = (grid * ((count + len(grid) - 1) // len(grid)))[:count]
        inputs = wp.array(samples, dtype=scalar_t, device=device)
        out = wp.empty((count, 2), dtype=scalar_t, device=device)
        for kernel in kernels:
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
            rows.append(f"{kernel.key},{count},{1000*seconds:.6f},{count/seconds/1e6:.4f},{event_ms}")
    (output / "throughput.csv").write_text("\n".join(rows) + "\n")
    if device.is_cuda:
        sys.path.insert(0, str(ROOT.parent / "warpSPH" / "scripts" / "bench"))
        from chain_resources import resources

        attributes = {kernel.key: resources(kernel, str(device), block) for kernel in kernels}
        (output / "resources.json").write_text(json.dumps(attributes, indent=2) + "\n")
    print("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--sizes", type=int, nargs="+", default=(1, 1024, 16384, 131072, 524288, 2097152))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("Batch sizes and repetitions must be positive")
    precision, bits = {wp.float32: ("float32", 23), wp.float64: ("float64", 52)}[scalar_t]
    device = wp.get_device(args.device)
    output = ROOT / "results" / "carlson" / f"{str(device).replace(':', '-')}-{precision}"
    output.mkdir(parents=True, exist_ok=True)
    chart, grid = charts(precision)
    expected = maple_references(chart, args.maple, output)
    with wp.ScopedDevice(device):
        check_accuracy(chart, expected, device, output, Decimal(2) ** -bits)
        benchmark(grid, device, args.sizes, args.repeats, output)


if __name__ == "__main__":
    main()
