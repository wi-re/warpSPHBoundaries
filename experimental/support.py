"""Shared helpers of the experimental checks: typed inputs, timing and error units."""

from fractions import Fraction
import json
from math import inf
import math
from pathlib import Path
import statistics
import struct
import sys
import time

import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kernel_resources import capture  # noqa: E402,F401


def typed(value, precision):
    if precision == "float64":
        return float(value)
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def adjacent(value, direction, precision):
    if precision == "float64":
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    bits, = struct.unpack("I", struct.pack("f", value))
    return struct.unpack("f", struct.pack("I", bits + direction))[0]


def binary_format(precision):
    return {"float32": (23, -126), "float64": (52, -1022)}[precision]


def ulp_width(magnitude, mantissa_bits, normal_exp):
    """Return the exact binary spacing in the reference binade."""
    exponent = normal_exp
    if magnitude >= Fraction(2)**normal_exp:
        exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
        if magnitude < Fraction(2)**exponent:
            exponent -= 1
    return Fraction(2)**(exponent-mantissa_bits)


def error_ratio(numerator, denominator):
    try:
        return float(numerator / denominator)
    except OverflowError:
        return inf


def time_evaluations(inputs, device, sizes, repeats, output, evaluations, extra_inputs=()):
    """Time standalone Warp endpoint kernels on their supplied input array."""
    rows = ["function,endpoint_evaluations,wall_ms,million_endpoints_per_s,cuda_event_ms,"
            "wall_min_ms,wall_max_ms,cuda_event_min_ms,cuda_event_max_ms"]
    trials = ["function,endpoint_evaluations,repeat,wall_ms,cuda_event_ms"]
    block = 256
    if device.is_cuda:
        start_event = wp.Event(device, enable_timing=True)
        end_event = wp.Event(device, enable_timing=True)
    capacity = max(sizes)
    for label, kernel, width in evaluations:
        out = wp.empty((capacity, width), dtype=inputs.dtype, device=device)
        for count in sizes:
            command = wp.launch(kernel, count, inputs=[inputs, *extra_inputs], outputs=[out], device=device,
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
            event_extrema = f"{min(device_times):.6f},{max(device_times):.6f}" if device_times else ","
            rows.append(f"{label},{count},{1000*seconds:.6f},{count/seconds/1e6:.4f},{event_ms},"
                        f"{1000*min(elapsed):.6f},{1000*max(elapsed):.6f},{event_extrema}")
            for repeat, wall in enumerate(elapsed):
                event = f"{device_times[repeat]:.6f}" if device_times else ""
                trials.append(f"{label},{count},{repeat+1},{1000*wall:.6f},{event}")
    (output / "throughput.csv").write_text("\n".join(rows) + "\n")
    (output / "timing-trials.csv").write_text("\n".join(trials) + "\n")
    if device.is_cuda:
        sys.path.insert(0, str(ROOT.parent / "warpSPH" / "scripts" / "bench"))
        from chain_resources import resources

        attributes = {name: resources(kernel, str(device), block) for name, kernel, _ in evaluations}
        (output / "resources.json").write_text(json.dumps(attributes, indent=2) + "\n")
    print("\n".join(rows))
