"""Time a straight-moment candidate on the same typed geometry used for its Maple check."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from check_straight_moments import KERNELS, load_adapter


def workload(cases, shape, name):
    key = "triangle" if shape == "triangle" else "loops"
    if name == "registered":
        chosen = [case for case in cases if key in case and case["id"].startswith("drivenSquare-")]
    elif name == "short-edge":
        label = "short-edge" if shape == "triangle" else "short-edge-loop"
        chosen = [case for case in cases if case["id"] == label]
    else:
        prefix = f"chord-strip-{name}-"
        components = ("triangle-a", "triangle-b") if shape == "triangle" else ("loop",)
        labels = {prefix + component for component in components}
        chosen = [case for case in cases if case["id"] in labels]
    if not chosen:
        raise ValueError(f"Reference lacks {shape} cases for {name}")
    return chosen


def measure(adapter, source, kernel, device, sizes, repeats):
    import warp as wp

    count = max(sizes)
    cases = [source[i % len(source)] for i in range(count)]
    operation, dim, inputs, outputs = adapter.prepare_benchmark(cases, kernel)
    if dim != count or any(out.device != device for out in outputs):
        raise ValueError("Expected one result row per query on the requested device")
    # The first n threads read exactly the first n prepared queries.
    # Exclude device allocation, compilation, and host reference comparisons.
    wp.launch(operation, dim, inputs=inputs, outputs=outputs, device=device)
    wp.synchronize_device(device)
    props = wp.get_cuda_kernel_properties(operation, device) if device.is_cuda else {}
    if device.is_cuda:
        start_event = wp.Event(device, enable_timing=True)
        end_event = wp.Event(device, enable_timing=True)
    per_query = [sum(map(len, c["loops"])) if "loops" in c else 1 for c in source]
    for size in sizes:
        elapsed = []
        device_times = []
        for _ in range(repeats):
            if device.is_cuda:
                wp.record_event(start_event)
            start = perf_counter()
            wp.launch(operation, size, inputs=inputs, outputs=outputs, device=device)
            if device.is_cuda:
                wp.record_event(end_event)
            wp.synchronize_device(device)
            elapsed.append(perf_counter() - start)
            if device.is_cuda:
                device_times.append(wp.get_event_elapsed_time(start_event, end_event) * 1e-3)
        cycles, tail = divmod(size, len(source))
        interactions = cycles * sum(per_query) + sum(per_query[:tail])
        wall = median(elapsed)
        event = median(device_times) if device_times else None
        yield dict(queries=size, interactions=interactions, wall_seconds=wall,
                   event_seconds=event, million_interactions_per_second=interactions / (1e6 * wall),
                   register_count=props.get("register_count"),
                   local_bytes_per_thread=props.get("local_memory_size"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workload", choices=["registered", "short-edge", "partial-grazing",
                                                "below-knot", "across-origin"], default="registered")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    parser.add_argument("--shapes", nargs="+", choices=["triangle", "polygon"], default=["triangle", "polygon"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("Batch sizes and repetitions must be positive")
    reference = json.loads(args.reference.read_text())
    precision = reference["precision"]
    os.environ["warpSPHCore_PRECISION"] = precision
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t

    if scalar_t.__name__ != precision:
        raise ValueError(f"Core precision must match {precision}")
    device = wp.get_device(args.device)
    columns = ["device", "precision", "workload", "shape", "kernel", "queries", "interactions",
               "wall_seconds", "event_seconds", "million_interactions_per_second",
               "register_count", "local_bytes_per_thread"]
    with wp.ScopedDevice(device), load_adapter(args.adapter) as adapter, args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for shape in args.shapes:
            source = workload(reference["cases"], shape, args.workload)
            for kernel in args.kernels:
                for row in measure(adapter, source, kernel, device, args.sizes, args.repeats):
                    writer.writerow(dict(device=device, precision=precision, workload=args.workload,
                                         shape=shape, kernel=kernel, **row))
                out.flush()


if __name__ == "__main__":
    main()
