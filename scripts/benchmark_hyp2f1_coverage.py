"""Time finite Gauss values on matched and newly supported CUDA workloads."""

import argparse
import importlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_hyp2f1 import (
    ROOT, SEED, ULP_LIMIT, evaluate, load_reference, random_point, typed, validate, validation_grid,
)


BASELINE = "8b2d26d"
SOURCE = "src/warpSPHBoundaries/fluxbridge/math"


def load_baseline(ref, directory):
    folder = directory / "gauss_benchmark_baseline"
    folder.mkdir()
    (folder / "__init__.py").touch()
    for filename in ("hypergeometric.py", "elementary.py", "elliptic.py"):
        source = subprocess.check_output(["git", "show", f"{ref}:{SOURCE}/{filename}"], cwd=ROOT)
        (folder / filename).write_bytes(source)
    sys.path.insert(0, str(directory))
    try:
        previous = importlib.import_module("gauss_benchmark_baseline.hypergeometric").hyp2f1
    finally:
        sys.path.pop(0)

    @wp.kernel(enable_backward=False)
    def evaluate_baseline(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        out[i, 0] = previous(chart[i, 0], chart[i, 1], chart[i, 2], chart[i, 3])

    return evaluate_baseline


def select_inputs(device, precision, baseline, capacity, pool_limit):
    rng = random.Random(SEED)
    common, new = [], []
    counts = dict.fromkeys(("neither", "new_only", "baseline_only", "common"), 0)
    block = min(65_536, capacity)
    for start in range(0, pool_limit, block):
        batch = min(block, pool_limit-start)
        points = [tuple(typed(value, precision) for value in random_point(rng)) for _ in range(batch)]
        inputs = wp.array(points, dtype=scalar_t, device=device)
        old = wp.empty((batch, 1), dtype=scalar_t, device=device)
        current = wp.empty_like(old)
        wp.launch(baseline, batch, inputs=[inputs], outputs=[old], device=device)
        wp.launch(evaluate, batch, inputs=[inputs], outputs=[current], device=device)
        for point, previous, revised in zip(points, old.list(), current.list(), strict=True):
            old_finite, new_finite = math.isfinite(previous), math.isfinite(revised)
            key = ("neither", "new_only", "baseline_only", "common")[2*old_finite + new_finite]
            counts[key] += 1
            if key == "common" and len(common) < capacity:
                common.append(point)
            elif key == "new_only" and len(new) < capacity:
                new.append(point)
        if len(common) == len(new) == capacity:
            return common, new, counts
    raise ValueError(f"Unable to fill both workloads to {capacity:,} inputs from the sampled pool {counts}")


def write_runs(device, precision, args, baseline, baseline_hash):
    count = max(args.sizes)
    common, new, counts = select_inputs(device, precision, baseline, count, args.pool_limit or 16*count)
    inputs = wp.array(common, dtype=scalar_t, device=device)
    points, charts, controls = validation_grid(precision)
    reference = load_reference(points, args.reference)
    metadata = {
        "device": str(device), "device_name": device.name, "precision": precision, "warp": wp.__version__,
        "repeats": args.repeats, "random_seed": SEED, "accuracy_limit": {"metric": "ulp", "value": ULP_LIMIT},
        "charts": charts, "workload": "Finite values from matched randomized Gauss inputs",
        "reference_method": "Maple hypergeom on the exact binary inputs",
    }
    evidence = {"baseline_commit": baseline_hash, "pool": counts, "seed": SEED, "timed_inputs_per_group": count}
    for label, kernel, required in (("baseline", baseline, set()), ("current", evaluate, controls)):
        folder = args.output / label / f"{str(device).replace(':', '-')}-{precision}"
        folder.mkdir(parents=True, exist_ok=True)
        if validate(points, reference, required, device, precision, folder, kernel):
            raise ValueError(f"{label} did not pass the Gauss accuracy grid")
        time_evaluations(inputs, device, args.sizes, args.repeats, folder, (("Hyp2F1", kernel, 1),))
        if label == "current":
            extra = folder / "new-only"
            extra.mkdir(exist_ok=True)
            extra_inputs = wp.array(new, dtype=scalar_t, device=device)
            time_evaluations(extra_inputs, device, args.sizes, args.repeats, extra, (("Hyp2F1", kernel, 1),))
        (folder/"coverage-pool.json").write_text(json.dumps(evidence, indent=2)+"\n")
        (folder/"run.json").write_text(json.dumps({**metadata, "coverage_benchmark": True})+"\n")
    print(f"{precision} classification of {sum(counts.values()):,} randomized inputs: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"gauss-matched-coverage")
    parser.add_argument("--sizes", type=int, nargs="+", default=tuple(2**n for n in range(21)))
    parser.add_argument("--pool-limit", type=int, help="Maximum random inputs to classify (default: 16 times largest batch)")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.repeats, *args.sizes) < 1:
        parser.error("Repetitions and batch sizes must be positive")
    if args.pool_limit is not None and args.pool_limit < max(args.sizes):
        parser.error("The classification pool must be at least as large as the largest batch")
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("The matched throughput benchmark requires CUDA")
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    baseline_hash = subprocess.check_output(["git", "rev-parse", "--verify", f"{args.baseline}^{{commit}}"],
                                            cwd=ROOT, text=True).strip()
    with TemporaryDirectory(prefix="gauss-baseline-") as directory:
        baseline = load_baseline(baseline_hash, Path(directory))
        write_runs(device, precision, args, baseline, baseline_hash)


if __name__ == "__main__":
    main()
