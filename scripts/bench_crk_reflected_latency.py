"""Latency of production reflected kernels on one registered CRK column.

One untouched RHS records the face and gas views, actual inputs, and outputs.
CUDA events bracket one eager evaluator or one single-node graph replay.
Both reuse the packed gas views, so eager timing excludes gas packing.
Rates use host time to completion including the end event and wait.
Stream intervals can miss submission time when CUDA batches event records.
Buffer resets and output checks run outside the timed interval. Active
counts come from physical image geometry and exclude merely eligible
candidates. These are finite-case rates, without a large-batch scaling claim.
"""

import argparse
from fractions import Fraction
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from warpSPHBootstrap import bootstrap


def record_launches(case, device, precision):
    from warpSPH.modules.crk.analytic import CRKContinuation
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    context = prepareContext(case, spec.merged(device=device, precision=precision,
                                               supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(context)
    launches = []
    evaluate = CRKContinuation.evaluate

    def observe(continuation, state, domain, kernel, inputs=(), outputs=()):
        if kernel.func.__module__.rsplit(".", 1)[-1] not in ("reflected", "reflectedScatter"):
            return evaluate(continuation, state, domain, kernel, inputs, outputs)
        seeds = tuple(t.clone() for t in outputs)
        result = evaluate(continuation, state, domain, kernel, inputs, outputs)
        launches.append(SimpleNamespace(
            continuation=continuation, domain=domain, kernel=kernel, inputs=tuple(inputs),
            state=SimpleNamespace(positions=state.positions, supports=state.supports),
            seeds=seeds, expected=tuple(t.clone() for t in outputs),
        ))
        return result

    with patch.object(CRKContinuation, "evaluate", observe):
        _, _, _, boundary, _ = context.stepFunction(system, context.config.dt, context.config, context.schemeConfig)
    if boundary.status.item():
        raise RuntimeError("Registered stage returned invalid wall status.")
    kernels = {launch.kernel.func.__name__ for launch in launches}
    if len(launches) != 6 or len(kernels) != 5:
        raise RuntimeError(f"Expected 6 launches of 5 reflected kernels, saw {len(launches)} of {kernels}.")
    return launches, boundary.groups['intervals'].world_points


def active_pairs(launch, points, gather):
    import warp as wp

    x = [Fraction(value) for value in launch.state.positions[:, 0].tolist()]
    supports = [Fraction(value) for value in launch.state.supports.tolist()]
    points = wp.to_torch(points)
    faces = [[Fraction(value) for value in row] for row in points[:, :, 0].tolist()]
    query_rows = set()
    pairs = 0
    for face, outer in faces:
        gap = [(value - face) if outer < face else (face - value) for value in x]
        if min(gap) < 0:
            raise RuntimeError("Registered stage crossed a face.")
        max_support = max(supports)
        for i, distance in enumerate(gap):
            if distance >= max_support:
                continue
            for donor_distance, donor_support in zip(gap, supports):
                if distance + donor_distance < (supports[i] if gather else donor_support):
                    if donor_distance > abs(outer - face):
                        raise RuntimeError("Active reflection outside interval depth.")
                    pairs += 1
                    query_rows.add((i, face))
    return pairs, len(query_rows)


def validate(launch, outputs):
    import torch

    if launch.continuation.status.item():
        raise RuntimeError("Replayed wall operator set invalid status.")
    for actual, expected in zip(outputs, launch.expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def measure_launch(launch, device, repeats, summarize):
    import torch

    outputs = tuple(torch.empty_like(t) for t in launch.seeds)

    def call():
        launch.continuation.evaluate(launch.state, launch.domain, launch.kernel, launch.inputs, outputs)

    def reset():
        for output, seed in zip(outputs, launch.seeds):
            output.copy_(seed)

    yield from measure_replay(call, reset, lambda: validate(launch, outputs), device, repeats, summarize)


def measure_replay(call, reset, check, device, repeats, summarize):
    import torch

    for _ in range(3):
        reset()
        call()
    check()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    reset()
    with torch.cuda.graph(graph):
        call()
    reset()
    graph.replay()
    check()
    for label, submit in (("eager", call), ("graph", graph.replay)):
        elapsed, submitted, completed = [], [], []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        end.record()
        for _ in range(repeats):
            reset()
            torch.cuda.current_stream(device).synchronize()
            start.record()
            clock = perf_counter()
            submit()
            submitted.append((perf_counter() - clock) * 1e6)
            end.record()
            end.synchronize()
            completed.append((perf_counter() - clock) * 1e6)
            elapsed.append(start.elapsed_time(end) * 1e3)
        check()
        yield label, summarize(elapsed), summarize(submitted), summarize(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("closedBox", "shockReflection"), default="closedBox")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect-only", action="store_true", help="Check stage recording without timing.")
    args = parser.parse_args()
    bootstrap(precision=args.precision, setArchList=False)
    import torch
    import warpSPHCore
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase
    from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase

    case = {"closedBox": closedBoxCase, "shockReflection": shockReflectionCase}[args.case]
    device = torch.device(args.device)
    if device.type != "cuda" and not args.inspect_only:
        parser.error("Only CUDA latency is measured.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    core_root = Path(inspect.getfile(warpSPHCore)).resolve().parents[2]
    sys.path.insert(0, str(core_root / "scripts" / "benchmarks"))
    from _single_device import summarize

    records = []
    launches, points = record_launches(case, args.device, args.precision)
    for launch in launches:
        function = launch.kernel.func
        gather = function.__module__.endswith(".reflected")
        name = function.__name__.removeprefix("_complete_")
        if name == "gather":
            name = "gather_mass" if launch.inputs[-1] else "gather_count"
        pairs, active_rows = active_pairs(launch, points, gather)
        if pairs == 0:
            raise RuntimeError(f"Expected active reflected interactions for {name}.")
        base = dict(operator=name, gas_rows=len(launch.state.supports), active_rows=active_rows, active_pairs=pairs)
        if args.inspect_only:
            outputs = tuple(t.clone() for t in launch.seeds)
            launch.continuation.evaluate(launch.state, launch.domain, launch.kernel, launch.inputs, outputs)
            validate(launch, outputs)
            records.append(base)
            print(base, flush=True)
            continue
        for mode, latency, submission, completed in measure_launch(launch, device, args.repeats, summarize):
            record = dict(**base, mode=mode, stream_us=latency, submission_us=submission, completion_us=completed,
                          million_active_query_faces_per_second=active_rows / completed["median"],
                          observed_million_active_pairs_per_second=pairs / completed["median"])
            records.append(record)
            print(record, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(case=args.case, precision=args.precision, device=args.device,
                                           gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                           workload="registered initial stage, small-batch latency",
                                           repeats=args.repeats, results=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
