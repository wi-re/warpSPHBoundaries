"""Latency of production reflected kernels on one registered gas column.

One untouched RHS records the face and gas views, actual inputs, and outputs.
CUDA events bracket one eager evaluator or one single-node graph replay.
Both reuse the packed gas adjacency. Eager time includes Fluxbridge dispatch
and view binding. Rates use host time to completion including the event wait.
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
import struct
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from warpSPHBootstrap import bootstrap


def launch_kind(kernel, inputs):
    from warpSPHCore import SupportScheme

    name = kernel.func.__name__.removeprefix('_complete_')
    if name in ('moments', 'density', 'velocity_gradient'):
        return name, SupportScheme.Scatter, inputs[0]
    if name == 'gather':
        return ('gather_mass' if inputs[7] else 'gather_count', SupportScheme(inputs[1].value), inputs[3])
    if name == 'owen':
        return name, SupportScheme.Gather, inputs[2]
    if name == 'divergence':
        return name, SupportScheme.SuperSymmetric, inputs[2]
    if name == '_add_reflected_pressure_sums':
        return ('pressure_sums' if inputs[7] is not None else 'number_density_sums', SupportScheme.Gather, inputs[3])
    raise ValueError(f'Unrecognized interval reflection kernel {kernel.func.__name__}')


def record_launches(case, scheme, device, precision):
    import torch
    from warpSPH.modules.crk.analytic import CRKContinuation
    from warpSPH.modules.pesph.initialization import initializePESPHState
    from warpSPH.modules.timestep.pesph import pesphTimestep
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    spec = CaseSpec(scheme=scheme, params=dict(case.params, wallRepresentation='reflected'), **case.defaults)
    context = prepareContext(case, spec.merged(device=device, precision=precision, execution='eager',
                                               supportMode='KernelMeanSymmetric'))
    system = case.buildSystem(context)
    _requireElementBodies(context, system)
    _requireElementTerms(context, system)
    if scheme == 'PESPH':
        initializePESPHState(system, context.config, context.schemeConfig)
        context.config.dt = pesphTimestep(context, system)
    dt = context.config.dt
    configuration = dict(config=context.config, schemeConfig=context.schemeConfig)
    weights = tuple(map(float, context.integrator.function.butcherTableau.b))
    initializeSystem(system, dt, stageWeights=weights, **configuration)
    stage = system.initializeNewState(**configuration)
    stage.t = system.t
    launches = {}
    calls = {}
    evaluate = CRKContinuation.evaluate

    def snapshot(values):
        return tuple(value.clone() if isinstance(value, torch.Tensor) else value for value in values)

    def observe(continuation, state, domain, kernel, inputs=(), outputs=()):
        operation = kernel['intervals'] if isinstance(kernel, dict) else kernel
        if operation.func.__module__.rsplit('.', 1)[-1] not in ('reflected', 'reflectedScatter'):
            return evaluate(continuation, state, domain, kernel, inputs, outputs)
        name, mode, gas = launch_kind(operation, inputs)
        key = name, mode.name
        calls[key] = calls.get(key, 0) + 1
        # CompSPH can gather before and after its clamp, and PESPH may
        # launch its Newton constraint repeatedly. Keep one replay per
        # operator and mode, and report how often the stage called each.
        if key in launches:
            return evaluate(continuation, state, domain, kernel, inputs, outputs)
        seeds = snapshot(outputs)
        result = evaluate(continuation, state, domain, kernel, inputs, outputs)
        pairs, faces, exact_pairs = active_pairs(state, continuation.adjacencies['intervals'], gas, mode)
        if name == 'moments' and (outputs[-1] - seeds[-1]).sum().item() != pairs:
            raise RuntimeError('Reflected pair count differs from the live CRK moment increment.')
        launches[key] = SimpleNamespace(
            name=name, mode=mode.name, pairs=pairs, faces=faces, exact_pairs=exact_pairs,
            continuation=continuation, domain=domain, kernel=kernel, inputs=snapshot(inputs),
            state=SimpleNamespace(positions=state.positions.clone(), supports=state.supports.clone()),
            seeds=seeds, expected=snapshot(outputs))
        return result

    stage_index = {'stageIndex': 0} if 'stageIndex' in inspect.signature(context.stepFunction).parameters else {}
    with patch.object(CRKContinuation, 'evaluate', observe):
        _, (_, _, boundary, _) = evaluate_stage(0, system, stage, dt, context.stepFunction,
                                               **stage_index, **configuration)
    if boundary.status.item():
        raise RuntimeError('Registered stage returned invalid wall status.')
    required = {
        'CRKSPH': {'owen', 'gather_count', 'gather_mass', 'moments', 'density', 'velocity_gradient'},
        'CompSPH': {'owen', 'gather_mass', 'divergence'},
        'PESPH': {'number_density_sums', 'pressure_sums'},
    }[scheme]
    seen = {launch.name for launch in launches.values()}
    if seen != required:
        raise RuntimeError(f'Incomplete {scheme} stage recording. Missing {required - seen}, extra {seen - required}')
    for key, launch in launches.items():
        launch.stage_calls = calls[key]
    return launches.values(), context.schemeConfig.adaptiveSupportScheme.name


def active_pairs(state, elements, gas, mode):
    import warp as wp
    from warpSPHCore import SupportScheme

    # Keep the exact represented-input count alongside the runtime count.
    # The Warp predicate rounds each subtraction and then rounds the sum,
    # which can change strict support membership at the kernel rim.
    precision = struct.Struct('=f' if state.positions.element_size() == 4 else '=d')

    def round_scalar(value):
        return precision.unpack(precision.pack(value))[0]

    x = state.positions[:, 0].tolist()
    exact_x = list(map(Fraction, x))
    supports = state.supports.tolist()
    exact_supports = {support: Fraction(support) for support in supports}
    maximum = max(supports)
    faces = wp.to_torch(elements._group.world_points)[:, :, 0].tolist()
    offsets = wp.to_torch(gas.neighborOffsets).tolist()
    sizes = wp.to_torch(gas.numNeighbors).tolist()
    donors = wp.to_torch(gas.neighborList).tolist()
    element_counts = elements.csr.numNeighbors.tolist()
    if len(sizes) != len(x):
        raise RuntimeError('The interval latency driver requires a flat gas CSR.')
    query_rows = 0
    pairs = 0
    exact_pairs = 0
    for face, outer in faces:
        exact_gap = [position - Fraction(face) for position in exact_x]
        runtime_gap = [round_scalar(position - face) for position in x]
        extent = round_scalar(outer - face)
        if any(gap * (1 if outer > face else -1) > 0 for gap in exact_gap):
            raise RuntimeError('Registered stage crossed a face.')
        for i, gap in enumerate(runtime_gap):
            if abs(gap) >= maximum and abs(exact_gap[i]) >= exact_supports[maximum]:
                continue
            if mode is SupportScheme.Scatter and not element_counts[i]:
                continue
            active_row = 0
            for j in donors[offsets[i]:offsets[i] + sizes[i]]:
                if mode is SupportScheme.Gather:
                    reach = supports[i]
                elif mode is SupportScheme.Scatter:
                    reach = supports[j]
                elif mode in (SupportScheme.SuperSymmetric, SupportScheme.KernelMeanSymmetric):
                    reach = max(supports[i], supports[j])
                else:
                    raise ValueError(f'Unrecognized reflected support mode {mode.name}')
                if abs(round_scalar(gap + runtime_gap[j])) < reach:
                    if abs(runtime_gap[j]) > abs(extent):
                        raise RuntimeError('Active reflection outside interval depth.')
                    active_row += 1
                exact_pairs += abs(exact_gap[i] + exact_gap[j]) < exact_supports[reach]
            pairs += active_row
            query_rows += active_row > 0
    return pairs, query_rows, exact_pairs


def replay_outputs(seeds):
    return tuple(seed.clone() if seed is not None else None for seed in seeds)


def validate(launch, outputs):
    import torch

    if launch.continuation.status.item():
        raise RuntimeError("Replayed wall operator set invalid status.")
    for actual, expected in zip(outputs, launch.expected):
        if actual is not None:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def measure_launch(launch, device, repeats, summarize):
    outputs = replay_outputs(launch.seeds)

    def call():
        launch.continuation.evaluate(launch.state, launch.domain, launch.kernel, launch.inputs, outputs)

    def reset():
        for output, seed in zip(outputs, launch.seeds):
            if output is not None:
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
    parser.add_argument("--scheme", choices=("CRKSPH", "CompSPH", "PESPH"), default="CRKSPH")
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
    if args.repeats < 1:
        parser.error("Repeats must be positive.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    core_root = Path(inspect.getfile(warpSPHCore)).resolve().parents[2]
    sys.path.insert(0, str(core_root / "scripts" / "benchmarks"))
    from _single_device import summarize

    records = []
    launches, support_scheme = record_launches(case, args.scheme, args.device, args.precision)
    for launch in launches:
        if launch.pairs == 0:
            raise RuntimeError(f"Expected active reflected interactions for {launch.name}.")
        base = dict(operator=launch.name, support_mode=launch.mode, stage_calls=launch.stage_calls,
                    gas_rows=len(launch.state.supports), active_rows=launch.faces, active_pairs=launch.pairs,
                    exact_support_pairs=launch.exact_pairs)
        if args.inspect_only:
            outputs = replay_outputs(launch.seeds)
            launch.continuation.evaluate(launch.state, launch.domain, launch.kernel, launch.inputs, outputs)
            validate(launch, outputs)
            records.append(base)
            print(base, flush=True)
            continue
        for mode, latency, submission, completed in measure_launch(launch, device, args.repeats, summarize):
            record = dict(**base, mode=mode, stream_us=latency, submission_us=submission, completion_us=completed,
                          million_active_query_faces_per_second=launch.faces / completed["median"],
                          observed_million_active_pairs_per_second=launch.pairs / completed["median"])
            records.append(record)
            print(record, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(case=args.case, scheme=args.scheme, support_scheme=support_scheme,
                                           precision=args.precision, device=args.device,
                                           gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                           workload="registered initial stage, small-batch latency",
                                           repeats=args.repeats, results=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
