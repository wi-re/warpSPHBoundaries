"""Latency of production reflected kernels on registered gas-wall cases.

Record the initial production RHS, plus meshless startup moments and CFL.
CUDA events bracket one eager evaluator or one single-node graph replay.
Both reuse the packed gas adjacency. Interval eager time includes Fluxbridge
dispatch and view binding. Bow shock replays the bound Warp launches. Rates use host time to completion including the event wait.
Stream intervals can miss submission time when CUDA batches event records.
Buffer resets and output checks run outside the timed interval. Active
query-face counts use the physical support or trace, and image counts use
the live gas CSR and support. The traction projection count is the union
of incidence and trace pairs, counted once even when the projection loops
over them repeatedly. Riemann pressure evaluation between the traction
kernels is outside this timing. These are finite-case latency and effective
rates, without a large-batch scaling claim.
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

    module = kernel.func.__module__
    name = kernel.func.__name__.removeprefix('_complete_')
    if module.endswith('.meshless.walls'):
        if name in ('moments', 'gradients'):
            return f'meshless_{name}', SupportScheme.Gather, inputs[3]
        if name == '_limit_wall_dt':
            return 'wall_cfl', None, None
    if module.endswith('.compressibleWall.crkTraction'):
        if name == '_project_face':
            return 'traction_projection', None, None
        if name == '_apply_traction':
            return 'traction_apply', None, None
    if module.rsplit('.', 1)[-1] not in ('reflected', 'reflectedScatter'):
        return None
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


def record_launches(case, scheme, device, precision, order):
    import torch
    import warp as wp
    from warpSPHBoundaries import fluxbridge as fb
    from warpSPH.modules.pesph.initialization import initializePESPHState
    from warpSPH.modules.timestep.pesph import pesphTimestep
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    meshless = scheme in ('MFM', 'MFV')
    spec = CaseSpec(scheme=scheme, params=dict(case.params, wallRepresentation='reflected'), **case.defaults)
    options = (dict(schemeOverrides={'order': order, 'closure': 'none'}) if meshless
               else dict(supportMode='KernelMeanSymmetric'))
    context = prepareContext(case, spec.merged(device=device, precision=precision, execution='eager', **options))
    configuration = dict(config=context.config, schemeConfig=context.schemeConfig)
    launches = {}
    calls = {}
    evaluate = fb.evaluate
    phase = 'startup'

    def copy_input(value):
        if isinstance(value, wp.array):
            return wp.from_torch(wp.to_torch(value).clone(), dtype=value.dtype)
        return value

    def observe(adjacencies, positions, supports, domain, *, operation, status, inputs=(), outputs=(),
                by_element=False):
        description = launch_kind(operation['intervals'], inputs) if 'intervals' in operation else None
        arguments = dict(operation=operation, status=status, inputs=inputs, outputs=outputs, by_element=by_element)
        if description is None or (phase == 'startup' and not meshless):
            return evaluate(adjacencies, positions, supports, domain, **arguments)
        name, mode, gas = description
        if not meshless and mode is None:
            return evaluate(adjacencies, positions, supports, domain, **arguments)
        label = mode.name if mode is not None else None
        key = name, label
        calls[key] = calls.get(key, 0) + 1
        # Retain one launch per operator/mode even when a support solve or
        # a second geometry build invokes it again. Record the call count.
        if key in launches:
            return evaluate(adjacencies, positions, supports, domain, **arguments)
        tensors = tuple(wp.to_torch(value) if value is not None else None for value in outputs)
        if name.startswith('traction'):
            # Both traction kernels overwrite every output. Their real
            # output buffers start uninitialized and need no replay seed.
            seeds = tuple(torch.zeros_like(value) for value in tensors)
        else:
            seeds = replay_outputs(tensors)
        frozen_inputs = tuple(copy_input(value) for value in inputs)
        result = evaluate(adjacencies, positions, supports, domain, **arguments)
        expected = replay_outputs(tensors)
        elements = adjacencies['intervals']
        if mode is None:
            counts = wall_face_counts(positions, supports, elements, name, inputs)
            if name == 'wall_cfl':
                counts['limited_rows'] = (expected[0] < seeds[0]).sum().item()
        else:
            deficient = wp.to_torch(inputs[-1]).tolist() if name == 'meshless_gradients' else None
            pairs, faces, exact_pairs = active_pairs(positions, supports, elements, gas, mode, deficient)
            counts = dict(active_rows=faces, active_pairs=pairs, exact_support_pairs=exact_pairs,
                          active_query_faces=faces)
            if name in ('moments', 'meshless_moments'):
                increment = (expected[-1] - seeds[-1]).sum().item()
                if increment > pairs or (name == 'moments' and increment != pairs):
                    raise RuntimeError('Reflected support count disagrees with the live moment increment.')
                counts['counted_moment_pairs'] = increment
        launches[key] = SimpleNamespace(
            name=name, mode=label, phase=phase,
            counts=counts, adjacencies=adjacencies, domain=domain, operation=operation,
            status=status.clone(), inputs=frozen_inputs, by_element=by_element,
            positions=positions.clone(), supports=supports.clone(),
            seeds=seeds, expected=expected,
            output_types=tuple(value.dtype if value is not None else None for value in outputs))
        return result

    with patch.object(fb, 'evaluate', observe):
        system = case.buildSystem(context)
        _requireElementBodies(context, system)
        _requireElementTerms(context, system)
        if scheme == 'PESPH':
            initializePESPHState(system, context.config, context.schemeConfig)
            context.config.dt = pesphTimestep(context, system)
        dt = context.config.dt
        if meshless:
            temporal = context.integrator.temporal
            weights = (1.,) if temporal == 'hancock' else (.5, .5)
            configuration.update(conservedIntegration=True, temporalScheme=temporal)
            rhs_dt = dt if temporal == 'hancock' else 0.
        else:
            weights = tuple(map(float, context.integrator.function.butcherTableau.b))
            rhs_dt = dt
        initializeSystem(system, dt, stageWeights=weights, **configuration)
        stage = system.initializeNewState(**configuration)
        stage.t = system.t
        phase = 'rhs'
        has_stage_index = meshless or 'stageIndex' in inspect.signature(context.stepFunction).parameters
        stage_index = {'stageIndex': 0} if has_stage_index else {}
        _, (_, _, boundary, _) = evaluate_stage(0, system, stage, rhs_dt, context.stepFunction,
                                               **stage_index, **configuration)
    if boundary.status.item():
        raise RuntimeError('Registered stage returned invalid wall status.')
    if meshless:
        required = {'meshless_moments', 'wall_cfl', 'traction_projection', 'traction_apply'}
        if order == 2:
            required.add('meshless_gradients')
    else:
        required = {
            'CRKSPH': {'owen', 'gather_count', 'gather_mass', 'moments', 'density', 'velocity_gradient'},
            'CompSPH': {'owen', 'gather_mass', 'divergence'},
            'PESPH': {'number_density_sums', 'pressure_sums'},
        }[scheme]
    seen = {launch.name for launch in launches.values()}
    if seen != required:
        raise RuntimeError(f'Incomplete {scheme} stage recording. Missing {required - seen}, extra {seen - required}')
    for key, launch in launches.items():
        launch.calls = calls[key]
    support_scheme = 'meshless-volume' if meshless else context.schemeConfig.adaptiveSupportScheme.name
    return launches.values(), support_scheme


def scalar_rounder(positions):
    precision = struct.Struct('=f' if positions.element_size() == 4 else '=d')

    def round_scalar(value):
        return precision.unpack(precision.pack(value))[0]

    return round_scalar


def wall_face_counts(positions, supports, elements, name, inputs):
    import warp as wp

    round_scalar = scalar_rounder(positions)
    faces = wp.to_torch(elements._group.world_points)[:, :, 0].tolist()
    x = positions[:, 0].tolist()
    h = supports.tolist()
    csr = elements.csr
    starts = csr.edgeOffsets.tolist()
    sizes = csr.numNeighbors.tolist()
    ids = csr.paddedJ.tolist()
    active = 0
    incidence = 0
    trace = 0
    approaching = 0
    loaded = 0
    if name == 'traction_projection':
        face_h = wp.to_torch(inputs[5]).tolist()
    elif name == 'wall_cfl':
        velocity = wp.to_torch(inputs[2])[:, 0].tolist()
        wall_speed = wp.to_torch(inputs[3])[:, 0].tolist()
        body = wp.to_torch(elements._group.body_rows).tolist()
    else:
        force = wp.to_torch(inputs[0]).tolist()
        peak, cutoff, _, pressure, _ = (wp.to_torch(value).tolist() for value in inputs[4:])

    for i, (start, size) in enumerate(zip(starts, sizes, strict=True)):
        for face in ids[start:start + size]:
            surface, outer = faces[face]
            normal = 1 if outer > surface else -1
            gap = normal * round_scalar(surface - x[i])
            if name == 'wall_cfl':
                # Fluxbridge's interval overlap includes the support rim.
                low, high = sorted((surface, outer))
                distance = max(round_scalar(low - x[i]), round_scalar(x[i] - high), 0.)
                overlaps = round_scalar(distance*distance) <= round_scalar(h[i]*h[i])
                active += overlaps
                approaching += overlaps and normal * round_scalar(velocity[i] - wall_speed[body[face]]) > 0
            else:
                incident = 0 <= gap < h[i]
                incidence += incident
                if name == 'traction_projection':
                    on_trace = 0 <= gap < face_h[face]
                    trace += on_trace
                    active += incident or on_trace
                elif incident:
                    active += 1
                    centered = round_scalar(normal * force[i] - peak[face])
                    loaded += round_scalar(centered - cutoff[face]) > 0 and pressure[face] != 0
    count = dict(listed_query_faces=sum(sizes), active_query_faces=active)
    if name == 'wall_cfl':
        count['approaching_query_faces'] = approaching
    elif name == 'traction_projection':
        count.update(incidence_query_faces=incidence, trace_query_faces=trace)
    else:
        count['loaded_query_faces'] = loaded
    return count


def active_pairs(positions, supports, elements, gas, mode, deficient=None):
    import warp as wp
    from warpSPHCore import SupportScheme

    # Keep the exact represented-input count alongside the runtime count.
    # The Warp predicate rounds each subtraction and then rounds the sum,
    # which can change strict support membership at the kernel rim.
    round_scalar = scalar_rounder(positions)
    x = positions[:, 0].tolist()
    exact_x = list(map(Fraction, x))
    supports = supports.tolist()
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
            if deficient is not None and deficient[i]:
                continue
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

    if launch.status.item():
        raise RuntimeError("Replayed wall operator set invalid status.")
    for actual, expected in zip(outputs, launch.expected):
        if actual is not None:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def bind_replay(launch, outputs):
    import warp as wp
    from warpSPHBoundaries import fluxbridge as fb

    arrays = tuple(wp.from_torch(value, dtype=dtype) if value is not None else None
                   for value, dtype in zip(outputs, launch.output_types, strict=True))

    def call():
        fb.evaluate(launch.adjacencies, launch.positions, launch.supports, launch.domain,
                    operation=launch.operation, status=launch.status, inputs=launch.inputs,
                    outputs=arrays, by_element=launch.by_element)

    return call


def measure_launch(launch, device, repeats, summarize):
    outputs = replay_outputs(launch.seeds)
    call = bind_replay(launch, outputs)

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
    parser.add_argument("--case", choices=("closedBox", "shockReflection", "piston", "bowShock"), default="closedBox")
    parser.add_argument("--nx", type=int, help="Override the registered bowShock resolution.")
    parser.add_argument("--scheme", choices=("CRKSPH", "CompSPH", "PESPH", "MFM", "MFV"), default="CRKSPH")
    parser.add_argument("--order", type=int, choices=(1, 2), help="Meshless reconstruction order (default: 2).")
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

    from warpSPH.cases.compressibleWalls.piston import pistonCase

    meshless = args.scheme in ('MFM', 'MFV')
    if args.order is not None and not meshless:
        parser.error("--order applies only to MFM and MFV.")
    order = (args.order or 2) if meshless else None
    if args.nx is not None and (args.case != "bowShock" or args.nx < 1):
        parser.error("--nx requires bowShock and a positive resolution.")
    if args.case == "bowShock" and args.scheme not in ("CRKSPH", "MFM", "MFV"):
        parser.error("bowShock timing supports CRKSPH, MFM and MFV.")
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

    if args.case == "bowShock":
        from bench_crk_bow_latency import run_benchmark

        run_benchmark(args.scheme, order, args.nx, args.precision, device, args.repeats,
                      args.inspect_only, args.output, summarize)
        return

    case = {"closedBox": closedBoxCase, "shockReflection": shockReflectionCase, "piston": pistonCase}[args.case]
    records = []
    launches, support_scheme = record_launches(case, args.scheme, args.device, args.precision, order)
    for launch in launches:
        active_faces = launch.counts['active_query_faces']
        if active_faces == 0:
            raise RuntimeError(f"Expected active query-face interactions for {launch.name}.")
        base = dict(operator=launch.name, support_mode=launch.mode, recorded_phase=launch.phase,
                    recorded_calls=launch.calls, gas_rows=len(launch.supports), **launch.counts)
        if not meshless:
            base['stage_calls'] = launch.calls
        if args.inspect_only:
            outputs = replay_outputs(launch.seeds)
            bind_replay(launch, outputs)()
            validate(launch, outputs)
            records.append(base)
            print(base, flush=True)
            continue
        for mode, latency, submission, completed in measure_launch(launch, device, args.repeats, summarize):
            median = completed["median"]
            record = dict(**base, mode=mode, stream_us=latency, submission_us=submission, completion_us=completed,
                          million_active_query_faces_per_second=active_faces / median)
            if 'active_pairs' in launch.counts:
                record['observed_million_active_pairs_per_second'] = launch.counts['active_pairs'] / median
            records.append(record)
            print(record, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(case=args.case, scheme=args.scheme, support_scheme=support_scheme,
                                           precision=args.precision, device=args.device, order=order,
                                           gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                           workload="registered startup and initial stage, finite-case latency",
                                           repeats=args.repeats, results=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
